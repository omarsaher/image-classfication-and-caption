"""LSTM decoder with soft attention ("Show, Attend and Tell", Xu et al., 2015).

The frozen encoder gives one feature vector per image region (``[regions,
channels]``). For every word the decoder:

1. scores each region against its current hidden state and turns the scores
   into weights ``alpha`` that sum to 1 (soft attention);
2. averages the regions with these weights into one context vector, scaled
   by a learned gate (how much the next word depends on the image);
3. feeds the previous word's embedding and the context into an LSTM cell;
4. predicts the next word from the new hidden state.

The ``alpha`` of each word shows where the model looked, which gives the
attention heatmaps. The LSTM's first state comes from the mean of all regions.
"""
import torch
from torch import nn
from torch.nn import functional as F


class SoftAttention(nn.Module):
    """Additive attention: ``score_i = w . tanh(W_f f_i + W_h h)``."""

    def __init__(self, feature_dim, hidden_dim, attention_dim):
        super().__init__()
        self.feature_proj = nn.Linear(feature_dim, attention_dim)
        self.hidden_proj = nn.Linear(hidden_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1)

    def forward(self, projected_features, hidden):
        # projected_features: [batch, regions, attention_dim], computed once per image
        scores = self.score(torch.tanh(projected_features + self.hidden_proj(hidden).unsqueeze(1)))
        return scores.squeeze(2).softmax(dim=1)          # [batch, regions]


class AttentionLSTMDecoder(nn.Module):
    def __init__(self, vocab_size, feature_dim, embed_dim=512, hidden_dim=512, attention_dim=512,
                 dropout=0.5, pad_id=0):
        super().__init__()
        # The two encoders give features on very different scales (Swin is layer-normed,
        # a CNN's last ReLU map is not), so they are normalised first
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.attention = SoftAttention(feature_dim, hidden_dim, attention_dim)
        self.init_h = nn.Linear(feature_dim, hidden_dim)
        self.init_c = nn.Linear(feature_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim, feature_dim)
        self.cell = nn.LSTMCell(embed_dim + feature_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)

    # -------------------------------------------------------------- one step

    def prepare(self, features):
        """Normalise the regions and project them for attention (once per image)."""
        features = self.feature_norm(features.float())
        return features, self.attention.feature_proj(features)

    def init_state(self, features):
        mean = features.mean(dim=1)
        return torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

    def step(self, features, projected, words, h, c):
        """Previous words ``[batch]`` -> next-word logits, new state and attention weights."""
        alpha = self.attention(projected, h)
        context = (alpha.unsqueeze(2) * features).sum(dim=1)
        context = torch.sigmoid(self.gate(h)) * context
        h, c = self.cell(torch.cat([self.embedding(words), context], dim=1), (h, c))
        return self.out(self.dropout(h)), h, c, alpha

    # -------------------------------------------------------------- training

    def forward(self, features, captions):
        """Teacher forcing: the true previous word is fed at every step.

        ``captions``: ``[batch, length]`` ids ``<start> .. <end> <pad>..``.
        Returns logits ``[batch, length - 1, vocab]`` for the words after
        ``<start>`` and the attention weights ``[batch, length - 1, regions]``.
        """
        features, projected = self.prepare(features)
        h, c = self.init_state(features)
        logits, alphas = [], []
        for t in range(captions.size(1) - 1):
            step_logits, h, c, alpha = self.step(features, projected, captions[:, t], h, c)
            logits.append(step_logits)
            alphas.append(alpha)
        return torch.stack(logits, dim=1), torch.stack(alphas, dim=1)

    # -------------------------------------------------------------- generation

    @torch.no_grad()
    def greedy(self, features, start_id, end_id, max_len, banned=()):
        """The most likely word at every step, for a whole batch.

        ``banned`` ids (``<pad>``, ``<start>``, ``<unk>``) are never generated.

        Returns ids ``[batch, steps]`` and attention ``[batch, steps, regions]``;
        everything after a caption's first ``<end>`` is to be ignored.
        """
        features, projected = self.prepare(features)
        h, c = self.init_state(features)
        words = torch.full((features.size(0),), start_id, dtype=torch.long, device=features.device)
        finished = torch.zeros_like(words, dtype=torch.bool)
        ids, alphas = [], []
        for _ in range(max_len + 1):
            logits, h, c, alpha = self.step(features, projected, words, h, c)
            logits[:, list(banned)] = float("-inf")
            words = logits.argmax(dim=1)
            ids.append(words)
            alphas.append(alpha)
            finished |= words == end_id
            if finished.all():
                break
        return torch.stack(ids, dim=1), torch.stack(alphas, dim=1)

    @torch.no_grad()
    def beam_search(self, features, start_id, end_id, max_len, beam_size=3, length_norm=True, banned=()):
        """Beam search for ONE image (``features``: ``[1, regions, channels]``).

        Keeps the ``beam_size`` best partial captions at every step. A caption
        that produces ``<end>`` is set aside and the beam shrinks by one. With
        ``length_norm`` the final choice uses the mean log-probability per word,
        so short captions are not favoured just for being short.
        Returns ``(ids, alphas)`` of the best caption, without ``<end>``.
        """
        features, projected = self.prepare(features)
        h, c = self.init_state(features)
        vocab_size = self.out.out_features
        words = torch.full((1,), start_id, dtype=torch.long, device=features.device)
        scores = torch.zeros(1, device=features.device)
        sequences = [[]]
        attention = [[]]
        done = []   # (score used for ranking, ids, alphas)

        for _ in range(max_len + 1):
            n = len(sequences)
            logits, h, c, alpha = self.step(features.expand(n, -1, -1), projected.expand(n, -1, -1),
                                            words, h, c)
            logits[:, list(banned)] = float("-inf")
            total = (F.log_softmax(logits.float(), dim=1) + scores.unsqueeze(1)).view(-1)
            top_scores, top_index = total.topk(beam_size - len(done))
            beams = torch.div(top_index, vocab_size, rounding_mode="floor")
            next_words = top_index % vocab_size

            keep = []
            for score, beam, word in zip(top_scores.tolist(), beams.tolist(), next_words.tolist()):
                ids = sequences[beam] + [word]
                alphas = attention[beam] + [alpha[beam]]
                if word == end_id:
                    length = len(ids) - 1
                    done.append((score / max(length, 1) if length_norm else score, ids[:-1], alphas[:-1]))
                else:
                    keep.append((score, beam, ids, alphas))
            if not keep or len(done) >= beam_size:
                break
            scores = torch.tensor([k[0] for k in keep], device=features.device)
            index = torch.tensor([k[1] for k in keep], device=features.device)
            h, c = h[index], c[index]
            words = torch.tensor([k[2][-1] for k in keep], device=features.device)
            sequences = [k[2] for k in keep]
            attention = [k[3] for k in keep]

        if not done:  # nothing finished within max_len words: take the best unfinished one
            score, _, ids, alphas = keep[0]
            done.append((score, ids, alphas))
        _, ids, alphas = max(done, key=lambda d: d[0])
        if not alphas:
            return ids, torch.zeros(0, features.size(1), device=features.device)
        return ids, torch.stack(alphas)


def build_decoder(decoder_cfg, vocab_size, feature_dim, pad_id=0):
    return AttentionLSTMDecoder(
        vocab_size=vocab_size,
        feature_dim=feature_dim,
        embed_dim=decoder_cfg.get("embed_dim", 512),
        hidden_dim=decoder_cfg.get("hidden_dim", 512),
        attention_dim=decoder_cfg.get("attention_dim", 512),
        dropout=decoder_cfg.get("dropout", 0.5),
        pad_id=pad_id,
    )
