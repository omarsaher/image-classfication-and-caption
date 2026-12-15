"""Train the attention LSTM decoder on cached frozen-encoder features.

One epoch goes over every (image, caption) pair of the training split once
(about 5,000 images x 10 captions). The loss is cross-entropy on the next
word with teacher forcing, plus the "doubly stochastic" attention term of
Show, Attend and Tell, which pushes the model to look at every region at
some point in the caption instead of staring at one spot.

After every epoch the decoder writes captions for the validation images
(greedy decoding) and they are scored. The checkpoint with the best
``train.monitor`` score (CIDEr-D by default) is kept as ``best.pt``.
"""
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.captioning.data import load_caption_split, read_encoder_checkpoint
from src.captioning.metrics import caption_metrics
from src.captioning.model import build_decoder
from src.captioning.text import Vocabulary, tokenize
from src.tracking.logger import build_logger
from src.training.trainer import warmup_cosine
from src.utils.config import save_config
from src.utils.seed import get_device, set_seed


def encode_pairs(split, vocab, max_len):
    """Every (image, caption) pair as ``(image_index [pairs], ids [pairs, max_len + 2])``."""
    image_index, rows = [], []
    for i, captions in enumerate(split.captions):
        for caption in captions:
            ids = vocab.encode(tokenize(caption), max_len)
            rows.append(ids + [vocab.pad_id] * (max_len + 2 - len(ids)))
            image_index.append(i)
    return torch.tensor(image_index), torch.tensor(rows)


def caption_loss(logits, alphas, targets, pad_id, alpha_c):
    """Cross-entropy on real words (padding ignored) + the attention regulariser."""
    vocab_size = logits.size(-1)
    ce = F.cross_entropy(logits.reshape(-1, vocab_size).float(), targets.reshape(-1), ignore_index=pad_id)
    if not alpha_c:
        return ce, ce
    mask = (targets != pad_id).unsqueeze(2).float()           # [batch, steps, 1]
    attention_total = (alphas.float() * mask).sum(dim=1)      # [batch, regions]
    return ce + alpha_c * ((1.0 - attention_total) ** 2).mean(), ce


@torch.no_grad()
def generate(decoder, features, vocab, max_len, device, beam_size=1, length_norm=True,
             batch_size=256, return_alphas=False):
    """Captions (token lists) for cached features ``[images, regions, channels]``.

    ``beam_size`` 1 is greedy decoding (batched); larger values use beam search.
    """
    decoder.eval()
    captions, all_alphas = [], []
    banned = (vocab.pad_id, vocab.start_id, vocab.unk_id)   # never worth generating
    if beam_size <= 1:
        for start in range(0, len(features), batch_size):
            batch = features[start:start + batch_size].to(device)
            ids, alphas = decoder.greedy(batch, vocab.start_id, vocab.end_id, max_len, banned)
            for row_ids, row_alphas in zip(ids.tolist(), alphas):
                words = vocab.decode(row_ids)
                captions.append(words)
                if return_alphas:
                    all_alphas.append(row_alphas[:len(words)].float().cpu())
    else:
        for i in range(len(features)):
            ids, alphas = decoder.beam_search(features[i:i + 1].to(device), vocab.start_id, vocab.end_id,
                                              max_len, beam_size, length_norm, banned)
            words = vocab.decode(ids)
            captions.append(words)
            if return_alphas:
                all_alphas.append(alphas[:len(words)].float().cpu())
    return (captions, all_alphas) if return_alphas else captions


def references(split):
    return [[tokenize(c) for c in captions] for captions in split.captions]


class CaptionTrainer:
    def __init__(self, cfg, train_split, val_split, vocab, output_dir, logger, device, encoder_info):
        self.cfg = cfg
        self.train_cfg = cfg["train"]
        self.vocab = vocab
        self.output_dir = Path(output_dir)
        self.logger = logger
        self.device = device
        self.encoder_info = encoder_info
        self.max_len = cfg["text"]["max_len"]
        self.grid = train_split.grid

        # Small enough to keep on the GPU (Swin c5, 5k images: ~1.5 GB in float16)
        place = device if device.type == "cuda" and self.train_cfg.get("features_on_gpu", True) else "cpu"
        self.train_features = train_split.features.to(place)
        self.val_split = val_split
        self.val_refs = references(val_split)
        self.train_images, self.train_ids = encode_pairs(train_split, vocab, self.max_len)
        self.val_images, self.val_ids = encode_pairs(val_split, vocab, self.max_len)

        self.feature_dim = train_split.features.shape[2]
        self.decoder = build_decoder(cfg["decoder"], len(vocab), self.feature_dim, vocab.pad_id).to(device)

        batch_size = self.train_cfg["batch_size"]
        steps = math.ceil(len(self.train_ids) / batch_size)
        if self.train_cfg.get("max_batches"):
            steps = min(steps, self.train_cfg["max_batches"])
        self.steps_per_epoch = steps
        self.optimizer = torch.optim.AdamW(self.decoder.parameters(), lr=self.train_cfg["lr"],
                                           weight_decay=self.train_cfg.get("weight_decay", 0.0))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            warmup_cosine(self.train_cfg["epochs"] * steps, self.train_cfg.get("warmup_epochs", 0) * steps),
        )
        self.use_amp = self.train_cfg.get("amp", True) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.use_amp)

    def _batch(self, features, image_index, ids):
        lengths = (ids != self.vocab.pad_id).sum(dim=1)
        ids = ids[:, :int(lengths.max())]              # drop padding columns no caption in the batch needs
        return (features[image_index.to(features.device)].to(self.device, non_blocking=True),
                ids.to(self.device, non_blocking=True))

    def _train_one_epoch(self, epoch):
        self.decoder.train()
        generator = torch.Generator().manual_seed(self.cfg["experiment"]["seed"] + epoch)
        order = torch.randperm(len(self.train_ids), generator=generator)
        batch_size = self.train_cfg["batch_size"]
        total_loss = correct = words = 0.0
        for step in range(self.steps_per_epoch):
            index = order[step * batch_size:(step + 1) * batch_size]
            features, ids = self._batch(self.train_features, self.train_images[index], self.train_ids[index])
            with torch.autocast(self.device.type, enabled=self.use_amp):
                logits, alphas = self.decoder(features, ids)
            targets = ids[:, 1:]
            loss, ce = caption_loss(logits, alphas, targets, self.vocab.pad_id, self.train_cfg.get("alpha_c", 1.0))

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            if self.train_cfg.get("grad_clip"):
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.decoder.parameters(), self.train_cfg["grad_clip"])
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            mask = targets != self.vocab.pad_id
            n_words = mask.sum().item()
            total_loss += ce.item() * n_words
            correct += ((logits.argmax(-1) == targets) & mask).sum().item()
            words += n_words
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{self.steps_per_epoch} loss {ce.item():.3f}", flush=True)
        return total_loss / words, correct / words

    @torch.no_grad()
    def _validate(self):
        """Teacher-forced loss on every val caption, then greedy captions scored with all metrics."""
        self.decoder.eval()
        features = self.val_split.features
        total_loss = correct = words = 0.0
        batch_size = self.train_cfg["batch_size"] * 4
        max_batches = self.train_cfg.get("max_batches")
        for i, start in enumerate(range(0, len(self.val_ids), batch_size)):
            if max_batches and i >= max_batches:
                break
            batch_features, ids = self._batch(features, self.val_images[start:start + batch_size],
                                              self.val_ids[start:start + batch_size])
            with torch.autocast(self.device.type, enabled=self.use_amp):
                logits, _ = self.decoder(batch_features, ids)
            targets = ids[:, 1:]
            mask = targets != self.vocab.pad_id
            n_words = mask.sum().item()
            total_loss += F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
                                          ignore_index=self.vocab.pad_id).item() * n_words
            correct += ((logits.argmax(-1) == targets) & mask).sum().item()
            words += n_words

        n_images = len(features) if not max_batches else min(len(features), max_batches * batch_size)
        captions = generate(self.decoder, features[:n_images], self.vocab, self.max_len, self.device)
        scores = caption_metrics(captions, self.val_refs[:n_images])
        return total_loss / words, correct / words, scores, captions

    def _save(self, path, epoch, metrics):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        torch.save({
            "decoder_state": self.decoder.state_dict(),
            "vocab": self.vocab.itos,
            "config": self.cfg,
            "feature_dim": self.feature_dim,
            "grid": list(self.grid),
            "encoder_info": self.encoder_info,
            "epoch": epoch,
            "metrics": metrics,
        }, temp)
        temp.replace(path)

    def fit(self):
        monitor = self.train_cfg.get("monitor", "cider_d")
        epochs = self.train_cfg["epochs"]
        patience = self.train_cfg.get("early_stopping_patience", epochs)
        best_score, best_epoch, since_best = -1.0, 0, 0
        history = []
        start = time.time()
        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            train_loss, train_acc = self._train_one_epoch(epoch)
            val_loss, val_acc, scores, captions = self._validate()
            row = {"epoch": epoch, "train_loss": train_loss, "train_word_acc": train_acc,
                   "val_loss": val_loss, "val_word_acc": val_acc,
                   **{f"val_{k}": v for k, v in scores.items()},
                   "lr": self.optimizer.param_groups[0]["lr"], "epoch_time_sec": time.time() - epoch_start}
            history.append(row)
            self.logger.log_metrics(row, step=epoch)
            with open(self.output_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=1)
            print(f"epoch {epoch:3d} | train loss {train_loss:.3f} | val loss {val_loss:.3f} | "
                  f"BLEU-4 {scores['bleu4']:.4f} | ROUGE-L {scores['rouge_l']:.4f} | "
                  f"CIDEr-D {scores['cider_d']:.4f} | e.g. \"{' '.join(captions[0])}\"", flush=True)

            if scores[monitor] > best_score:
                best_score, best_epoch, since_best = scores[monitor], epoch, 0
                self._save(self.output_dir / "best.pt", epoch, {"val_loss": val_loss, **scores})
            else:
                since_best += 1
                if since_best >= patience:
                    print(f"Early stopping: no val {monitor} improvement for {patience} epochs")
                    break

        summary = {f"best_val_{monitor}": best_score, "best_epoch": best_epoch, "epochs_run": len(history),
                   "train_time_sec": time.time() - start}
        self.logger.log_summary(summary)
        self.logger.log_checkpoint(str(self.output_dir / "best.pt"), f"{self.output_dir.name}-best")
        return history, summary


def train_captioner(cfg, job_type="train"):
    set_seed(cfg["experiment"]["seed"])
    device = get_device()
    run_name = cfg["experiment"]["name"]
    output_dir = Path(cfg["experiment"]["output_dir"]) / run_name
    save_config(cfg, output_dir / "config.yaml")

    train_split = load_caption_split(cfg, "train", device)
    val_split = load_caption_split(cfg, "val", device)
    _, encoder_info = read_encoder_checkpoint(cfg["encoder"]["checkpoint"], cfg["encoder"].get("fallback"))

    vocab = Vocabulary.build([tokenize(c) for captions in train_split.captions for c in captions],
                             cfg["text"]["min_word_freq"])
    vocab.save(output_dir / "vocab.json")
    print(f"Run '{run_name}' on {device} | {len(train_split)} train / {len(val_split)} val images | "
          f"features {tuple(train_split.features.shape[1:])} ({train_split.grid[0]}x{train_split.grid[1]} grid) "
          f"| vocabulary {len(vocab)} words")

    logger = build_logger(cfg, run_name, job_type=job_type)
    try:
        trainer = CaptionTrainer(cfg, train_split, val_split, vocab, output_dir, logger, device, encoder_info)
        n_params = sum(p.numel() for p in trainer.decoder.parameters())
        print(f"Decoder: {n_params:,} trainable parameters (the encoder is frozen) | "
              f"{len(trainer.train_ids):,} training captions, {trainer.steps_per_epoch} steps per epoch")
        logger.log_summary({"n_decoder_parameters": n_params, "n_train_images": len(train_split),
                            "n_train_captions": len(trainer.train_ids), "vocab_size": len(vocab)})
        history, summary = trainer.fit()

        from src.visualization.captions import plot_caption_curves

        logger.log_image("caption_curves", plot_caption_curves(history, output_dir / "curves.png", title=run_name))
    finally:
        logger.finish()
    print(f"Best val {cfg['train'].get('monitor', 'cider_d')} {summary[next(iter(summary))]:.4f} "
          f"at epoch {summary['best_epoch']}; checkpoint {output_dir / 'best.pt'}")
    return history, summary
