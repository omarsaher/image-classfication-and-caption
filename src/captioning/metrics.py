"""Caption metrics: BLEU-1..4, ROUGE-L and CIDEr-D.

Every generated caption is compared with all reference captions of its image
(10 for CUB). Inputs are token lists (see ``text.tokenize``). The formulas
follow the COCO caption evaluation code, the usual way captioning results
are reported, so the numbers are comparable with published ones.

- BLEU-n (Papineni et al., 2002): n-gram *precision*. Each n-gram of the
  caption counts as correct at most as often as it appears in one reference
  ("clipping"). BLEU-n is the geometric mean of the 1..n-gram precisions over
  the whole test set, times a brevity penalty for captions shorter than the
  references. BLEU-1 is about choosing the right words, BLEU-4 also about
  word order and fluency.
- ROUGE-L (Lin, 2004): the longest common subsequence (LCS) with a
  reference, as an F-score of LCS precision and recall (beta = 1.2, as in
  COCO), using the best reference; averaged over images. It rewards the
  right words in the right order even when they are not adjacent.
- CIDEr-D (Vedantam et al., 2015): cosine similarity of TF-IDF weighted
  1..4-gram vectors between the caption and each reference. Words used for
  every image ("this bird has") get little weight; words specific to an
  image ("yellow crown") get a lot, so it measures how *informative* a caption
  is. The "-D" version clips repeated n-grams and penalises length
  differences. Scaled by 10, as in COCO.
"""
import math
from collections import Counter, defaultdict


def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


# ---------------------------------------------------------------- BLEU

def corpus_bleu(candidates, references, max_n=4):
    """Corpus-level BLEU-1..max_n, as ``{"bleu1": .., "bleu4": ..}`` in [0, 1]."""
    matched = [0] * max_n
    possible = [0] * max_n
    candidate_length = reference_length = 0
    for candidate, refs in zip(candidates, references):
        candidate_length += len(candidate)
        # Reference length closest to the caption's (the shorter one on a tie)
        reference_length += min((abs(len(r) - len(candidate)), len(r)) for r in refs)[1]
        for n in range(1, max_n + 1):
            counts = ngrams(candidate, n)
            max_ref_counts = Counter()
            for ref in refs:
                max_ref_counts |= ngrams(ref, n)
            matched[n - 1] += sum(min(count, max_ref_counts[g]) for g, count in counts.items())
            possible[n - 1] += max(len(candidate) - n + 1, 0)

    if candidate_length == 0:
        return {f"bleu{n}": 0.0 for n in range(1, max_n + 1)}
    brevity = 1.0 if candidate_length > reference_length else math.exp(1 - reference_length / candidate_length)
    scores, log_sum = {}, 0.0
    for n in range(1, max_n + 1):
        if matched[n - 1] == 0 or possible[n - 1] == 0:
            log_sum = float("-inf")
        else:
            log_sum += math.log(matched[n - 1] / possible[n - 1])
        scores[f"bleu{n}"] = brevity * math.exp(log_sum / n) if log_sum != float("-inf") else 0.0
    return scores


# ---------------------------------------------------------------- ROUGE-L

def _lcs_length(a, b):
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b, start=1):
            current.append(previous[j - 1] + 1 if x == y else max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def rouge_l(candidate, refs, beta=1.2):
    """ROUGE-L of one caption against its references (COCO version)."""
    if not candidate:
        return 0.0
    precisions, recalls = [], []
    for ref in refs:
        lcs = _lcs_length(candidate, ref)
        precisions.append(lcs / len(candidate))
        recalls.append(lcs / len(ref) if ref else 0.0)
    precision, recall = max(precisions), max(recalls)
    if precision == 0 or recall == 0:
        return 0.0
    return (1 + beta**2) * precision * recall / (recall + beta**2 * precision)


# ---------------------------------------------------------------- CIDEr-D

def _all_ngrams(tokens, max_n=4):
    counts = Counter()
    for n in range(1, max_n + 1):
        counts.update(ngrams(tokens, n))
    return counts


def cider_d(candidates, references, max_n=4, sigma=6.0):
    """Mean CIDEr-D over images; document frequencies come from the references."""
    ref_counts = [[_all_ngrams(r, max_n) for r in refs] for refs in references]
    document_frequency = defaultdict(float)
    for counts_per_ref in ref_counts:
        for gram in set(g for counts in counts_per_ref for g in counts):
            document_frequency[gram] += 1
    log_images = math.log(float(len(references)))

    def tf_idf(counts):
        vectors = [defaultdict(float) for _ in range(max_n)]
        norms = [0.0] * max_n
        length = 0
        for gram, tf in counts.items():
            n = len(gram) - 1
            df = math.log(max(1.0, document_frequency[gram]))
            vectors[n][gram] = float(tf) * (log_images - df)
            norms[n] += vectors[n][gram] ** 2
            if n == 1:
                length += tf     # COCO's code uses the number of bigrams as the length
        return vectors, [math.sqrt(v) for v in norms], length

    def similarity(vec_c, vec_r, norm_c, norm_r, length_c, length_r):
        delta = float(length_c - length_r)
        values = []
        for n in range(max_n):
            value = sum(min(weight, vec_r[n][gram]) * vec_r[n][gram] for gram, weight in vec_c[n].items())
            if norm_c[n] != 0 and norm_r[n] != 0:
                value /= norm_c[n] * norm_r[n]
            values.append(value * math.exp(-(delta**2) / (2 * sigma**2)))
        return values

    scores = []
    for candidate, counts_per_ref in zip(candidates, ref_counts):
        vec_c, norm_c, length_c = tf_idf(_all_ngrams(candidate, max_n))
        total = [0.0] * max_n
        for counts in counts_per_ref:
            vec_r, norm_r, length_r = tf_idf(counts)
            for n, value in enumerate(similarity(vec_c, vec_r, norm_c, norm_r, length_c, length_r)):
                total[n] += value
        mean_over_n = sum(total) / max_n
        scores.append(mean_over_n / len(counts_per_ref) * 10.0)
    return sum(scores) / len(scores) if scores else 0.0


# ---------------------------------------------------------------- all together

def caption_metrics(candidates, references):
    """All metrics for lists of token lists; ``references`` holds several per image."""
    scores = corpus_bleu(candidates, references)
    scores["rouge_l"] = sum(rouge_l(c, r) for c, r in zip(candidates, references)) / max(len(candidates), 1)
    scores["cider_d"] = cider_d(candidates, references)
    return scores
