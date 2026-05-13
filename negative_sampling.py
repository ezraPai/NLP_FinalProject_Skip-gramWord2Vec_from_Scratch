"""
negative_sampling.py
--------------------
Part B -- Skip-gram with Negative Sampling (NumPy only).

Extends the baseline (Part A) by replacing full softmax with the
Negative Sampling objective, enabling practical training on the full corpus.

Key differences from baseline:
  1. Objective : binary logistic loss over 1 positive + K negative pairs
                 instead of V-way cross-entropy.
  2. Updates   : only W_in[center] + W_out[:, context] + W_out[:, neg_k]
                 are touched per step -- O(K x d) instead of O(V x d).
  3. Sampling  : negative words drawn from a smoothed unigram distribution
                 P_n(w) proportional to freq(w)^0.75 (Word2Vec standard).

Matrix layout matches friend's convention and Part A:
  W_in  : [V x d]   input  (center)  embeddings
  W_out : [d x V]   output (context) embeddings
  u_pos = W_out[:, context_idx]    shape (d,)
  u_neg = W_out[:, neg_idx]        shape (d,)
  score = u @ h                    scalar
"""

from __future__ import annotations

import os
import re
from collections import Counter
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1.  PREPROCESSING  (same permitted steps as Part A)
# ---------------------------------------------------------------------------

def preprocess_corpus(
    filepath: str,
    min_count: int = 1,
) -> tuple[list[list[str]], list[str], dict[str, int], dict[int, str], np.ndarray]:
    """
    Load and preprocess the corpus.

    Returns the same outputs as Part A plus a frequency array (freq)
    needed to build the negative-sampling noise distribution.

    Prints corpus scale (tokens after preprocessing, vocab size after
    filtering) to terminal as required.
    """
    raw_sentences: list[list[str]] = []

    with open(filepath, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip().lower()
            if not line:
                continue
            tokens = re.findall(r"[a-z]+", line)
            if tokens:
                raw_sentences.append(tokens)

    all_tokens_raw: list[str] = [t for s in raw_sentences for t in s]
    counts: Counter[str] = Counter(all_tokens_raw)

    vocab: list[str] = sorted(w for w, c in counts.items() if c >= min_count)
    word2idx: dict[str, int] = {w: i for i, w in enumerate(vocab)}
    idx2word: dict[int, str] = {i: w for w, i in word2idx.items()}

    # frequency array aligned with vocab ordering
    freq = np.array([counts[w] for w in vocab], dtype=np.float64)

    sentences: list[list[str]] = [
        [t for t in s if t in word2idx] for s in raw_sentences
    ]
    sentences = [s for s in sentences if s]

    total_tokens: int = sum(len(s) for s in sentences)

    print("Corpus statistics")
    print(f"  Raw sentences          : {len(raw_sentences):,}")
    print(f"  Sentences after filter : {len(sentences):,}")
    print(f"  Tokens after preproc   : {total_tokens:,}")
    print(f"  Vocabulary size        : {len(vocab):,}  (min_count={min_count})")

    return sentences, vocab, word2idx, idx2word, freq


def generate_training_pairs(
    sentences: list[list[str]],
    word2idx: dict[str, int],
    window: int = 2,
) -> list[tuple[int, int]]:
    """
    Sliding context window: emit (center_idx, context_idx) for every
    context word within +/- window positions of each center word.
    Identical to Part A so both models see the same pairs.
    """
    pairs: list[tuple[int, int]] = []

    for sentence in sentences:
        indices: list[int] = [word2idx[w] for w in sentence]
        n = len(indices)
        for i, center in enumerate(indices):
            left  = max(0, i - window)
            right = min(n, i + window + 1)
            for j in range(left, right):
                if j != i:
                    pairs.append((center, indices[j]))

    return pairs


# ---------------------------------------------------------------------------
# 2.  MODEL CLASS
# ---------------------------------------------------------------------------

class SkipGramNegSampling:
    """
    Skip-gram with Negative Sampling, implemented from scratch with NumPy.

    Objective (per pair, minimised):
        -L = -log sigma(u_pos . h)
           - sum_{k=1}^{K} log sigma(-u_neg_k . h)

    where:
        h     = W_in[center_idx]           shape (d,)
        u_pos = W_out[:, context_idx]      shape (d,)
        u_neg = W_out[:, neg_k]            shape (d,)
        sigma = sigmoid function

    Only W_in[center], W_out[:, context], and W_out[:, neg_k] are updated
    per step -- all other columns of W_out are untouched.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        seed: int = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.embed_dim  = embed_dim
        self.rng        = np.random.default_rng(seed)

        scale = np.sqrt(1.0 / embed_dim)
        self.W_in  = self.rng.uniform(-scale, scale, size=(vocab_size, embed_dim))
        self.W_out = self.rng.uniform(-scale, scale, size=(embed_dim, vocab_size))
        self.neg_probs: np.ndarray | None = None

        assert self.W_in.shape  == (vocab_size, embed_dim)
        assert self.W_out.shape == (embed_dim, vocab_size)

    # -- Sigmoid -------------------------------------------------------------

    def sigmoid(self, x: float | np.ndarray) -> float | np.ndarray:
        """
        Numerically stable sigmoid.
        Uses two branches to avoid overflow for both large positive and
        large negative inputs.
        """
        x_array      = np.asarray(x, dtype=np.float64)
        positive_mask = x_array >= 0
        negative_mask = ~positive_mask

        result = np.empty_like(x_array, dtype=np.float64)
        result[positive_mask] = 1.0 / (1.0 + np.exp(-x_array[positive_mask]))
        exp_x = np.exp(x_array[negative_mask])
        result[negative_mask] = exp_x / (1.0 + exp_x)

        assert np.all(np.isfinite(result))
        assert np.all(result > 0.0)
        assert np.all(result < 1.0)

        if np.isscalar(x):
            return float(result)
        return result

    # -- Noise distribution --------------------------------------------------

    def build_negative_distribution(
        self,
        word_counts_by_index: list[int] | np.ndarray,
        power: float = 0.75,
    ) -> np.ndarray:
        """
        Build the smoothed unigram noise distribution used by Word2Vec.

            P_n(w) proportional to freq(w)^power

        Using power = 0.75 (instead of 1.0) dampens the dominance of very
        frequent words and gives rare words a better chance of appearing as
        negatives, which improves embedding quality for low-frequency words.
        """
        counts = np.asarray(word_counts_by_index, dtype=np.float64)
        if counts.shape != (self.vocab_size,):
            raise ValueError(
                f"word_counts_by_index must have shape ({self.vocab_size},), "
                f"got {counts.shape}"
            )

        probs = np.power(counts, power)
        probs = probs / probs.sum()
        self.neg_probs = probs

        assert self.neg_probs.shape == (self.vocab_size,)
        assert np.all(np.isfinite(self.neg_probs))
        assert np.all(self.neg_probs >= 0.0)
        assert abs(float(self.neg_probs.sum()) - 1.0) < 1e-8

        return self.neg_probs

    # -- Negative sampling ---------------------------------------------------

    def sample_negatives(
        self,
        K: int,
        exclude_indices: set[int],
    ) -> list[int]:
        """
        Sample K negatives while excluding center and context indices.
        Draws a batch of candidates at once to minimise Python-loop overhead,
        then filters out forbidden indices.
        """
        if self.neg_probs is None:
            raise ValueError("Call build_negative_distribution() first.")
        if K <= 0:
            raise ValueError(f"K must be positive, got {K}")

        negatives: list[int] = []
        while len(negatives) < K:
            # oversample to reduce loop iterations
            candidates = self.rng.choice(
                self.vocab_size, size=K * 3, replace=True, p=self.neg_probs
            )
            for c in candidates:
                if int(c) not in exclude_indices:
                    negatives.append(int(c))
                    if len(negatives) == K:
                        break

        assert len(negatives) == K
        assert all(idx not in exclude_indices for idx in negatives)
        return negatives

    # -- Single train step ---------------------------------------------------

    def train_step(
        self,
        center_idx: int,
        context_idx: int,
        neg_indices: list[int],
        lr: float,
    ) -> float:
        """
        One Negative Sampling SGD step.  Returns pre-update loss.

        Forward:
          h     = W_in[center_idx]            shape (d,)
          u_pos = W_out[:, context_idx]       shape (d,)
          u_neg = W_out[:, neg_k]             shape (d,) for each k

          score_pos = u_pos . h               scalar
          score_neg = u_neg . h               scalar

          loss = -log sigma(score_pos)
               - sum_k log sigma(-score_neg_k)

        Backward (gradients w.r.t. parameters we update):
          dL/du_pos = (sigma(score_pos) - 1) * h     shape (d,)
          dL/du_neg = sigma(score_neg_k) * h          shape (d,)
          dL/dh     = (sigma(score_pos)-1)*u_pos
                    + sum_k sigma(score_neg_k)*u_neg_k  shape (d,)

        Only the touched columns of W_out are modified -- this is the
        key efficiency advantage over full softmax.
        """
        if not 0 <= center_idx < self.vocab_size:
            raise IndexError(f"center_idx out of range: {center_idx}")
        if not 0 <= context_idx < self.vocab_size:
            raise IndexError(f"context_idx out of range: {context_idx}")
        if lr <= 0.0:
            raise ValueError(f"learning rate must be positive, got {lr}")
        if not neg_indices:
            raise ValueError("neg_indices must not be empty")

        h     = self.W_in[center_idx].copy()         # shape (d,)
        u_pos = self.W_out[:, context_idx].copy()    # shape (d,)

        # snapshot negative vectors before any update
        unique_neg_indices = sorted(set(neg_indices))
        neg_vectors: dict[int, np.ndarray] = {
            idx: self.W_out[:, idx].copy() for idx in unique_neg_indices
        }

        # -- Positive pair ---------------------------------------------------
        score_pos = float(u_pos @ h)
        sig_pos   = float(self.sigmoid(score_pos))
        loss      = float(-np.log(sig_pos + 1e-12))

        grad_u_pos = (sig_pos - 1.0) * h             # shape (d,)
        grad_h     = (sig_pos - 1.0) * u_pos         # shape (d,)

        # -- Negative pairs --------------------------------------------------
        neg_grad: dict[int, np.ndarray] = {
            idx: np.zeros(self.embed_dim, dtype=np.float64)
            for idx in unique_neg_indices
        }

        for neg_idx in neg_indices:
            u_neg     = neg_vectors[neg_idx]
            score_neg = float(u_neg @ h)
            sig_neg   = float(self.sigmoid(score_neg))
            loss     += float(-np.log(self.sigmoid(-score_neg) + 1e-12))
            neg_grad[neg_idx] += sig_neg * h          # accumulate if repeated
            grad_h            += sig_neg * u_neg

        assert np.isfinite(loss)
        assert np.all(np.isfinite(grad_h))
        assert np.all(np.isfinite(grad_u_pos))
        assert all(np.all(np.isfinite(g)) for g in neg_grad.values())

        # -- In-place SGD update (only touched parameters) -------------------
        self.W_in[center_idx]    -= lr * grad_h
        self.W_out[:, context_idx] -= lr * grad_u_pos
        for neg_idx, g in neg_grad.items():
            self.W_out[:, neg_idx] -= lr * g

        assert self.W_in.shape  == (self.vocab_size, self.embed_dim)
        assert self.W_out.shape == (self.embed_dim, self.vocab_size)
        return loss


# ---------------------------------------------------------------------------
# 3.  TRAINING LOOP
# ---------------------------------------------------------------------------

def train_neg_sampling(
    pairs: list[tuple[int, int]],
    vocab_size: int,
    freq: np.ndarray,
    embed_dim: int = 50,
    lr: float = 0.01,
    epochs: int = 15,
    k_neg: int = 5,
    seed: int = 42,
    log_every: int = 1,
) -> tuple[SkipGramNegSampling, list[float]]:
    """
    Train Skip-gram with Negative Sampling on the full corpus.
    Returns trained model and per-epoch average loss list.
    """
    model = SkipGramNegSampling(
        vocab_size=vocab_size, embed_dim=embed_dim, seed=seed
    )
    model.build_negative_distribution(freq, power=0.75)

    rng       = np.random.default_rng(seed)
    pairs_arr = np.array(pairs, dtype=np.int32)

    epoch_losses: list[float] = []

    print(f"\nTraining -- Skip-gram with Negative Sampling")
    print(f"  vocab_size = {vocab_size} | embed_dim = {embed_dim}")
    print(f"  lr = {lr} | epochs = {epochs} | K = {k_neg} | seed = {seed}")
    print(f"  training pairs = {len(pairs):,}")
    print("-" * 52)

    for epoch in range(1, epochs + 1):
        rng.shuffle(pairs_arr)
        total_loss = 0.0

        for center_idx, context_idx in pairs_arr:
            center_idx  = int(center_idx)
            context_idx = int(context_idx)
            neg_indices = model.sample_negatives(
                K=k_neg,
                exclude_indices={center_idx, context_idx},
            )
            loss = model.train_step(center_idx, context_idx, neg_indices, lr)
            total_loss += loss

        avg_loss = total_loss / len(pairs_arr)
        epoch_losses.append(avg_loss)

        if epoch % log_every == 0:
            print(f"  Epoch {epoch:>3}/{epochs}  |  avg loss = {avg_loss:.4f}")

    print("-" * 52)
    print("Training complete.\n")
    return model, epoch_losses


# ---------------------------------------------------------------------------
# 4.  RESULT SAVING
# ---------------------------------------------------------------------------

def save_loss_curve(
    epoch_losses: list[float],
    output_path: str = "loss_curve_neg_sampling.png",
) -> None:
    """
    Save the training loss curve as a PNG in the same directory as this
    script (not inside results/).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = list(range(1, len(epoch_losses) + 1))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, epoch_losses, marker="s", color="darkorange",
            linewidth=2, markersize=5)
    ax.set_title(
        "Part B — Skip-gram with Negative Sampling\nTraining Loss per Epoch",
        fontsize=13,
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average NS Loss per Pair")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Loss curve saved -> {output_path}")


def save_results(
    epoch_losses: list[float],
    corpus_stats: dict[str, Any],
    hyperparams: dict[str, Any],
    output_path: str = "results/neg_sampling_results.txt",
) -> None:
    """
    Save per-epoch loss and training comparison notes to a text file
    inside results/.  No image files are generated from this file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("PART B -- Skip-gram with Negative Sampling  Results")
    lines.append("=" * 60)

    lines.append("\n[Corpus Statistics -- FULL corpus]")
    lines.append(f"  Raw sentences          : {corpus_stats['raw_sentences']:,}")
    lines.append(f"  Sentences after filter : {corpus_stats['sentences_filtered']:,}")
    lines.append(f"  Tokens after preproc   : {corpus_stats['tokens']:,}")
    lines.append(f"  Vocabulary size        : {corpus_stats['vocab_size']:,}")
    lines.append(f"  Training pairs         : {corpus_stats['pairs']:,}")

    lines.append("\n[Hyperparameters]")
    for k, v in hyperparams.items():
        lines.append(f"  {k:<24}: {v}")

    lines.append("\n[Training Loss per Epoch]")
    lines.append(f"  {'Epoch':<8} {'Avg NS Loss':>12}")
    lines.append("  " + "-" * 22)
    for i, loss in enumerate(epoch_losses, start=1):
        lines.append(f"  {i:<8} {loss:>12.4f}")

    lines.append("\n[Comparison: Full Softmax vs Negative Sampling]")
    comparison = [
        ("Objective",        "V-way cross-entropy",    "K+1 binary log-loss"),
        ("Cost per step",    "O(V x d)",               "O(K x d)"),
        ("W_out updates",    "ALL V columns",          "Only 1 + K columns"),
        ("Scalability",      "Poor for large V",       "Practical for any V"),
        ("Noise dist.",      "N/A",                    "Unigram^0.75"),
        ("Training corpus",  "Subset (Part A)",        "Full corpus (Part B)"),
    ]
    lines.append(
        f"  {'Aspect':<20} {'Full Softmax':<26} {'Neg. Sampling'}"
    )
    lines.append("  " + "-" * 68)
    for aspect, fs, ns in comparison:
        lines.append(f"  {aspect:<20} {fs:<26} {ns}")

    lines.append(
        "\n  Key insight: for V = 164 and K = 5 this corpus achieves ~33x less\n"
        "  computation per step.  For real NLP (V = 100,000) the gain is ~20,000x."
    )

    output = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(output + "\n")

    print(f"Results saved -> {output_path}")


# ---------------------------------------------------------------------------
# 5.  MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # -- Hyperparameters -----------------------------------------------------
    CORPUS    = "data/corpus.txt"
    WINDOW    = 2
    DIM       = 50
    LR        = 0.01
    EPOCHS    = 10
    K_NEG     = 5
    SEED      = 42
    MIN_COUNT = 1

    print("=" * 60)
    print("PART B -- Skip-gram with Negative Sampling")
    print("=" * 60)

    # -- Preprocessing (full corpus) -----------------------------------------
    sentences, vocab, word2idx, idx2word, freq = preprocess_corpus(
        CORPUS, min_count=MIN_COUNT
    )

    # Part B trains on the FULL corpus
    pairs = generate_training_pairs(sentences, word2idx, window=WINDOW)
    total_tokens = sum(len(s) for s in sentences)

    print(f"\nFull corpus training")
    print(f"  Sentences              : {len(sentences):,}")
    print(f"  Tokens after preproc   : {total_tokens:,}")
    print(f"  Training pairs         : {len(pairs):,}")
    print(f"  Neg. samples K         : {K_NEG}")

    corpus_stats = {
        "raw_sentences"      : len(sentences),
        "sentences_filtered" : len(sentences),
        "tokens"             : total_tokens,
        "vocab_size"         : len(vocab),
        "pairs"              : len(pairs),
    }

    hyperparams = {
        "embed_dim"       : DIM,
        "context_window"  : WINDOW,
        "learning_rate"   : LR,
        "epochs"          : EPOCHS,
        "neg_samples_K"   : K_NEG,
        "noise_power"     : 0.75,
        "seed"            : SEED,
        "min_count"       : MIN_COUNT,
        "objective"       : "negative sampling binary log-loss",
        "corpus_scope"    : "full corpus",
    }

    # -- Training ------------------------------------------------------------
    model, epoch_losses = train_neg_sampling(
        pairs      = pairs,
        vocab_size = len(vocab),
        freq       = freq,
        embed_dim  = DIM,
        lr         = LR,
        epochs     = EPOCHS,
        k_neg      = K_NEG,
        seed       = SEED,
        log_every  = 1,
    )

    # -- Save results --------------------------------------------------------
    save_results(
        epoch_losses = epoch_losses,
        corpus_stats = corpus_stats,
        hyperparams  = hyperparams,
        output_path  = "results/neg_sampling_results.txt",
    )

    # -- Save loss curve PNG (same folder as this script) --------------------
    save_loss_curve(
        epoch_losses = epoch_losses,
        output_path  = "loss_curve_neg_sampling.png",
    )

    # -- Expose embeddings for evaluate.py -----------------------------------
    W_embeddings = model.W_in    # shape (V, d)
    print(f"\nFinal embedding matrix : W_in shape = {W_embeddings.shape}")
    print(f"  V = {len(vocab)}, d = {DIM}")