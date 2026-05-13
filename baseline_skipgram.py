"""
baseline_skipgram.py
--------------------
Part A — Skip-gram with Full Softmax (NumPy only).

Implements:
  - corpus preprocessing (lowercase, simple tokenization, min_count filter)
  - training-pair generation with sliding context window
  - SkipGramBaseline class:
      forward()         : embedding lookup -> scores -> stable softmax
      compute_loss()    : cross-entropy
      backward()        : analytic gradients for W_in and W_out
      update()          : SGD
      train_step()      : one full forward-backward-update step
      gradient_check()  : numerical finite-difference verification
  - full training loop with per-epoch loss logging
  - results saved to results/baseline_results.txt

Matrix layout (matches friend's convention):
  W_in  : [V x d]   input  (center)  embeddings
  W_out : [d x V]   output (context) embeddings
  scores = W_out.T @ h    shape (V,)

Why full softmax is expensive:
  Every update requires computing scores for ALL V words (W_out.T @ h),
  exponentiating V values for the softmax denominator, and back-propagating
  gradients through all V columns of W_out.  Cost is O(V x d) per training
  step.  For V = 100,000 and d = 300 that is 30 million operations per
  sample — entirely impractical on large corpora.  Negative Sampling (Part B)
  replaces this with K+1 binary classifications, costing O(K x d) per step.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1.  PREPROCESSING
# ---------------------------------------------------------------------------

def preprocess_corpus(
    filepath: str,
    min_count: int = 1,
) -> tuple[list[list[str]], list[str], dict[str, int], dict[int, str]]:
    """
    Load and preprocess the corpus.

    Permitted steps only:
      - lowercase
      - simple alphabetic tokenization
      - remove empty lines
      - min_count filtering

    Prints corpus scale (tokens after preprocessing, vocab size after
    filtering) to the terminal as required.

    Returns
    -------
    sentences : list of token lists (filtered vocabulary only)
    vocab     : sorted list of vocabulary words
    word2idx  : word -> integer index
    idx2word  : integer index -> word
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

    # count across all raw tokens
    all_tokens_raw: list[str] = [t for s in raw_sentences for t in s]
    counts: Counter[str] = Counter(all_tokens_raw)

    # vocabulary after min_count filter
    vocab: list[str] = sorted(w for w, c in counts.items() if c >= min_count)
    word2idx: dict[str, int] = {w: i for i, w in enumerate(vocab)}
    idx2word: dict[int, str] = {i: w for w, i in word2idx.items()}

    # filter each sentence to known vocabulary words only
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

    return sentences, vocab, word2idx, idx2word


def generate_training_pairs(
    sentences: list[list[str]],
    word2idx: dict[str, int],
    window: int = 2,
) -> list[tuple[int, int]]:
    """
    Sliding context window: emit (center_idx, context_idx) for every
    context word within +/- window positions of each center word.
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

class SkipGramBaseline:
    """
    Skip-gram with full softmax, implemented from scratch with NumPy only.

    Matrix convention:
      W_in  : [V x d]  -- input  (center)  embeddings
      W_out : [d x V]  -- output (context) embeddings
      hidden   h = W_in[center_idx]        shape (d,)
      scores   s = W_out.T @ h             shape (V,)
      probs    p = softmax(s)              shape (V,)
      loss     L = -log p[context_idx]
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        seed: int = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.embed_dim  = embed_dim

        rng = np.random.default_rng(seed)
        scale = np.sqrt(1.0 / embed_dim)
        self.W_in  = rng.uniform(-scale, scale, size=(vocab_size, embed_dim))
        self.W_out = rng.uniform(-scale, scale, size=(embed_dim, vocab_size))

        assert self.W_in.shape  == (vocab_size, embed_dim)
        assert self.W_out.shape == (embed_dim, vocab_size)

    # -- Forward pass --------------------------------------------------------

    def forward(self, center_idx: int) -> dict[str, Any]:
        """
        Compute hidden state, scores, and numerically stable softmax probs.

        Steps:
          1. Embedding lookup  : h = W_in[center_idx]         shape (d,)
          2. Score computation : s = W_out.T @ h               shape (V,)
          3. Stable softmax    : subtract max(s) before exp    shape (V,)
        """
        if not 0 <= center_idx < self.vocab_size:
            raise IndexError(f"center_idx out of range: {center_idx}")

        h              = self.W_in[center_idx]          # shape (d,)
        scores         = self.W_out.T @ h               # shape (V,)
        shifted_scores = scores - np.max(scores)        # numerical stability
        exp_scores     = np.exp(shifted_scores)
        probs          = exp_scores / exp_scores.sum()  # shape (V,)

        assert h.shape      == (self.embed_dim,)
        assert scores.shape == (self.vocab_size,)
        assert probs.shape  == (self.vocab_size,)
        assert np.all(np.isfinite(probs))
        assert np.all(probs >= 0.0)
        assert abs(float(probs.sum()) - 1.0) < 1e-8

        return {
            "h"             : h,
            "scores"        : scores,
            "shifted_scores": shifted_scores,
            "probs"         : probs,
        }

    # -- Loss ----------------------------------------------------------------

    def compute_loss(self, probs: np.ndarray, context_idx: int) -> float:
        """
        Cross-entropy loss for one (center, context) pair.
        L = -log p[context_idx]
        """
        if not 0 <= context_idx < self.vocab_size:
            raise IndexError(f"context_idx out of range: {context_idx}")

        loss = float(-np.log(probs[context_idx] + 1e-12))

        assert np.isfinite(loss)
        assert loss > 0.0
        return loss

    # -- Backward pass -------------------------------------------------------

    def backward(
        self,
        probs: np.ndarray,
        h: np.ndarray,
        context_idx: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Analytic gradients via backpropagation.

        Gradient of L w.r.t. scores s:
            dL/ds = p - e_c             shape (V,)
            where e_c is the one-hot vector at position context_idx

        Gradient of L w.r.t. W_out:
            dL/dW_out = outer(h, dscores)   shape (d, V)

        Gradient of L w.r.t. h (propagates to W_in[center_idx]):
            dL/dh = W_out @ dscores         shape (d,)
        """
        if not 0 <= context_idx < self.vocab_size:
            raise IndexError(f"context_idx out of range: {context_idx}")

        dscores                = probs.copy()   # shape (V,)
        dscores[context_idx] -= 1.0             # subtract one-hot target

        grad_W_out = np.outer(h, dscores)       # shape (d, V)
        grad_h     = self.W_out @ dscores       # shape (d,)

        assert grad_W_out.shape == (self.embed_dim, self.vocab_size)
        assert grad_h.shape     == (self.embed_dim,)
        assert np.all(np.isfinite(grad_W_out))
        assert np.all(np.isfinite(grad_h))

        return grad_h, grad_W_out

    # -- SGD update ----------------------------------------------------------

    def update(
        self,
        center_idx: int,
        grad_h: np.ndarray,
        grad_W_out: np.ndarray,
        lr: float,
    ) -> None:
        """
        In-place SGD step.
          W_in : only the center row is updated.
          W_out: ALL V columns updated (full softmax bottleneck).
        """
        if not 0 <= center_idx < self.vocab_size:
            raise IndexError(f"center_idx out of range: {center_idx}")
        if lr <= 0.0:
            raise ValueError(f"learning rate must be positive, got {lr}")

        assert grad_h.shape     == (self.embed_dim,)
        assert grad_W_out.shape == (self.embed_dim, self.vocab_size)

        self.W_in[center_idx] -= lr * grad_h
        self.W_out            -= lr * grad_W_out   # all V columns touched

        assert self.W_in.shape  == (self.vocab_size, self.embed_dim)
        assert self.W_out.shape == (self.embed_dim, self.vocab_size)

    # -- Single train step ---------------------------------------------------

    def train_step(
        self,
        center_idx: int,
        context_idx: int,
        lr: float,
    ) -> float:
        """Run one forward -> loss -> backward -> update step. Returns loss."""
        cache = self.forward(center_idx)
        loss  = self.compute_loss(cache["probs"], context_idx)
        grad_h, grad_W_out = self.backward(cache["probs"], cache["h"], context_idx)
        self.update(center_idx, grad_h, grad_W_out, lr)
        return loss

    # -- Gradient check ------------------------------------------------------

    def gradient_check(
        self,
        center_idx: int,
        context_idx: int,
        epsilon: float = 1e-5,
        num_wout_checks: int = 20,
        seed: int = 123,
        tolerance: float = 1e-5,
    ) -> dict[str, Any]:
        """
        Numerical gradient check using central differences.

            numerical_grad = (L(theta + eps) - L(theta - eps)) / (2 * eps)

        Checks all d elements of W_in[center_idx] and num_wout_checks
        randomly selected elements of W_out.

        Relative error = |analytic - numerical| / (|analytic| + |numerical| + eps)

        Parameters are restored to their original values after each perturbation,
        so the model weights are unchanged after this call.
        """
        if epsilon <= 0.0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        if num_wout_checks <= 0:
            raise ValueError(f"num_wout_checks must be positive, got {num_wout_checks}")
        if tolerance <= 0.0:
            raise ValueError(f"tolerance must be positive, got {tolerance}")

        original_W_in  = self.W_in.copy()
        original_W_out = self.W_out.copy()

        cache    = self.forward(center_idx)
        loss_ref = self.compute_loss(cache["probs"], context_idx)
        grad_h, grad_W_out = self.backward(cache["probs"], cache["h"], context_idx)

        assert np.isfinite(loss_ref)

        details: list[dict[str, Any]] = []
        max_rel_error_w_in  = 0.0
        max_rel_error_w_out = 0.0

        # -- Check W_in[center_idx] all d dimensions -------------------------
        for k in range(self.embed_dim):
            theta = self.W_in[center_idx, k]

            self.W_in[center_idx, k] = theta + epsilon
            loss_plus = self.compute_loss(self.forward(center_idx)["probs"], context_idx)

            self.W_in[center_idx, k] = theta - epsilon
            loss_minus = self.compute_loss(self.forward(center_idx)["probs"], context_idx)

            self.W_in[center_idx, k] = theta   # restore

            assert np.isfinite(loss_plus)
            assert np.isfinite(loss_minus)

            numerical_grad  = float((loss_plus - loss_minus) / (2.0 * epsilon))
            analytical_grad = float(grad_h[k])
            relative_error  = abs(analytical_grad - numerical_grad) / max(
                abs(analytical_grad) + abs(numerical_grad), 1e-8
            )
            max_rel_error_w_in = max(max_rel_error_w_in, relative_error)
            details.append({
                "parameter"      : "W_in",
                "index"          : (center_idx, k),
                "analytical_grad": analytical_grad,
                "numerical_grad" : numerical_grad,
                "relative_error" : relative_error,
            })

        # -- Check W_out random elements -------------------------------------
        rng = np.random.default_rng(seed)
        for _ in range(num_wout_checks):
            row = int(rng.integers(0, self.embed_dim))
            col = int(rng.integers(0, self.vocab_size))
            theta = self.W_out[row, col]

            self.W_out[row, col] = theta + epsilon
            loss_plus = self.compute_loss(self.forward(center_idx)["probs"], context_idx)

            self.W_out[row, col] = theta - epsilon
            loss_minus = self.compute_loss(self.forward(center_idx)["probs"], context_idx)

            self.W_out[row, col] = theta   # restore

            assert np.isfinite(loss_plus)
            assert np.isfinite(loss_minus)

            numerical_grad  = float((loss_plus - loss_minus) / (2.0 * epsilon))
            analytical_grad = float(grad_W_out[row, col])
            relative_error  = abs(analytical_grad - numerical_grad) / max(
                abs(analytical_grad) + abs(numerical_grad), 1e-8
            )
            max_rel_error_w_out = max(max_rel_error_w_out, relative_error)
            details.append({
                "parameter"      : "W_out",
                "index"          : (row, col),
                "analytical_grad": analytical_grad,
                "numerical_grad" : numerical_grad,
                "relative_error" : relative_error,
            })

        # weights must be completely unchanged
        assert np.array_equal(self.W_in,  original_W_in)
        assert np.array_equal(self.W_out, original_W_out)

        passed = (
            max_rel_error_w_in  < tolerance and
            max_rel_error_w_out < tolerance
        )
        return {
            "passed"             : passed,
            "tolerance"          : tolerance,
            "epsilon"            : epsilon,
            "w_in_checks"        : self.embed_dim,
            "w_out_checks"       : num_wout_checks,
            "max_rel_error_w_in" : max_rel_error_w_in,
            "max_rel_error_w_out": max_rel_error_w_out,
            "details"            : details,
        }


# ---------------------------------------------------------------------------
# 3.  TRAINING LOOP
# ---------------------------------------------------------------------------

def train_baseline(
    pairs: list[tuple[int, int]],
    vocab_size: int,
    embed_dim: int = 50,
    lr: float = 0.01,
    epochs: int = 15,
    seed: int = 42,
    log_every: int = 1,
) -> tuple[SkipGramBaseline, list[float]]:
    """
    Train the baseline Skip-gram model (full softmax).

    Part A uses a controlled subset of the corpus so the full-softmax
    cost remains manageable and correctness can be clearly verified.
    Returns the trained model and per-epoch average loss list.
    """
    model = SkipGramBaseline(vocab_size=vocab_size, embed_dim=embed_dim, seed=seed)

    rng       = np.random.default_rng(seed)
    pairs_arr = np.array(pairs, dtype=np.int32)

    epoch_losses: list[float] = []

    print(f"\nTraining -- Baseline Skip-gram (full softmax)")
    print(f"  vocab_size = {vocab_size} | embed_dim = {embed_dim}")
    print(f"  lr = {lr} | epochs = {epochs} | seed = {seed}")
    print(f"  training pairs = {len(pairs):,}")
    print("-" * 52)

    for epoch in range(1, epochs + 1):
        rng.shuffle(pairs_arr)
        total_loss = 0.0

        for center_idx, context_idx in pairs_arr:
            loss = model.train_step(int(center_idx), int(context_idx), lr)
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
    output_path: str = "loss_curve_baseline.png",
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
    ax.plot(epochs, epoch_losses, marker="o", color="steelblue",
            linewidth=2, markersize=5)
    ax.set_title(
        "Part A — Baseline Skip-gram (Full Softmax)\nTraining Loss per Epoch",
        fontsize=13,
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average Cross-Entropy Loss")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Loss curve saved -> {output_path}")

def save_results(
    epoch_losses: list[float],
    gc_result: dict[str, Any],
    corpus_stats: dict[str, int],
    hyperparams: dict[str, Any],
    output_path: str = "results/baseline_results.txt",
) -> None:
    """
    Save training loss per epoch and gradient-check summary to a text file
    inside results/.  No image files are generated from this file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("PART A -- Baseline Skip-gram (Full Softmax)  Results")
    lines.append("=" * 60)

    lines.append("\n[Corpus Statistics]")
    lines.append(f"  Raw sentences          : {corpus_stats['raw_sentences']:,}")
    lines.append(f"  Sentences after filter : {corpus_stats['sentences_filtered']:,}")
    lines.append(f"  Tokens after preproc   : {corpus_stats['tokens']:,}")
    lines.append(f"  Vocabulary size        : {corpus_stats['vocab_size']:,}")
    lines.append(f"  Training pairs         : {corpus_stats['pairs']:,}")

    lines.append("\n[Hyperparameters]")
    for k, v in hyperparams.items():
        lines.append(f"  {k:<22}: {v}")

    lines.append("\n[Training Loss per Epoch]")
    lines.append(f"  {'Epoch':<8} {'Avg Loss':>10}")
    lines.append("  " + "-" * 20)
    for i, loss in enumerate(epoch_losses, start=1):
        lines.append(f"  {i:<8} {loss:>10.4f}")

    lines.append("\n[Gradient Check Summary]")
    status = "PASS" if gc_result["passed"] else "FAIL"
    lines.append(f"  Result               : {status}")
    lines.append(f"  Tolerance            : {gc_result['tolerance']:.0e}")
    lines.append(f"  Epsilon (eps)        : {gc_result['epsilon']:.0e}")
    lines.append(f"  W_in  checks         : {gc_result['w_in_checks']}  (all embed_dim dims)")
    lines.append(f"  W_out checks         : {gc_result['w_out_checks']}")
    lines.append(f"  Max rel error W_in   : {gc_result['max_rel_error_w_in']:.2e}")
    lines.append(f"  Max rel error W_out  : {gc_result['max_rel_error_w_out']:.2e}")

    lines.append("\n[Gradient Check Details -- W_out sample (first 10)]")
    lines.append(
        f"  {'Param':<8} {'Index':<14} {'Analytic':>12} {'Numerical':>12} {'Rel Err':>10}"
    )
    lines.append("  " + "-" * 60)
    wout_details = [d for d in gc_result["details"] if d["parameter"] == "W_out"]
    for d in wout_details[:10]:
        lines.append(
            f"  {'W_out':<8} {str(d['index']):<14}"
            f" {d['analytical_grad']:>12.6f}"
            f" {d['numerical_grad']:>12.6f}"
            f" {d['relative_error']:>10.2e}"
        )

    lines.append("\n[Why Full Softmax is Expensive]")
    lines.append(
        "  At each training step the model computes scores for ALL V words\n"
        "  (s = W_out.T @ h, cost O(V x d)), sums V exponentials for the\n"
        "  normaliser, and updates ALL V columns of W_out.  With V = 100,000\n"
        "  and d = 300, each step costs ~30 M operations.  Negative Sampling\n"
        "  (Part B) reduces this to O(K x d) by updating only K+1 output\n"
        "  vectors, where K = 5, cutting cost by a factor of ~V/K = 20,000."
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
    CORPUS           = "data/corpus.txt"
    WINDOW           = 2
    DIM              = 50
    LR               = 0.01
    EPOCHS           = 10
    SEED             = 42
    MIN_COUNT        = 1
    SUBSET_SENTENCES = 1500   # Part A uses a controlled subset

    print("=" * 60)
    print("PART A -- Baseline Skip-gram with Full Softmax")
    print("=" * 60)

    # -- Preprocessing -------------------------------------------------------
    sentences, vocab, word2idx, idx2word = preprocess_corpus(
        CORPUS, min_count=MIN_COUNT
    )

    # Controlled subset for Part A
    subset        = sentences[:SUBSET_SENTENCES]
    subset_tokens = sum(len(s) for s in subset)

    print(f"\nPart A subset")
    print(f"  Sentences used         : {len(subset):,}")
    print(f"  Tokens in subset       : {subset_tokens:,}")

    pairs = generate_training_pairs(subset, word2idx, window=WINDOW)
    print(f"  Training pairs         : {len(pairs):,}")

    corpus_stats = {
        "raw_sentences"      : len(sentences),
        "sentences_filtered" : len(subset),
        "tokens"             : subset_tokens,
        "vocab_size"         : len(vocab),
        "pairs"              : len(pairs),
    }

    hyperparams = {
        "embed_dim"      : DIM,
        "context_window" : WINDOW,
        "learning_rate"  : LR,
        "epochs"         : EPOCHS,
        "seed"           : SEED,
        "min_count"      : MIN_COUNT,
        "subset_sentences": SUBSET_SENTENCES,
        "objective"      : "full softmax cross-entropy",
    }

    # -- Gradient check BEFORE training --------------------------------------
    print("\n-- Gradient Check (pre-training weights) --")
    gc_model = SkipGramBaseline(
        vocab_size=len(vocab), embed_dim=DIM, seed=SEED
    )
    sample_center, sample_context = pairs[5]
    gc_result = gc_model.gradient_check(
        center_idx     = sample_center,
        context_idx    = sample_context,
        epsilon        = 1e-5,
        num_wout_checks= 20,
        seed           = 123,
        tolerance      = 1e-5,
    )
    status = "PASS" if gc_result["passed"] else "FAIL"
    print(f"  Max rel error W_in  : {gc_result['max_rel_error_w_in']:.2e}")
    print(f"  Max rel error W_out : {gc_result['max_rel_error_w_out']:.2e}")
    print(f"  Result              : {status}")

    # -- Training ------------------------------------------------------------
    model, epoch_losses = train_baseline(
        pairs      = pairs,
        vocab_size = len(vocab),
        embed_dim  = DIM,
        lr         = LR,
        epochs     = EPOCHS,
        seed       = SEED,
        log_every  = 1,
    )

    # -- Save results --------------------------------------------------------
    save_results(
        epoch_losses = epoch_losses,
        gc_result    = gc_result,
        corpus_stats = corpus_stats,
        hyperparams  = hyperparams,
        output_path  = "results/baseline_results.txt",
    )

    # -- Save loss curve PNG (same folder as this script) --------------------
    save_loss_curve(
        epoch_losses = epoch_losses,
        output_path  = "loss_curve_baseline.png",
    )

    # -- Expose embeddings for evaluate.py -----------------------------------
    # W_in rows are the word vectors used for evaluation.
    W_embeddings = model.W_in    # shape (V, d) -- (V x d) convention
    print(f"\nFinal embedding matrix : W_in shape = {W_embeddings.shape}")
    print(f"  V = {len(vocab)}, d = {DIM}")