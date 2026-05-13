"""
train.py
--------
Master training script for the Word2Vec Final Project.

Runs the full pipeline in order:
  1. Preprocess corpus (shared for both models)
  2. Part A -- train Baseline Skip-gram (full softmax, subset)
               gradient check, loss curve, results
  3. Part B -- train Neg. Sampling Skip-gram (full corpus)
               loss curve, results
  4. Part C -- evaluate both models using the weights already in memory
               cosine similarity, nearest neighbours, results
  5. Part D -- train Gensim Word2Vec and compare with scratch models
               similarity table, neighbour comparison, technical discussion

Trained weights are passed directly to evaluate.py -- no retraining.

Usage:
  python train.py

All outputs:
  loss_curve_baseline.png
  loss_curve_neg_sampling.png
  results/baseline_results.txt
  results/neg_sampling_results.txt
  results/evaluation_results.txt
  results/gensim_comparison.txt
  results/gensim_similarity_comparison.png
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

from baseline_skipgram import (
    SkipGramBaseline,
    preprocess_corpus,
    generate_training_pairs,
    train_baseline,
    save_loss_curve       as save_loss_curve_baseline,
    save_results          as save_results_baseline,
)

from negative_sampling import (
    SkipGramNegSampling,
    preprocess_corpus     as preprocess_corpus_ns,
    generate_training_pairs as generate_training_pairs_ns,
    train_neg_sampling,
    save_loss_curve       as save_loss_curve_ns,
    save_results          as save_results_ns,
)

from evaluate import run_evaluation

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

CORPUS           = "data/corpus.txt"
WINDOW           = 2
DIM              = 50
LR               = 0.01
EPOCHS           = 10
SEED             = 42
MIN_COUNT        = 1
SUBSET_SENTENCES = 1500   # Part A controlled subset
K_NEG            = 5      # Part B negative samples

# ---------------------------------------------------------------------------
# 1.  PREPROCESS  (run once, shared vocab for both models)
# ---------------------------------------------------------------------------

print("=" * 60)
print("WORD2VEC FINAL PROJECT -- Full Training Pipeline")
print("=" * 60)

print("\n[Preprocessing]")
sentences, vocab, word2idx, idx2word = preprocess_corpus(
    CORPUS, min_count=MIN_COUNT
)

# Part B also needs the frequency array -- use the NS version of preprocess
_, _, _, _, freq = preprocess_corpus_ns(CORPUS, min_count=MIN_COUNT)

# ---------------------------------------------------------------------------
# 2.  PART A -- Baseline Skip-gram (full softmax, controlled subset)
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("PART A -- Baseline Skip-gram (Full Softmax)")
print("=" * 60)

subset        = sentences[:SUBSET_SENTENCES]
subset_tokens = sum(len(s) for s in subset)
pairs_a       = generate_training_pairs(subset, word2idx, window=WINDOW)

print(f"\nPart A subset")
print(f"  Sentences used         : {len(subset):,}")
print(f"  Tokens in subset       : {subset_tokens:,}")
print(f"  Training pairs         : {len(pairs_a):,}")

corpus_stats_a = {
    "raw_sentences"      : len(sentences),
    "sentences_filtered" : len(subset),
    "tokens"             : subset_tokens,
    "vocab_size"         : len(vocab),
    "pairs"              : len(pairs_a),
}
hyperparams_a = {
    "embed_dim"       : DIM,
    "context_window"  : WINDOW,
    "learning_rate"   : LR,
    "epochs"          : EPOCHS,
    "seed"            : SEED,
    "min_count"       : MIN_COUNT,
    "subset_sentences": SUBSET_SENTENCES,
    "objective"       : "full softmax cross-entropy",
}

# -- Gradient check (before training) ----------------------------------------
print("\n-- Gradient Check (pre-training weights) --")
gc_model = SkipGramBaseline(vocab_size=len(vocab), embed_dim=DIM, seed=SEED)
sample_center, sample_context = pairs_a[5]
gc_result = gc_model.gradient_check(
    center_idx      = sample_center,
    context_idx     = sample_context,
    epsilon         = 1e-5,
    num_wout_checks = 20,
    seed            = 123,
    tolerance       = 1e-5,
)
status = "PASS" if gc_result["passed"] else "FAIL"
print(f"  Max rel error W_in  : {gc_result['max_rel_error_w_in']:.2e}")
print(f"  Max rel error W_out : {gc_result['max_rel_error_w_out']:.2e}")
print(f"  Result              : {status}")

# -- Train -------------------------------------------------------------------
model_a, losses_a = train_baseline(
    pairs      = pairs_a,
    vocab_size = len(vocab),
    embed_dim  = DIM,
    lr         = LR,
    epochs     = EPOCHS,
    seed       = SEED,
    log_every  = 1,
)

# -- Save --------------------------------------------------------------------
save_results_baseline(
    epoch_losses = losses_a,
    gc_result    = gc_result,
    corpus_stats = corpus_stats_a,
    hyperparams  = hyperparams_a,
    output_path  = "results/baseline_results.txt",
)
save_loss_curve_baseline(
    epoch_losses = losses_a,
    output_path  = "loss_curve_baseline.png",
)

# keep weights in memory -- passed to evaluate later
W_baseline = model_a.W_in   # shape (V, d)

# ---------------------------------------------------------------------------
# 3.  PART B -- Neg. Sampling (full corpus)
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("PART B -- Skip-gram with Negative Sampling")
print("=" * 60)

pairs_b      = generate_training_pairs_ns(sentences, word2idx, window=WINDOW)
total_tokens = sum(len(s) for s in sentences)

print(f"\nFull corpus training")
print(f"  Sentences              : {len(sentences):,}")
print(f"  Tokens after preproc   : {total_tokens:,}")
print(f"  Training pairs         : {len(pairs_b):,}")
print(f"  Neg. samples K         : {K_NEG}")

corpus_stats_b = {
    "raw_sentences"      : len(sentences),
    "sentences_filtered" : len(sentences),
    "tokens"             : total_tokens,
    "vocab_size"         : len(vocab),
    "pairs"              : len(pairs_b),
}
hyperparams_b = {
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

# -- Train -------------------------------------------------------------------
model_b, losses_b = train_neg_sampling(
    pairs      = pairs_b,
    vocab_size = len(vocab),
    freq       = freq,
    embed_dim  = DIM,
    lr         = LR,
    epochs     = EPOCHS,
    k_neg      = K_NEG,
    seed       = SEED,
    log_every  = 1,
)

# -- Save --------------------------------------------------------------------
save_results_ns(
    epoch_losses = losses_b,
    corpus_stats = corpus_stats_b,
    hyperparams  = hyperparams_b,
    output_path  = "results/neg_sampling_results.txt",
)
save_loss_curve_ns(
    epoch_losses = losses_b,
    output_path  = "loss_curve_neg_sampling.png",
)

# keep weights in memory -- passed to evaluate later
W_ns = model_b.W_in   # shape (V, d)

# ---------------------------------------------------------------------------
# 4.  PART C -- Evaluation (no retraining -- uses weights from above)
# ---------------------------------------------------------------------------

run_evaluation(
    W_baseline  = W_baseline,
    word2idx_b  = word2idx,
    idx2word_b  = idx2word,
    W_ns        = W_ns,
    word2idx_ns = word2idx,
    idx2word_ns = idx2word,
    output_path = "results/evaluation_results.txt",
)

# ---------------------------------------------------------------------------
# 5.  PART D -- Gensim Comparison (uses weights from Parts A & B in memory)
# ---------------------------------------------------------------------------

from evaluate import run_gensim_comparison

run_gensim_comparison(
    sentences   = sentences,
    W_baseline  = W_baseline,
    word2idx    = word2idx,
    idx2word    = idx2word,
    W_ns        = W_ns,
    embed_dim   = DIM,
    window      = WINDOW,
    min_count   = MIN_COUNT,
    epochs      = EPOCHS,
    seed        = SEED,
    k_neg       = K_NEG,
    output_path = "results/gensim_comparison.txt",
    chart_path  = "results/gensim_similarity_comparison.png",
)

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("Pipeline complete. Output files:")
print("  loss_curve_baseline.png")
print("  loss_curve_neg_sampling.png")
print("  results/baseline_results.txt")
print("  results/neg_sampling_results.txt")
print("  results/evaluation_results.txt")
print("  results/gensim_comparison.txt")
print("  results/gensim_similarity_comparison.png")
print("=" * 60)