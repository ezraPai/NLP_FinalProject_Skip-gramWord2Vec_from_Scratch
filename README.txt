README — NLP Final Project

Overview
This project implements Skip-gram Word2Vec from scratch (NumPy only):
- Part A: Baseline (Full Softmax)
- Part B: Negative Sampling
- Part C: Evaluation (similarity, neighbors)
- Part D: Comparison with Gensim

Requirements
- Python >= 3.9
Install dependencies:
pip install numpy matplotlib gensim

Reproducibility (Main Results)

1. Prepare data
Ensure the dataset exists:
data/corpus.txt

2. Run full pipeline
python train.py

What this does
- Trains baseline and negative sampling models
- Generates loss curves
- Evaluates embeddings
- Compares with Gensim

Outputs
Results are saved in:
results/

Includes:
- Model results
- Evaluation metrics
- Gensim comparison
- Visualization plots

Key Settings (Reproducibility)
- Embedding dim: 50
- Epochs: 15
- Learning rate: 0.01
- Negative samples: 5
- Random seed: 42 (fixed)

Notes
- Core implementation uses NumPy only
- Gensim is used only for comparison
- Pipeline is deterministic (fixed seed)
