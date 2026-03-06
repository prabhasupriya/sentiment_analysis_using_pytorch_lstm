# IMDB Sentiment Analysis using LSTM

## Project Objective
To build a recurrent neural network using PyTorch to classify the sentiment of movie reviews with >80% accuracy.
## Dataset Info
**Dataset Used:** IMDB Movie Reviews Dataset (Binary sentiment classification).

**Source:** Loaded via the Hugging Face datasets library for efficient batching and preprocessing.

**Split:** 25,000 reviews for training and 25,000 for testing.

## Model Weights & Files
The **models/** directory contains the saved state dictionaries for each stage of the project:

**best_baseline.pth**: Contains the weights of the Single-Layer LSTM (Baseline model).

**best_multilayer_lstm.pth**: Contains the weights of the Two-Layer (Stacked) LSTM.

**best_bidi_model.pth**: Contains the weights of the Bidirectional LSTM, our final and best-performing model (85.15% accuracy).
## Model Evolution & Results
1. **Baseline (Single-Layer LSTM):** Achieved ~83.6% Accuracy.
2. **Stacked LSTM (2 Layers):** Improved stability, reaching ~85.0% Accuracy.
3. **Bidirectional LSTM:** Final model architecture achieving **85.15% Accuracy**.

## Key Features
- **Preprocessing:** Tokenization via NLTK, stop-word handling, and sequence padding to 200 tokens.
- **Optimization:** Trained using Adam optimizer and BCEWithLogitsLoss.
- **Visualization:** Includes t-SNE word embedding plots and Confusion Matrices.
- **t-SNE (t-Distributed Stochastic Neighbor Embedding)**
**Full Form** : t-Distributed Stochastic Neighbor Embedding.

**What it is**: A non-linear dimensionality reduction technique specifically designed for visualizing high-dimensional data.

**Why we used it:** Our word embeddings are high-dimensional vectors (128 dimensions). Humans can't visualize 128D space. t-SNE "squashes" these vectors into a 2D map.

**What it proves:** It demonstrates that the model learned semantic relationships. In the plot, "positive" words (like excellent, masterpiece) should cluster together, while "negative" words (like waste, boring) should form their own separate clusters. This proves the LSTM understands word meaning, not just patterns.

## Performance Metrics
- **Accuracy:** 0.85
- **F1-Score:** 0.86 (Positive) / 0.85 (Negative)

https://youtu.be/8SmpqFAYov4