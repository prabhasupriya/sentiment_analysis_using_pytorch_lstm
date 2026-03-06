# IMDB Sentiment Analysis using LSTM

## Project Objective
To build a recurrent neural network using PyTorch to classify the sentiment of movie reviews with >80% accuracy.
## Dataset Info
**Dataset Used:** IMDB Movie Reviews Dataset (Binary sentiment classification).

**Dataset &Preprocessing Source:** Loaded via the Hugging Face datasets library (IMDB Dataset).

**Data Split (70/15/15):** To ensure a professional machine learning workflow and prevent data leakage, the 50,000 total reviews were combined and re-split into the following sets:

**Training Set (70%):** 35,000 reviews (Used to train the model weights).

**Validation Set (15%):** 7,500 reviews (Used for hyperparameter tuning and model checkpointing).

**Test Set (15%):** 7,500 reviews (Held out for final evaluation to determine real-world performance).

**Preprocessing:** 
Tokenization using NLTK.

Lowercasing and punctuation removal.

Vocabulary size capped at 10,000 most frequent tokens.

**Padding & Truncating:** All sequences were standardized to a length of 200 tokens.

## Model Weights & Files
The **models/** directory contains the saved state dictionaries for each stage of the project:

**best_baseline.pth**: Contains the weights of the Single-Layer LSTM (Baseline model).

**best_multilayer_lstm.pth**: Contains the weights of the Two-Layer (Stacked) LSTM.

**best_bidi_model.pth**: Contains the weights of the Bidirectional LSTM, our final and best-performing model (85.15% accuracy).
## Model Evolution & Results
1. **Baseline (Single-Layer LSTM):** Achieved ~83.6% Accuracy.
2. **Stacked LSTM (2 Layers):** Improved stability, reaching ~88.0% Accuracy.
3. **Bidirectional LSTM:** Final model architecture achieving **85.96% Accuracy**.

## Key Features
- **Preprocessing:** Tokenization via NLTK, stop-word handling, and sequence padding to 200 tokens.
- **Optimization:** Trained using Adam optimizer and BCEWithLogitsLoss.
- **Visualization:** Includes t-SNE word embedding plots and Confusion Matrices.
**Architecture Rationale:** Used Bidirectional LSTM to capture context from both directions of a review and Dropout (0.5) to prevent overfitting, ensuring the model generalizes well to new movie reviews.
- **t-SNE (t-Distributed Stochastic Neighbor Embedding)**
**Full Form** : t-Distributed Stochastic Neighbor Embedding.

**What it is**: A non-linear dimensionality reduction technique specifically designed for visualizing high-dimensional data.

**Why we used it:** Our word embeddings are high-dimensional vectors (128 dimensions). Humans can't visualize 128D space. t-SNE "squashes" these vectors into a 2D map.

**What it proves:** It demonstrates that the model learned semantic relationships. In the plot, "positive" words (like excellent, masterpiece) should cluster together, while "negative" words (like waste, boring) should form their own separate clusters. This proves the LSTM understands word meaning, not just patterns.

## Performance Metrics
- **Accuracy:** 0.85
- **F1-Score:** 0.86 (Positive) / 0.85 (Negative)


**[Click here to watch the Project Video](https://youtu.be/8SmpqFAYov4)**