# PPO-DMRGT (Phase 1)

PPO-Guided Dynamic Multi-Relation Graph Transformer for Adaptive Multi-Objective Portfolio Optimization.

Phase 1 focuses entirely on building the **prediction framework**, which downloads stock data, performs feature engineering, constructs dynamic multi-relation graphs, trains a Spatio-Temporal Graph Transformer, and predicts next-day returns.

---

## Table of Contents
1. [Technology Stack](#technology-stack)
2. [Folder Structure](#folder-structure)
3. [Features & Normalization](#features--normalization)
4. [Dynamic Multi-Relation Graph Fusion](#dynamic-multi-relation-graph-fusion)
5. [Model Architecture](#model-architecture)
6. [Loss Function](#loss-function)
7. [Installation & Requirements](#installation--requirements)
8. [Usage & Sample Execution](#usage--sample-execution)
9. [Outputs](#outputs)

---

## Technology Stack
- **Core**: Python 3.11/3.13, PyTorch, PyTorch Geometric
- **Data & Features**: NumPy, Pandas, Scikit-Learn, yfinance, pandas-ta
- **Graphs**: NetworkX
- **Visualization**: Matplotlib
- **Configuration**: PyYAML

---

## Folder Structure
```text
ppo_dmrgt/
├── config/
│   └── config.yaml               # Model, training, and data configurations
├── data/
│   ├── raw/                      # Downloaded raw CSV data from yfinance
│   ├── processed/                # Preprocessed and normalized features
│   └── metadata/                 # Valid tickers and normalization statistics
├── src/
│   ├── preprocessing/
│   │   ├── download_data.py      # yfinance data downloader
│   │   ├── indicators.py         # Technical indicator calculator
│   │   ├── feature_builder.py    # Date alignment & z-score normalizer
│   │   └── dataset.py            # Sequence windows PyTorch Dataset
│   ├── graph/
│   │   ├── sector_graph.py       # Static sector relation matrix
│   │   ├── correlation_graph.py  # Dynamic correlation similarity
│   │   ├── volatility_graph.py   # Dynamic volatility similarity
│   │   ├── momentum_graph.py     # Dynamic momentum similarity
│   │   └── graph_builder.py      # Graph fusion calculator
│   ├── models/
│   │   ├── graph_transformer.py  # Spatio-Temporal model wrapper
│   │   ├── attention.py          # Graph-Aware Multi-Head Attention
│   │   ├── layers.py             # Embedding & transformer blocks
│   │   └── loss.py               # Combined MSE, BCE, and Smoothness Loss
│   ├── training/
│   │   ├── trainer.py            # Train & Validation epoch runner
│   │   └── evaluator.py          # Testing & evaluation metrics calculator
│   ├── utils/
│   │   ├── seed.py               # Reproducible seed utility
│   │   ├── logger.py             # Console and file logger
│   │   └── metrics.py            # Evaluation metrics (RMSE, Accuracy, etc.)
│   └── train.py                  # End-to-end pipeline coordinator
├── outputs/                      # Saved models, logs, metrics, plots, and predictions
├── requirements.txt              # Project package dependencies
└── README.md                     # Documentation
```

---

## Features & Normalization

We calculate a total of **16 features** for each stock:
1. **Price Features**: Open, High, Low, Close, Volume
2. **Returns**: Daily Return, Log Return
3. **Technical Indicators**: RSI(14), MACD, MACD Signal, Bollinger Upper, Bollinger Lower, ATR, Momentum
4. **Volatility Features**: 20-day Rolling Volatility, 60-day Rolling Volatility

All features are normalized per-stock using **Z-Score Normalization** based on training set statistics to avoid lookahead bias. The target variable is the raw next-day stock return:
$$\text{target}_t = \frac{\text{Close}_{t+1} - \text{Close}_t}{\text{Close}_t}$$

---

## Dynamic Multi-Relation Graph Fusion

We build 4 separate relation adjacency matrices ($N \times N$, where $N$ is the number of stocks):
1. **Sector Graph**: Binary matrix (1 if same sector, 0 otherwise)
2. **Correlation Graph**: $|\text{corr}_{i,j}|$ calculated over a rolling 60-day return window.
3. **Volatility Graph**: Volatility similarity $1 / (1 + |\text{vol}_i - \text{vol}_j|)$ using 20-day rolling volatility.
4. **Momentum Graph**: Momentum similarity $1 / (1 + |\text{momentum}_i - \text{momentum}_j|)$.

The final fused graph $A_t$ for day $t$ is calculated as:
$$A_t = \alpha A_{\text{sector}} + \beta A_{\text{correlation}, t} + \gamma A_{\text{volatility}, t} + \delta A_{\text{momentum}, t}$$
Using initial weights: $\alpha=0.25$, $\beta=0.35$, $\gamma=0.20$, $\delta=0.20$.

---

## Model Architecture

The Spatio-Temporal Graph Transformer processes the input sequence:
1. **Temporal Embedding Layer**: A GRU embeds the temporal sequence `[num_stocks, lookback_window, feature_dim]` into `[num_stocks, embed_dim]`.
2. **Graph-Aware Multi-Head Attention**: Modifies query-key scores with the fused adjacency matrix as an attention bias:
   $$\text{Attention}(Q, K, V, A) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_{\text{head}}}} + A\right) V$$
3. **Stacked Transformer Encoder Layers**: Passes embeddings through 2 layers containing the attention block and a position-wise feedforward network.
4. **MLP Head**: Linear layers mapping stock embeddings of size `embed_dim` to predict both the continuous next-day return and its positive/negative direction logit.

---

## Loss Function

The model is trained using a multi-objective loss function:
$$\mathcal{L} = 0.6 \mathcal{L}_{\text{MSE}} + 0.3 \mathcal{L}_{\text{BCE}} + 0.1 \mathcal{L}_{\text{smooth}}$$
Where:
- $\mathcal{L}_{\text{MSE}}$: Prediction regression loss (Mean Squared Error).
- $\mathcal{L}_{\text{BCE}}$: Return direction classification loss (Binary Cross Entropy).
- $\mathcal{L}_{\text{smooth}}$: Graph smoothness regularizer forcing connected nodes to have similar predictions:
  $$\mathcal{L}_{\text{smooth}} = \frac{1}{N^2} \sum_{i,j} A_{i,j} (\hat{y}_i - \hat{y}_j)^2$$

---

## Installation & Requirements

Install all requirements in your active Python environment:
```bash
pip install -r requirements.txt
```

---

## Usage & Sample Execution

Run the complete pipeline end-to-end:
```bash
python src/train.py
```

### Options:
- `--force-download`: Force download of fresh stock price data from yfinance.
- `--force-process`: Recompute features and normalizations even if cached files exist.
- `--config`: Specify custom YAML configuration file (default is `config/config.yaml`).

---

## Outputs
After completion, all results are saved in the `outputs/` directory:
- `best_model.pt`: Saved weights of the model with the lowest validation loss.
- `metrics.json`: Final prediction and classification metrics (RMSE, MAE, Accuracy, F1, Directional Accuracy) for validation and test splits.
- `training_loss.png`: Plot of training vs validation loss across epochs.
- `validation_loss.png`: Validation loss curve.
- `predictions.csv`: Model predictions vs true labels for the test set (Date, Ticker, True_Return, Pred_Return, True_Direction, Pred_Direction_Logit).
- `experiment_summary.txt`: A text summary of hyper-parameters and final metrics.
