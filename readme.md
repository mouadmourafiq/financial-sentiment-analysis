# 📈 Financial Sentiment Analysis — TextBlob vs VADER vs FinBERT

> Comparative study of three NLP sentiment models on financial text, with a live Streamlit dashboard powered by real market news.

---

## 🎯 Project Overview

This project benchmarks three sentiment analysis approaches — **TextBlob**, **VADER**, and **FinBERT** — on two financial datasets, then deploys them on live news fetched via `yfinance`. Results are visualized in an interactive Streamlit dashboard.

**Key results at a glance:**

| Model | PhraseBank Accuracy | Twitter Accuracy | Inference Time |
|---|---|---|---|
| TextBlob | 54.3% | 49.4% | **2.1s** |
| VADER | 57.2% | 47.7% | 101.7s |
| FinBERT (CPU) | **97.2%** | **70.5%** | 1316.2s |
| FinBERT (GPU) | **97.2%** | **70.5%** | **26.8s** ⚡ |

> FinBERT GPU achieves a **×49 speedup** vs CPU — well beyond the projected 20–30×.

---

## 🗂 Project Structure

```
├── data/
│   ├── raw/
│   │   ├── financial_phrasebank.csv          # Financial PhraseBank dataset
│   │   └── twitter_financial_sentiment.csv   # Kaggle Twitter financial news
│   ├── processed/
│   │   ├── processed_financial_phrasebank.csv
│   │   └── processed_twitter_financial_sentiment.csv
│   └── results/
│       ├── predictions_phrasebank.csv        # Model predictions — PhraseBank
│       ├── predictions_phrasebank_gpu.csv    # FinBERT GPU predictions
│       ├── predictions_twitter.csv           # Model predictions — Twitter
│       ├── predictions_twitter_gpu.csv       # FinBERT GPU predictions
│       ├── live_news_sentiment.csv           # Live yfinance news + sentiment
│       ├── comparison_table.csv              # Evaluation metrics summary
│       ├── benchmark.json                    # Inference timing (CPU)
│       └── benchmark_updated.json           # Inference timing (CPU + GPU)
│
├── src/
│   ├── preprocessing.py                      # Text cleaning utilities
│   ├── textblob_model.py                     # TextBlob inference
│   ├── vader_model.py                        # VADER inference
│   └── finbert_model.py                      # FinBERT (HuggingFace) inference
│
├── notebooks/
│   ├── 01_exploration.ipynb                  # EDA on both datasets
│   ├── 02_preprocessing.ipynb                # Cleaning pipeline
│   ├── 03_models.ipynb                       # Run all three models (CPU)
│   ├── 04_evaluation.ipynb                   # Metrics & comparison table
│   └── 05_yfinance.ipynb                     # Live news fetching & scoring
│
├── app.py                                    # Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/financial-sentiment-analysis.git
cd financial-sentiment-analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**Core dependencies:**
- `transformers`, `torch` — FinBERT
- `textblob`, `vaderSentiment` — lexicon models
- `yfinance` — live news fetching
- `streamlit`, `plotly` — dashboard
- `pandas`, `scikit-learn` — data & evaluation

---

## 🚀 Reproducing the Results

Run the notebooks in order:

```bash
# Step 1 — Exploratory data analysis
jupyter notebook notebooks/01_exploration.ipynb

# Step 2 — Preprocess both datasets
jupyter notebook notebooks/02_preprocessing.ipynb

# Step 3 — Run all three models (CPU)
jupyter notebook notebooks/03_models.ipynb

# Step 4 — Compute evaluation metrics
jupyter notebook notebooks/04_evaluation.ipynb

# Step 5 — Fetch live news and score with all models
jupyter notebook notebooks/05_yfinance.ipynb
```

### ⚡ FinBERT GPU (Google Colab)

For the GPU benchmark, open `03_models.ipynb` in [Google Colab](https://colab.research.google.com/) with a T4/A100 runtime. The FinBERT pipeline auto-detects CUDA:

```python
device = 0 if torch.cuda.is_available() else -1
```

After running, update `data/results/benchmark_updated.json` with the GPU time and copy the GPU predictions back locally.

---

## 📊 Running the Dashboard

```bash
streamlit run app.py
```

The dashboard has four tabs:

| Tab | Content |
|---|---|
| 📰 Actualités & Sentiment | Live news articles per ticker with FinBERT sentiment distribution |
| 🔍 Comparaison des modèles | Agreement rates and cross-tabulation matrices between models |
| 📊 Métriques (datasets) | Accuracy & F1 macro bar charts — PhraseBank vs Twitter |
| ⚡ Benchmark | Inference time comparison including GPU speedup |

---

## 🧹 Preprocessing

Two cleaning functions are used depending on the model:

**`clean_text`** (TextBlob / VADER) — lowercases, removes URLs, mentions, hashtag symbols, and special characters.

**`clean_for_finbert`** (FinBERT) — preserves case and punctuation (important for the transformer), strips URLs and mentions, and truncates to 400 words to fit the 512-token limit.

Tweets that became empty after cleaning (emoji-only, URL-only, mention-only) were removed — 7 rows out of 9,543 in the Twitter dataset.

---

## 📈 Results

### Accuracy & F1 Macro

| Dataset | Model | Accuracy | F1 Macro |
|---|---|---|---|
| PhraseBank | TextBlob | 0.543 | 0.467 |
| PhraseBank | VADER | 0.572 | 0.488 |
| PhraseBank | **FinBERT** | **0.972** | **0.963** |
| Twitter | TextBlob | 0.494 | 0.386 |
| Twitter | VADER | 0.477 | 0.435 |
| Twitter | **FinBERT** | **0.705** | **0.657** |

### Inference Benchmark (PhraseBank + Twitter combined, n ≈ 11,795)

| Model | Time | Notes |
|---|---|---|
| TextBlob | 2.09s | Pure Python, very fast |
| VADER | 101.71s | Rule-based, moderate |
| FinBERT CPU | 1316.24s | Deep learning, slow on CPU |
| **FinBERT GPU** | **26.8s** | **×49 speedup vs CPU** |

---

## 🧠 Models

### TextBlob
Rule-based polarity scoring using a lexicon. Thresholds: `> 0.05` → positive, `< -0.05` → negative. Fast but domain-agnostic — struggles with financial jargon.

### VADER
Valence Aware Dictionary and sEntiment Reasoner. Designed for social media text, handles punctuation and capitalization. Better than TextBlob on Twitter data but still lexicon-limited.

### FinBERT
`ProsusAI/finbert` from HuggingFace — a BERT model fine-tuned specifically on financial communications (earnings calls, news, analyst reports). Dominates both datasets by a large margin, especially on formal financial language (PhraseBank: 97.2% accuracy).

---

## 📌 Key Takeaways

- **Domain matters**: FinBERT's financial fine-tuning is decisive — +40pp accuracy over VADER on PhraseBank.
- **Twitter is harder**: Even FinBERT drops to 70.5% on tweets, reflecting the noise and informality of social media.
- **GPU is essential for production**: FinBERT CPU takes 22 minutes for ~12k samples; GPU brings it to 27 seconds — making real-time pipelines viable.
- **TextBlob/VADER remain useful** as baselines or when low-latency inference on commodity hardware is required.

---

## 📄 Datasets

| Dataset | Source | Size | Labels |
|---|---|---|---|
| Financial PhraseBank | [Hugging Face – financial_phrasebank](https://huggingface.co/datasets/financial_phrasebank) | 2,264 sentences | positive / neutral / negative |
| Twitter Financial News | [Hugging Face – zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) | 9,543 tweets | positive / neutral / negative |
---

## 👤 Author

Built as part of a comparative NLP study on financial sentiment analysis.

---

## 📝 License

MIT
