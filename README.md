# 📚 Smart Book Recommendation System

An AI-powered book recommender that uses **RFID scanning** (Arduino) to identify a scanned book and instantly suggest similar titles — displayed on an LCD screen.

## 🧠 Model Architecture

| Component | Details |
|-----------|---------|
| **NLP Engine** | TF-IDF on description + genre + author (cosine similarity) |
| **KNN Engine** | One-hot genre (×2 weight) + author + normalised rating |
| **Hybrid Scorer** | α·NLP + (1−α)·KNN, α = 0.7 |
| **Scores normalised** | Min-max to [0,1] before thresholding |

## 🗂️ Project Structure

```
project/
├── new/
│   ├── book_recommender.py   # Main backend (hybrid AI + evaluation)
│   ├── books_dataset.csv     # 190-book dataset with UIDs, genres, ratings
│   └── evaluate_demo.py      # Standalone evaluation demo
├── book_ai.py                # Lightweight KNN-only version (Arduino loop)
├── uid_mappings.json         # RFID UID → book title map
└── sketch_apr22b/            # Arduino sketch (LCD + RFID reader)
```

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas numpy scikit-learn pyserial
```

### Run (CLI mode — no Arduino needed)
```bash
cd new
python book_recommender.py
```
Type a book title at the prompt to get recommendations.

### Run (Arduino RFID mode)
```bash
python book_recommender.py --arduino COM3
```

## 📊 Evaluation Commands

Inside the CLI, type:

| Command | Description |
|---------|-------------|
| `eval`  | Classification metrics at threshold 0.25 |
| `sweep` | Threshold sweep [0.15 → 0.30] — Precision/Recall tradeoff |
| `rank`  | **Precision@3** — multi-signal ranking metric (genre + rating + author) |

### Evaluation Design

- **Ground truth**: relevant = same genre **AND** rating ≥ 4.2
- **Negative sampling**: 20 random non-recommended books per query (real TN/FP)
- **Precision@K relevance**: ≥ 2 of 3 signals (genre match, rating ≥ 4.2, author match)

## 🔌 Hardware

- Arduino Uno / Nano
- RC522 RFID reader
- 16×2 I2C LCD display
- RFID cards/tags mapped to books via `uid_mappings.json`

## 📄 License

MIT
