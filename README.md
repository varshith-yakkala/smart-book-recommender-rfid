# 📚 Smart Book Recommendation System (RFID + AI)

A hybrid AI-based book recommendation system that integrates **RFID hardware (Arduino)** with **Machine Learning (NLP + KNN)** to provide real-time, personalized book suggestions.

---

## 🚀 Overview

This project combines **hardware and artificial intelligence** to create an interactive recommendation system:

* Scan a book using an **RFID tag**
* System identifies the book
* Generates **top 3 similar recommendations**
* Displays results on a **16x2 LCD**

The system uses a **hybrid model** combining:

* NLP (TF-IDF + cosine similarity)
* KNN (content-based filtering)

---

## 🧠 Features

* 🔹 Hybrid recommendation (NLP + KNN)
* 🔹 RFID-based input (real-world interaction)
* 🔹 Author / Genre / Combined filters
* 🔹 User history-based personalization
* 🔹 Real-time LCD output
* 🔹 Evaluation metrics:

  * Accuracy
  * Precision
  * Recall
  * F1 Score
  * Confusion Matrix
* 🔹 Ranking evaluation (Precision@K)

---

## ⚙️ System Architecture

```
RFID Tag → Arduino → Serial Communication → Python AI Model → Recommendations → Arduino → LCD Display
```

---

## 🔌 Hardware Components

* Arduino (Uno/Nano)
* MFRC522 RFID Module
* 16x2 LCD Display (Parallel)
* Buzzer
* Jumper wires

---

## 🔧 Hardware Wiring

### RFID (MFRC522)

| RFID Pin | Arduino Pin |
|----------|-------------|
| SDA (SS) | Pin 10 |
| SCK      | Pin 13 |
| MOSI     | Pin 11 |
| MISO     | Pin 12 |
| RST      | Pin 9  |
| GND      | GND    |
| 3.3V     | 3.3V (**Do NOT use 5V**) |

### LCD (16x2)

| LCD Pin | Arduino Pin |
|---------|-------------|
| RS      | Pin 2 |
| EN      | Pin 3 |
| D4      | Pin 4 |
| D5      | Pin 5 |
| D6      | Pin 6 |
| D7      | Pin 7 |
| VSS     | GND |
| VDD     | 5V |
| VO      | Potentiometer (contrast) |
| RW      | GND |

### Buzzer

| Buzzer Pin | Arduino Pin |
|------------|-------------|
| +          | Pin 8 |
| –          | GND   |

---

## 🗂️ Dataset

The dataset (`books_dataset.csv`) contains:

* Title
* Author
* Genre
* Rating
* Description
* UID (mapped to RFID tags)

---

## 🧪 How It Works

1. RFID tag is scanned
2. Arduino reads UID and sends it to Python via Serial
3. Python maps UID → book title
4. Hybrid model computes similarity scores
5. Top 3 recommendations generated
6. Results sent back to Arduino
7. Displayed on LCD

---

## 🖥️ Running the Project

### 1. Install Dependencies

```bash
pip install pandas numpy scikit-learn pyserial
```

### 2. Run Without Hardware (Demo Mode)

```bash
python evaluate_demo.py
```

### 3. Run Main System (CLI)

```bash
python book_recommender.py
```

### 4. Run With Arduino

```bash
python book_recommender.py --arduino COM3
```

---

## 📊 Evaluation

### CLI Commands

| Command | Description |
|---------|-------------|
| `eval`  | Classification metrics at threshold 0.25 |
| `sweep` | Threshold sweep [0.15 → 0.30] — Precision/Recall tradeoff |
| `rank`  | Precision@3 — multi-signal ranking metric |

### Classification Metrics

* Ground truth: same genre **AND** rating ≥ 4.2
* Negative sampling: 20 random non-recommended books per query
* Threshold: 0.25 (normalised cosine similarity)

### Ranking Metric (Precision@K)

Relevance is scored using 3 signals (≥ 2 required to count as relevant):

| Signal | Condition |
|--------|-----------|
| Genre match | Same genre as query |
| Quality | Rating ≥ 4.2 |
| Author match | Same author as query |

---

## 📺 LCD Output Format

Each recommendation: `Title|Author`

Multiple recommendations:

```
Title1|Author1||Title2|Author2||Title3|Author3
```

* Line 1 → Title (max 16 chars)
* Line 2 → Author (max 16 chars)

---

## 🧠 AI Concepts Used

* K-Nearest Neighbors (KNN)
* TF-IDF Vectorization
* Cosine Similarity
* Hybrid Recommendation System
* User Preference Modeling
* Negative Sampling for Evaluation

---

## ⚠️ Limitations

* Limited NFC tags (demo uses few inputs)
* KNN struggles with unseen categorical data
* Basic personalization (single dominant preference)

---

## 🔮 Future Improvements

* Multi-genre preference handling
* Deep learning embeddings (BERT)
* Mobile/web interface
* Larger dataset integration

---

## 👨‍💻 Author

**Yakkala Sri Varshith**
B.Tech CSE (AI & ML)

---

## ⭐ Acknowledgment

This project demonstrates the integration of **AI and embedded systems** for real-world applications in recommendation systems.
