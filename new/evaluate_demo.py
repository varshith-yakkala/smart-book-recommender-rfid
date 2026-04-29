"""
=============================================================
  Book Recommender — Standalone Evaluation & Demo Script
  Run this to test all modes WITHOUT hardware connected.
=============================================================
  Usage:
    python evaluate_demo.py
=============================================================
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

# Reuse core classes from the main module (no serial import needed)
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

DATASET_PATH = "books_dataset.csv"
TOP_N        = 3


# ── Lightweight inline copies of core classes ─────────────

def load_data(path):
    df = pd.read_csv(path)
    df["title"]       = df["title"].fillna("Unknown")
    df["author"]      = df["author"].fillna("Unknown")
    df["genre"]       = df["genre"].fillna("General")
    df["description"] = df["description"].fillna("")
    df["rating"]      = pd.to_numeric(df["rating"], errors="coerce").fillna(3.0)
    scaler = MinMaxScaler()
    df["rating_norm"] = scaler.fit_transform(df[["rating"]]).flatten()
    return df


def build_nlp_sim(df):
    corpus = df["description"] + " " + df["genre"] + " " + df["author"]
    vec    = TfidfVectorizer(stop_words="english", max_features=5000)
    mat    = vec.fit_transform(corpus)
    return cosine_similarity(mat)


def build_knn_sim(df):
    genre_d  = pd.get_dummies(df["genre"],  prefix="g")
    author_d = pd.get_dummies(df["author"], prefix="a")
    feat     = pd.concat([genre_d, author_d, df[["rating_norm"]]], axis=1).fillna(0)
    return cosine_similarity(feat.values)


def hybrid_sim(nlp_sim, knn_sim, alpha=0.6):
    return alpha * nlp_sim + (1 - alpha) * knn_sim


def recommend(idx, sim_matrix, df, n=TOP_N,
              filter_genre=None, filter_author=None, min_rating=0.0):
    scores = sim_matrix[idx].copy()
    mask   = np.ones(len(df), dtype=bool)
    mask[idx] = False
    if filter_genre:
        mask &= (df["genre"].str.lower() == filter_genre.lower()).values
    if filter_author:
        mask &= (df["author"].str.lower() == filter_author.lower()).values
    if min_rating:
        mask &= (df["rating"] >= min_rating).values
    cands = np.where(mask)[0]
    if len(cands) == 0:
        return pd.DataFrame()
    top = cands[np.argsort(scores[cands])[::-1][:n]]
    r   = df.iloc[top][["title", "author", "genre", "rating"]].copy()
    r["score"] = scores[top]
    return r.reset_index(drop=True)


def evaluate(df, sim_matrix, n_samples=25):
    all_true, all_pred = [], []
    indices = np.random.choice(len(df), min(n_samples, len(df)), replace=False)
    for idx in indices:
        qg   = df.iloc[idx]["genre"]
        recs = recommend(idx, sim_matrix, df)
        if recs.empty:
            continue
        for _, row in recs.iterrows():
            all_true.append(1 if row["genre"] == qg else 0)
            all_pred.append(1)

    n_neg = len(all_true)
    all_true += [0] * n_neg
    all_pred += [0] * n_neg

    return {
        "accuracy" : accuracy_score(all_true, all_pred),
        "precision": precision_score(all_true, all_pred, zero_division=0),
        "recall"   : recall_score(all_true, all_pred, zero_division=0),
        "f1"       : f1_score(all_true, all_pred, zero_division=0),
        "cm"       : confusion_matrix(all_true, all_pred),
    }


def print_metrics(label, metrics):
    print(f"\n  ── {label} ──")
    print(f"    Accuracy  : {metrics['accuracy']:.4f}")
    print(f"    Precision : {metrics['precision']:.4f}")
    print(f"    Recall    : {metrics['recall']:.4f}")
    print(f"    F1 Score  : {metrics['f1']:.4f}")
    cm = metrics["cm"]
    print(f"    Confusion Matrix:")
    print(f"      TN={cm[0][0]:>4}  FP={cm[0][1]:>4}")
    print(f"      FN={cm[1][0]:>4}  TP={cm[1][1]:>4}")


def demo_recommendations(df, sim_matrix, label, query_titles):
    print(f"\n{'='*55}")
    print(f"  DEMO — {label}")
    print(f"{'='*55}")
    for title in query_titles:
        matches = df[df["title"].str.lower() == title.lower()]
        if matches.empty:
            print(f"  [!] '{title}' not found in dataset.")
            continue
        idx  = matches.index[0]
        recs = recommend(idx, sim_matrix, df)
        print(f"\n  Query: {title}")
        print(f"  {'─'*50}")
        for i, (_, row) in enumerate(recs.iterrows(), 1):
            print(f"  {i}. {row['title']}")
            print(f"     {row['author']} | {row['genre']} "
                  f"| ★ {row['rating']:.1f} | sim={row['score']:.4f}")


# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  Smart Book Recommender — Evaluation & Demo")
    print("="*55)

    # 1. Load data
    print("\n[1/4] Loading dataset …")
    df = load_data(DATASET_PATH)
    print(f"      {len(df)} books loaded.")

    # 2. Build similarity matrices
    print("[2/4] Building similarity matrices …")
    nlp_sim = build_nlp_sim(df)
    knn_sim = build_knn_sim(df)
    hyb_sim = hybrid_sim(nlp_sim, knn_sim)
    print("      NLP, KNN, Hybrid matrices ready.")

    # 3. Demo recommendations
    QUERIES = ["1984", "Dune", "Atomic Habits"]

    demo_recommendations(df, nlp_sim, "NLP Mode (TF-IDF Cosine)", QUERIES)
    demo_recommendations(df, knn_sim, "KNN Mode (Content Features)", QUERIES)
    demo_recommendations(df, hyb_sim, "HYBRID Mode (NLP + KNN)", QUERIES)

    # 4. Evaluate all three modes
    print("\n\n" + "="*55)
    print("  MODEL EVALUATION")
    print("="*55)

    nlp_metrics = evaluate(df, nlp_sim)
    knn_metrics = evaluate(df, knn_sim)
    hyb_metrics = evaluate(df, hyb_sim)

    print_metrics("NLP Mode",    nlp_metrics)
    print_metrics("KNN Mode",    knn_metrics)
    print_metrics("HYBRID Mode", hyb_metrics)

    # 5. Filter demo
    print("\n" + "="*55)
    print("  FILTER DEMO — Genre: Science Fiction, min rating 4.0")
    print("="*55)
    idx = df[df["title"] == "Dune"].index[0]
    recs = recommend(idx, hyb_sim, df,
                     filter_genre="Science Fiction", min_rating=4.0)
    if recs.empty:
        print("  No results with these filters.")
    else:
        for i, (_, row) in enumerate(recs.iterrows(), 1):
            print(f"  {i}. {row['title']} | {row['author']} "
                  f"| ★ {row['rating']:.1f}")

    print("\n[DONE] Evaluation complete.\n")
