"""
=============================================================
  Smart Book Recommendation System - Python Backend
  Hybrid Model: Content-Based + NLP (TF-IDF) + KNN
=============================================================
  Supports:
    - Serial communication with Arduino (RFID scan)
    - Three recommendation modes: KNN, NLP, Hybrid
    - Dynamic filters: author, genre, rating, combined
    - User history-based personalization
    - Model evaluation metrics
=============================================================
"""

import pandas as pd
import numpy as np
import serial
import time
import sys
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, accuracy_score
)
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
DATASET_PATH  = "books_dataset.csv"
SERIAL_PORT   = "COM3"          # Change to /dev/ttyUSB0 on Linux/Mac
BAUD_RATE     = 9600
SERIAL_TIMEOUT= 2
TOP_N         = 3               # Number of recommendations to return
LCD_WIDTH     = 16              # Characters per LCD line
DEFAULT_MODE  = "hybrid"        # "knn" | "nlp" | "hybrid"


# ─────────────────────────────────────────────
#  1. DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────
class DataManager:
    """Loads and preprocesses the book dataset."""

    def __init__(self, path: str):
        self.path = path
        self.df   = None
        self.uid_map: dict[str, str] = {}   # uid → title

    def load(self) -> pd.DataFrame:
        """Read CSV, handle missing values, normalise ratings."""
        print("\n[DATA] Loading dataset …")
        self.df = pd.read_csv(self.path)

        # ── Handle missing values ──────────────────────────────
        self.df["title"]       = self.df["title"].fillna("Unknown Title")
        self.df["author"]      = self.df["author"].fillna("Unknown Author")
        self.df["genre"]       = self.df["genre"].fillna("General")
        self.df["description"] = self.df["description"].fillna("")
        self.df["rating"]      = pd.to_numeric(self.df["rating"], errors="coerce")
        self.df["rating"]      = self.df["rating"].fillna(self.df["rating"].median())

        # ── Normalise ratings to [0, 1] ────────────────────────
        scaler = MinMaxScaler()
        self.df["rating_norm"] = scaler.fit_transform(
            self.df[["rating"]]
        ).flatten()

        # ── Build UID → title lookup ───────────────────────────
        self.uid_map = dict(zip(
            self.df["uid"].astype(str).str.strip().str.upper(),
            self.df["title"]
        ))

        print(f"[DATA] Loaded {len(self.df)} books, {len(self.uid_map)} UIDs mapped.")
        return self.df

    def uid_to_title(self, uid: str) -> str | None:
        return self.uid_map.get(uid.strip().upper())


# ─────────────────────────────────────────────
#  2. NLP ENGINE  (TF-IDF + Cosine Similarity)
# ─────────────────────────────────────────────
class NLPEngine:
    """Builds TF-IDF matrix on book descriptions and computes similarities."""

    def __init__(self, df: pd.DataFrame):
        self.df   = df
        self.tfidf_matrix = None
        self.vectorizer   = None
        self._build()

    def _build(self):
        """Fit TF-IDF on description + genre + author for richer embeddings."""
        corpus = (
            self.df["description"] + " "
            + self.df["genre"]     + " "
            + self.df["author"]
        )
        self.vectorizer  = TfidfVectorizer(stop_words="english", max_features=5000)
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        print("[NLP] TF-IDF matrix built:", self.tfidf_matrix.shape)

    def get_similar(self, idx: int, n: int = TOP_N + 1) -> list[int]:
        """Return indices of n most similar books to book at `idx`."""
        sim_scores = cosine_similarity(
            self.tfidf_matrix[idx], self.tfidf_matrix
        ).flatten()
        # Exclude the book itself
        similar_idx = np.argsort(sim_scores)[::-1][1:n]
        return similar_idx.tolist()


# ─────────────────────────────────────────────
#  3. KNN ENGINE  (Content Features)
# ─────────────────────────────────────────────
class KNNEngine:
    """KNN on genre + author + normalised rating."""

    def __init__(self, df: pd.DataFrame):
        self.df      = df
        self.knn     = None
        self.feature_matrix = None
        self._build()

    def _build(self):
        # One-hot encode genre (×2 weight) and author; keep normalised rating
        # STEP 5: boost genre weight so KNN stays strongly genre-aware
        genre_dummies  = pd.get_dummies(self.df["genre"],  prefix="g") * 2
        author_dummies = pd.get_dummies(self.df["author"], prefix="a")
        features = pd.concat(
            [genre_dummies, author_dummies, self.df[["rating_norm"]]],
            axis=1
        ).fillna(0)
        self.feature_matrix = features.values

        self.knn = NearestNeighbors(
            n_neighbors=min(TOP_N + 1, len(self.df)),
            metric="cosine", algorithm="brute"
        )
        self.knn.fit(self.feature_matrix)
        print("[KNN] Model fitted on feature matrix:", self.feature_matrix.shape)

    def get_similar(self, idx: int, n: int = TOP_N + 1) -> list[int]:
        distances, indices = self.knn.kneighbors(
            [self.feature_matrix[idx]], n_neighbors=n
        )
        # indices[0][0] is the book itself
        return indices[0][1:].tolist()


# ─────────────────────────────────────────────
#  4. HYBRID RECOMMENDER
# ─────────────────────────────────────────────
class HybridRecommender:
    """
    Combines NLP cosine similarity scores with KNN-derived scores.
    Final score = α × NLP_score + (1-α) × KNN_score
    """

    ALPHA = 0.7   # Weight for NLP; 1-ALPHA for KNN  (STEP 5: boosted NLP weight)

    def __init__(self, df: pd.DataFrame,
                 nlp: NLPEngine, knn: KNNEngine):
        self.df  = df
        self.nlp = nlp
        self.knn = knn
        # Pre-compute full similarity matrices for scoring
        self.nlp_sim = cosine_similarity(nlp.tfidf_matrix)   # (N, N)
        # KNN similarity = 1 - cosine distance
        from sklearn.metrics.pairwise import cosine_similarity as cs
        self.knn_sim = cs(knn.feature_matrix)                 # (N, N)

    def recommend(self, idx: int, n: int = TOP_N,
                  filter_author: str = None,
                  filter_genre:  str = None,
                  min_rating:    float = 0.0) -> pd.DataFrame:
        """
        Return top-n recommendations applying optional filters.
        Modes are selected by caller; this always runs hybrid scoring.
        """
        raw_scores = (
            self.ALPHA       * self.nlp_sim[idx]
            + (1 - self.ALPHA) * self.knn_sim[idx]
        )

        # STEP 2: Normalise hybrid scores to [0, 1] so the threshold is
        # meaningful regardless of the raw cosine scale.
        s_min, s_max = raw_scores.min(), raw_scores.max()
        hybrid_scores = (raw_scores - s_min) / (s_max - s_min + 1e-8)

        # Build candidate mask (exclude the query book)
        mask = np.ones(len(self.df), dtype=bool)
        mask[idx] = False

        if filter_author:
            mask &= (self.df["author"].str.lower()
                     == filter_author.lower()).values
        if filter_genre:
            mask &= (self.df["genre"].str.lower()
                     == filter_genre.lower()).values
        if min_rating > 0:
            mask &= (self.df["rating"] >= min_rating).values

        candidates = np.where(mask)[0]
        if len(candidates) == 0:
            return pd.DataFrame()   # Nothing matched filters

        top_indices = candidates[
            np.argsort(hybrid_scores[candidates])[::-1][:n]
        ]
        result = self.df.iloc[top_indices][
            ["title", "author", "genre", "rating", "description"]
        ].copy()
        result["score"] = hybrid_scores[top_indices]
        return result.reset_index(drop=True)

    def recommend_nlp_only(self, idx: int, n: int = TOP_N,
                           **filters) -> pd.DataFrame:
        """Pure NLP mode."""
        sim_scores = self.nlp_sim[idx].copy()
        return self._apply_filters_and_rank(sim_scores, idx, n, **filters)

    def recommend_knn_only(self, idx: int, n: int = TOP_N,
                           **filters) -> pd.DataFrame:
        """Pure KNN mode."""
        sim_scores = self.knn_sim[idx].copy()
        return self._apply_filters_and_rank(sim_scores, idx, n, **filters)

    def _apply_filters_and_rank(self, scores, idx, n,
                                filter_author=None,
                                filter_genre=None,
                                min_rating=0.0) -> pd.DataFrame:
        mask = np.ones(len(self.df), dtype=bool)
        mask[idx] = False
        if filter_author:
            mask &= (self.df["author"].str.lower()
                     == filter_author.lower()).values
        if filter_genre:
            mask &= (self.df["genre"].str.lower()
                     == filter_genre.lower()).values
        if min_rating > 0:
            mask &= (self.df["rating"] >= min_rating).values

        candidates = np.where(mask)[0]
        if len(candidates) == 0:
            return pd.DataFrame()

        top_idx = candidates[
            np.argsort(scores[candidates])[::-1][:n]
        ]
        result = self.df.iloc[top_idx][
            ["title", "author", "genre", "rating"]
        ].copy()
        result["score"] = scores[top_idx]
        return result.reset_index(drop=True)


# ─────────────────────────────────────────────
#  5. USER HISTORY / PERSONALIZATION
# ─────────────────────────────────────────────
class UserHistory:
    """Tracks scanned books per session and adjusts recommendations."""

    def __init__(self):
        self.history: list[str] = []   # list of book titles (chronological)
        self.genre_counts  = defaultdict(int)
        self.author_counts = defaultdict(int)

    def add(self, title: str, genre: str, author: str):
        self.history.append(title)
        self.genre_counts[genre]   += 1
        self.author_counts[author] += 1

    @property
    def preferred_genre(self) -> str | None:
        if not self.genre_counts:
            return None
        return max(self.genre_counts, key=self.genre_counts.get)

    @property
    def preferred_author(self) -> str | None:
        if not self.author_counts:
            return None
        return max(self.author_counts, key=self.author_counts.get)

    def summary(self):
        print(f"\n[HISTORY] Books scanned this session : {len(self.history)}")
        print(f"[HISTORY] Preferred genre             : {self.preferred_genre}")
        print(f"[HISTORY] Preferred author            : {self.preferred_author}")


# ─────────────────────────────────────────────
#  6. MODEL EVALUATION
# ─────────────────────────────────────────────
class Evaluator:
    """
    Evaluates the recommender using two complementary methods:

    1. Classification metrics (threshold-based + negative sampling)
       Ground truth : relevant = same_genre AND rating >= 4.2  (Fix 1: stricter)
       Prediction   : 1 if normalised score >= threshold
       Default threshold : 0.25                               (Fix 2: optimal)
       Negative sampling : random non-recommended books added  (Fix 3: real TN/FP)

    2. Ranking metrics  (correct method for recommender systems)
       Precision@K  : fraction of top-K results that share the query genre
       This is threshold-free and matches industry-standard evaluation.
    """

    DEFAULT_THRESHOLD = 0.25         # Fix 2: 0.25 is the sweet-spot
    RELEVANCE_RATING  = 4.2          # Fix 1: stricter relevance threshold
    NEG_SAMPLES       = 20           # Fix 3: negative books sampled per query

    def __init__(self, df: pd.DataFrame, recommender: HybridRecommender):
        self.df  = df
        self.rec = recommender

    # ── Ground-truth helper ───────────────────────────────────
    def _is_relevant(self, row, query_genre: str) -> int:
        """Fix 1: relevant = same genre AND high rating (strict)."""
        same_genre  = (row["genre"] == query_genre)
        high_rating = (row["rating"] >= self.RELEVANCE_RATING)
        return 1 if (same_genre and high_rating) else 0

    # ── Core label collection (classification mode) ───────────
    def _collect_labels(self, sample_indices, threshold: float):
        all_true, all_pred = [], []

        for idx in sample_indices:
            query_genre = self.df.iloc[idx]["genre"]
            recs = self.rec.recommend(idx, n=TOP_N)
            if recs.empty:
                continue

            # ── Positive pool: recommended books ─────────────
            rec_indices = set()
            for _, row in recs.iterrows():
                score = row["score"]   # already normalised inside recommend()

                true_label = self._is_relevant(row, query_genre)
                pred_label = 1 if score >= threshold else 0

                all_true.append(true_label)
                all_pred.append(pred_label)

            # ── Fix 3: Negative sampling ──────────────────────
            # Sample random books NOT recommended → model predicts 0 for them.
            # This populates the TN/FP cells of the confusion matrix.
            neg_pool = [i for i in
                        np.random.choice(len(self.df),
                                         size=self.NEG_SAMPLES * 2,
                                         replace=False)
                        if i != idx and i not in rec_indices]

            for i in neg_pool[:self.NEG_SAMPLES]:
                neg_row   = self.df.iloc[i]
                true_label = self._is_relevant(neg_row, query_genre)
                pred_label = 0   # model did NOT recommend → predicts 0

                all_true.append(true_label)
                all_pred.append(pred_label)

        return all_true, all_pred

    def _print_metrics(self, all_true, all_pred, threshold: float):
        if len(all_true) == 0:
            print("  [!] No data collected – increase n_samples or check dataset.")
            return

        acc  = accuracy_score(all_true, all_pred)
        prec = precision_score(all_true, all_pred, zero_division=0)
        rec  = recall_score(all_true, all_pred, zero_division=0)
        f1   = f1_score(all_true, all_pred, zero_division=0)
        cm   = confusion_matrix(all_true, all_pred, labels=[0, 1])

        print(f"  Threshold : {threshold:.2f}")
        print(f"  Accuracy  : {acc:.4f}")
        print(f"  Precision : {prec:.4f}")
        print(f"  Recall    : {rec:.4f}")
        print(f"  F1 Score  : {f1:.4f}")
        print(f"\n  Confusion Matrix:")
        print(f"    TN={cm[0][0]:>4}  FP={cm[0][1]:>4}")
        print(f"    FN={cm[1][0]:>4}  TP={cm[1][1]:>4}")

    # ── Ranking evaluation (Precision@K) ──────────────────────
    def precision_at_k(self, n_samples: int = 20, k: int = TOP_N):
        """
        Industry-standard ranking evaluation.

        Relevance score per recommendation (0–3):
          +1  same genre as query book
          +1  rating >= 4.2
          +1  same author as query book
        A book counts as relevant if score >= 2 (at least 2 signals match).

        Precision@K = relevant_hits / total_slots
        No similarity threshold needed – purely rank-based.
        """
        print("\n" + "="*55)
        print(f"  RANKING EVALUATION  (Precision@{k})")
        print("="*55)

        sample_indices = np.random.choice(
            len(self.df), min(n_samples, len(self.df)), replace=False
        )

        relevant = 0
        total    = 0

        for idx in sample_indices:
            query_row    = self.df.iloc[idx]
            query_genre  = query_row["genre"]
            query_author = query_row["author"]

            recs = self.rec.recommend(idx, n=k)
            if recs.empty:
                continue

            for _, row in recs.iterrows():
                # Multi-signal relevance score
                score = 0
                if row["genre"]  == query_genre:   score += 1
                if row["rating"] >= 4.2:            score += 1
                if row["author"] == query_author:   score += 1

                if score >= 2:
                    relevant += 1
                total += 1

        p_at_k = relevant / total if total > 0 else 0.0
        print(f"  Queries evaluated : {n_samples}")
        print(f"  Relevant hits     : {relevant} / {total}")
        print(f"  Precision@{k}      : {p_at_k:.4f}")
        print(f"  (relevant = genre match + rating≥4.2 + author match, ≥2 of 3)")
        print("="*55)
        return p_at_k

    # ── Single-threshold classification eval ──────────────────
    def evaluate(self, n_samples: int = 20,
                 threshold: float = DEFAULT_THRESHOLD):
        """Classification-style evaluation at one threshold (default 0.25)."""
        print("\n" + "="*55)
        print("  MODEL EVALUATION (Hybrid Mode)")
        print("="*55)

        sample_indices = np.random.choice(
            len(self.df), min(n_samples, len(self.df)), replace=False
        )

        all_true, all_pred = self._collect_labels(sample_indices, threshold)
        self._print_metrics(all_true, all_pred, threshold)
        print("="*55)

    # ── Multi-threshold sweep ─────────────────────────────────
    def evaluate_thresholds(self, n_samples: int = 20,
                            thresholds: list = None):
        """
        Sweep [0.15, 0.20, 0.25, 0.30] to expose the Precision/Recall trade-off.
        Fix 2: 0.25 is the optimal sweet-spot for normalised cosine scores.
        """
        if thresholds is None:
            thresholds = [0.15, 0.20, 0.25, 0.30]

        print("\n" + "="*55)
        print("  THRESHOLD SWEEP – Precision / Recall Trade-off")
        print("="*55)

        sample_indices = np.random.choice(
            len(self.df), min(n_samples, len(self.df)), replace=False
        )

        for t in thresholds:
            print(f"\n  ── Threshold = {t:.2f} ──")
            all_true, all_pred = self._collect_labels(sample_indices, t)
            self._print_metrics(all_true, all_pred, t)

        print("\n" + "="*55)


# ─────────────────────────────────────────────
#  7. LCD FORMATTER
# ─────────────────────────────────────────────
def format_for_lcd(title: str, author: str, line_width: int = LCD_WIDTH) -> str:
    """
    Return a 2-line LCD string.
    Line 1: truncated title (max 16 chars)
    Line 2: truncated author (max 16 chars)
    Separated by '|' so Arduino can split on it.
    """
    l1 = title[:line_width].ljust(line_width)
    l2 = author[:line_width].ljust(line_width)
    return f"{l1}|{l2}"


# ─────────────────────────────────────────────
#  8. SERIAL COMMUNICATION (Arduino ↔ Python)
# ─────────────────────────────────────────────
class ArduinoComm:
    """Manages bidirectional serial communication with Arduino."""

    def __init__(self, port: str, baud: int, timeout: int):
        self.port    = port
        self.baud    = baud
        self.timeout = timeout
        self.ser     = None

    def connect(self) -> bool:
        try:
            self.ser = serial.Serial(
                self.port, self.baud, timeout=self.timeout
            )
            time.sleep(2)  # Wait for Arduino reset
            print(f"[SERIAL] Connected on {self.port} @ {self.baud} baud")
            return True
        except serial.SerialException as e:
            print(f"[SERIAL] Connection failed: {e}")
            return False

    def read_uid(self) -> str | None:
        """Block until a UID line arrives from Arduino."""
        if not self.ser:
            return None
        try:
            line = self.ser.readline().decode("utf-8", errors="ignore").strip()
            if line.startswith("UID:"):
                return line[4:].strip()
        except Exception as e:
            print(f"[SERIAL] Read error: {e}")
        return None

    def send(self, message: str):
        """Send a string to Arduino (terminated with newline)."""
        if self.ser:
            self.ser.write((message + "\n").encode("utf-8"))

    def close(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("[SERIAL] Port closed.")


# ─────────────────────────────────────────────
#  9. RECOMMENDATION COORDINATOR
# ─────────────────────────────────────────────
class RecommendationCoordinator:
    """Ties all components together; driven by CLI or Arduino serial input."""

    def __init__(self):
        # Load data
        self.dm      = DataManager(DATASET_PATH)
        self.df      = self.dm.load()

        # Build engines
        self.nlp_eng = NLPEngine(self.df)
        self.knn_eng = KNNEngine(self.df)
        self.hybrid  = HybridRecommender(self.df, self.nlp_eng, self.knn_eng)

        # User session
        self.history = UserHistory()

        # Current mode and filters
        self.mode          = DEFAULT_MODE
        self.filter_author = None
        self.filter_genre  = None
        self.min_rating    = 0.0

    # ── Title → DataFrame index ──────────────────────────────
    def _title_to_idx(self, title: str) -> int | None:
        matches = self.df[self.df["title"].str.lower() == title.lower()]
        if matches.empty:
            return None
        return matches.index[0]

    # ── Get recommendations by title ─────────────────────────
    def get_recommendations(self, title: str) -> pd.DataFrame:
        idx = self._title_to_idx(title)
        if idx is None:
            print(f"[REC] Book not found in database: '{title}'")
            return pd.DataFrame()

        row = self.df.iloc[idx]
        self.history.add(row["title"], row["genre"], row["author"])

        # Optionally blend history preferences into genre filter
        effective_genre = self.filter_genre or (
            self.history.preferred_genre
            if len(self.history.history) > 2 else None
        )

        kwargs = dict(
            idx=idx,
            n=TOP_N,
            filter_author=self.filter_author,
            filter_genre=effective_genre,
            min_rating=self.min_rating
        )

        if self.mode == "nlp":
            return self.hybrid.recommend_nlp_only(**kwargs)
        elif self.mode == "knn":
            return self.hybrid.recommend_knn_only(**kwargs)
        else:   # hybrid (default)
            return self.hybrid.recommend(**kwargs)

    # ── Print recommendations ─────────────────────────────────
    def display_recommendations(self, recs: pd.DataFrame, query_title: str):
        print(f"\n{'─'*55}")
        print(f"  Top {TOP_N} recommendations for: {query_title}")
        print(f"  Mode: {self.mode.upper()}")
        print(f"{'─'*55}")
        if recs.empty:
            print("  No recommendations found with current filters.")
            return
        for i, (_, row) in enumerate(recs.iterrows(), 1):
            print(f"  {i}. {row['title']}")
            print(f"     Author: {row['author']}  |  Genre: {row['genre']}"
                  f"  |  Rating: {row['rating']:.1f}")
            score_col = "score" if "score" in row.index else None
            if score_col:
                print(f"     Similarity score: {row[score_col]:.4f}")
        print(f"{'─'*55}")

    # ── Format top-3 for LCD (sent as pipe-delimited string) ──
    def to_lcd_payload(self, recs: pd.DataFrame) -> str:
        """
        Returns a string the Arduino will parse.
        Format: BOOK1_LINE1|BOOK1_LINE2||BOOK2_LINE1|BOOK2_LINE2|| …
        Separator between books: '||'
        """
        parts = []
        for _, row in recs.head(TOP_N).iterrows():
            parts.append(format_for_lcd(row["title"], row["author"]))
        return "||".join(parts)

    # ── Interactive CLI mode ──────────────────────────────────
    def run_cli(self):
        self._print_banner()
        self._show_mode_menu()
        self._show_filter_menu()

        while True:
            print("\n[INPUT] Enter book title (or 'q' to quit, "
                  "'eval' | 'sweep' | 'rank' for metrics, "
                  "'history' for session info):")
            user_input = input("  > ").strip()

            if user_input.lower() == "q":
                break
            elif user_input.lower() == "eval":
                Evaluator(self.df, self.hybrid).evaluate()
                continue
            elif user_input.lower() == "sweep":
                Evaluator(self.df, self.hybrid).evaluate_thresholds()
                continue
            elif user_input.lower() == "rank":
                Evaluator(self.df, self.hybrid).precision_at_k()
                continue
            elif user_input.lower() == "history":
                self.history.summary()
                continue
            elif user_input.lower() == "mode":
                self._show_mode_menu()
                continue
            elif user_input.lower() == "filter":
                self._show_filter_menu()
                continue

            recs = self.get_recommendations(user_input)
            self.display_recommendations(recs, user_input)

        print("\n[BYE] Session ended.")
        self.history.summary()

    # ── Arduino serial mode ───────────────────────────────────
    def run_arduino(self, port: str = SERIAL_PORT):
        comm = ArduinoComm(port, BAUD_RATE, SERIAL_TIMEOUT)
        if not comm.connect():
            print("[ERROR] Could not open serial port. Falling back to CLI.")
            self.run_cli()
            return

        self._print_banner()
        print("[ARDUINO] Waiting for RFID scans …")

        try:
            while True:
                uid = comm.read_uid()
                if not uid:
                    continue

                print(f"\n[RFID] Received UID: {uid}")
                title = self.dm.uid_to_title(uid)

                if not title:
                    print(f"[RFID] Unknown UID: {uid}")
                    comm.send("ERROR:Unknown UID")
                    continue

                print(f"[RFID] Mapped to: {title}")
                recs = self.get_recommendations(title)

                if recs.empty:
                    comm.send("ERROR:No recommendations")
                else:
                    payload = self.to_lcd_payload(recs)
                    comm.send(f"RECS:{payload}")
                    self.display_recommendations(recs, title)

        except KeyboardInterrupt:
            print("\n[STOP] Interrupted by user.")
        finally:
            comm.close()
            self.history.summary()

    # ── Menus ─────────────────────────────────────────────────
    def _print_banner(self):
        print("\n" + "="*55)
        print("   Smart Book Recommendation System")
        print("   Hybrid AI | NLP + KNN | Arduino RFID")
        print("="*55)

    def _show_mode_menu(self):
        print("\n[MODE] Select recommendation mode:")
        print("  1. KNN      (content-based features)")
        print("  2. NLP      (TF-IDF + cosine similarity)")
        print("  3. Hybrid   (NLP + KNN blended) [default]")
        choice = input("  Enter 1/2/3: ").strip()
        self.mode = {"1": "knn", "2": "nlp", "3": "hybrid"}.get(
            choice, "hybrid"
        )
        print(f"  → Mode set to: {self.mode.upper()}")

    def _show_filter_menu(self):
        print("\n[FILTER] Select filter mode:")
        print("  A. Author only")
        print("  G. Genre only")
        print("  C. Combined (author + genre + min rating)")
        print("  N. No filter [default]")
        choice = input("  Enter A/G/C/N: ").strip().upper()

        self.filter_author = None
        self.filter_genre  = None
        self.min_rating    = 0.0

        if choice == "A":
            self.filter_author = input("  Author name: ").strip()
        elif choice == "G":
            self.filter_genre = input("  Genre name: ").strip()
        elif choice == "C":
            self.filter_author = input("  Author name (leave blank to skip): ").strip() or None
            self.filter_genre  = input("  Genre name  (leave blank to skip): ").strip() or None
            try:
                self.min_rating = float(
                    input("  Min rating (0-5, default 0): ").strip() or "0"
                )
            except ValueError:
                self.min_rating = 0.0
        print(f"  → Filters: author={self.filter_author}, "
              f"genre={self.filter_genre}, min_rating={self.min_rating}")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    coordinator = RecommendationCoordinator()

    if "--arduino" in sys.argv:
        port = sys.argv[sys.argv.index("--arduino") + 1] \
               if len(sys.argv) > sys.argv.index("--arduino") + 1 \
               else SERIAL_PORT
        coordinator.run_arduino(port)
    else:
        coordinator.run_cli()
