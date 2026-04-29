import numpy as np
from sklearn.neighbors import NearestNeighbors
import serial
import time

# 🔌 CHANGE PORT IF NEEDED
PORT = "COM4"

# 📚 DATASET
BOOKS = [
   ("Dune",0,3,412,9.2,0),
("Foundation",0,3,244,9.0,0),
("Neuromancer",0,4,271,8.5,0),
("The Martian",0,2,369,8.7,0),
("Enders Game",0,2,352,8.8,0),
("Snow Crash",0,3,440,8.6,0),
("Hyperion",0,4,482,9.1,0),
("Brave New World",0,2,311,8.9,0),
("Fahrenheit 451",0,2,194,8.7,0),
("The Time Machine",0,1,118,8.5,0),

("Python Crash Course",1,2,350,8.5,1),
("Clean Code",1,3,431,8.7,1),
("The Pragmatic Programmer",1,3,352,8.8,1),
("Deep Learning",1,5,775,9.1,1),
("Artificial Intelligence",1,4,500,9.0,1),
("Data Science from Scratch",1,3,406,8.3,1),
("Introduction to Algorithms",1,5,1312,9.3,1),
("Hands-On ML",1,4,720,9.0,1),
("Fluent Python",1,4,792,9.2,1),
("Code Complete",1,4,960,9.1,1),

("The Hobbit",2,2,310,9.1,0),
("Harry Potter 1",2,1,309,9.0,0),
("Harry Potter 2",2,1,341,8.9,0),
("Harry Potter 3",2,2,435,9.2,0),
("LOTR Fellowship",2,4,423,9.5,0),
("LOTR Two Towers",2,4,352,9.4,0),
("LOTR Return",2,4,416,9.6,0),
("The Name of the Wind",2,3,662,9.2,0),
("Mistborn",2,3,541,9.1,0),
("Wheel of Time",2,5,800,9.0,0),

("Atomic Habits",3,2,320,8.9,2),
("The Power of Habit",3,2,375,8.8,2),
("Think and Grow Rich",3,2,238,8.7,2),
("Deep Work",3,3,304,8.9,2),
("The 7 Habits",3,3,381,9.0,2),
("Mindset",3,2,276,8.8,2),
("Grit",3,2,333,8.7,2),
("Start with Why",3,2,256,8.6,2),
("Make Your Bed",3,1,130,8.5,2),
("Ikigai",3,1,208,8.6,2),

("Sapiens",4,3,443,9.0,3),
("Homo Deus",4,3,450,8.9,3),
("Guns Germs Steel",4,4,480,9.1,3),
("The Silk Roads",4,3,636,8.8,3),
("History of Time",4,3,212,9.0,3),
("Meditations",4,2,254,9.2,3),
("Republic",4,4,416,9.1,3),
("Beyond Good Evil",4,3,240,8.7,3),
("Thus Spoke Zarathustra",4,4,327,8.8,3),
("The Prince",4,2,140,8.6,3),

("Gone Girl",5,3,422,8.7,0),
("Girl with Dragon Tattoo",5,4,465,8.9,0),
("Da Vinci Code",5,2,454,8.6,0),
("Sherlock Holmes",5,2,307,9.1,0),
("Big Sleep",5,3,231,8.5,0),
("The Silent Patient",5,2,336,8.8,0),
("Sharp Objects",5,3,254,8.6,0),
("Dark Places",5,3,349,8.5,0),
("In the Woods",5,3,429,8.7,0),
("Reversal",5,2,388,8.4,0),

("Steve Jobs",6,3,656,9.2,3),
("Elon Musk",6,3,384,8.8,3),
("Becoming",6,2,426,9.0,3),
("Wings of Fire",6,2,180,9.3,3),
("Einstein Life",6,3,675,9.1,3),
("Long Walk Freedom",6,4,656,9.2,3),
("Shoe Dog",6,2,400,8.9,3),
("Total Recall",6,2,624,8.7,3),
("Educated",6,2,334,9.0,3),
("When Breath Becomes Air",6,1,228,9.1,3),

("Thinking Fast and Slow",7,4,499,8.8,3),
("Godel Escher Bach",7,5,777,9.3,3),
("Predictably Irrational",7,3,308,8.7,3),
("Blink",7,2,296,8.6,3),
("Outliers",7,2,309,8.7,3),
("The Tipping Point",7,2,301,8.6,3),
("Flow",7,3,303,9.0,3),
("Emotional Intelligence",7,2,352,8.8,3),
("The Brain",7,3,336,8.7,3),
("Incognito",7,3,304,8.6,3),

("Pride and Prejudice",8,2,279,9.2,0),
("Me Before You",8,1,369,8.8,0),
("Notebook",8,1,214,8.7,0),
("Outlander",8,3,627,8.9,0),
("It Ends With Us",8,1,376,8.6,0),
("Love Hypothesis",8,1,383,8.5,0),
("Ugly Love",8,1,336,8.4,0),
("Twilight",8,1,498,8.3,0),
("After You",8,1,352,8.2,0),
("Reminders Him",8,1,335,8.6,0),

("Rich Dad Poor Dad",9,1,207,8.8,2),
("The Lean Startup",9,2,336,8.7,2),
("Zero to One",9,2,224,8.9,2),
("Thinking Big",9,1,320,8.6,2),
("Good to Great",9,3,300,8.8,2),
("Blue Ocean Strategy",9,3,287,8.7,2),
("Startups Guide",9,2,250,8.5,2),
("Rework",9,1,288,8.6,2),
("Hard Things",9,3,304,8.9,2),
("4 Hour Workweek",9,2,308,8.7,2),


("AI Revolution",1,3,410,8.9,1),
("Neural Networks",1,4,520,9.0,1),
("Quantum Future",0,4,390,8.7,0),
("Mars Colony",0,3,360,8.6,0),
("Dragon Reborn",2,4,720,9.1,0),
("Magic Kingdom",2,2,410,8.8,0),
("Self Discipline",3,1,210,8.5,2),
("Focus Mastery",3,2,280,8.6,2),
("Ancient Civilizations",4,3,480,8.9,3),
("World Wars",4,4,550,9.0,3),
("Hidden Truth",5,3,370,8.6,0),
("Final Clue",5,2,310,8.5,0),
("Inventors Mind",6,3,420,8.9,3),
("Leaders Journey",6,2,390,8.8,3),
("Human Behavior",7,3,330,8.7,3),
("Cognitive Bias",7,2,300,8.6,3),
("Forever Love",8,1,320,8.4,0),
("Second Chances",8,1,340,8.5,0),
("Startup Mindset",9,2,260,8.6,2),
("Millionaire Habits",9,1,240,8.7,2)
]

BOOK_NAMES = [b[0] for b in BOOKS]

N_GENRES = 10  # genres 0-9

# 🔥 FEATURE ENGINEERING — one-hot genre so KNN never mixes genres
def make_features(b):
    # One-hot encode genre (10 binary columns) — dominant signal
    genre_vec = [0] * N_GENRES
    genre_vec[b[1]] = 1

    # Fix 1: stronger rating scale — squash to [0,1] then amplify
    # ratings range ~8.0–9.6, so (r-8.0)/1.6 gives [0,1]
    # multiply by 2.0 to give rating 2× the weight of other numerics
    rating_norm = ((b[4] - 8.0) / 1.6) * 2.0

    numeric = [
        b[2] / 5.0,      # difficulty  (0–1)
        b[3] / 1312.0,   # pages       (0–1)
        rating_norm,     # rating      (0–2)  ← Fix 1: stronger weight
    ]
    return genre_vec + numeric

X = np.array([make_features(b) for b in BOOKS])

# 🤖 MODEL  (no StandardScaler needed — features already on [0,1])
model = NearestNeighbors(n_neighbors=6, metric="cosine")
model.fit(X)

# 🔑 UID MAP (MUST MATCH YOUR CARDS)
UID_MAP = {
    "B22FFD03": "The Hobbit",
    "4BC5FB03": "Python Crash Course",
    "839C4102": "Artificial Intelligence",
    "A1B2C3D4": "Foundation",
    "11223344": "Atomic Habits",
    "DEADBEEF": "Sapiens",
}

# 🔌 SERIAL
ser = serial.Serial(PORT, 9600, timeout=1)
time.sleep(2)

print("✅ System Ready. Waiting for RFID scans...")

# 🔁 LOOP
while True:
    if ser.in_waiting > 0:
        line = ser.readline().decode().strip()

        if line.startswith("UID:"):
            uid = line[4:]

            print(f"\n📡 UID Detected: {uid}")

            # ❌ UNKNOWN CARD
            if uid not in UID_MAP:
                print("❌ Unknown UID")
                ser.write(b"BUZZ:ERR\n")
                continue

            # ✅ GET BOOK — Fix 4: validate name exists in dataset
            book = UID_MAP[uid]
            print(f"📖 Book: {book}")

            if book not in BOOK_NAMES:
                print(f"⚠️  '{book}' not in BOOKS list — check UID_MAP spelling")
                ser.write(b"BUZZ:ERR\n")
                continue

            idx = BOOK_NAMES.index(book)

            # 🔍 FIND SIMILAR
            distances, indices = model.kneighbors([X[idx]])

            # Fix 2: rating already baked into KNN features (higher-rated
            # books are geometrically closer). Sort remaining by rating.
            candidates = []
            for i in indices[0]:
                if BOOK_NAMES[i] != book:
                    candidates.append((BOOK_NAMES[i], BOOKS[i][4]))

            candidates = sorted(candidates, key=lambda x: -x[1])

            # Fix 3: safety check — pad with fallback if < 3 found
            while len(candidates) < 3:
                candidates.append(("No more recs", 0))

            recs = [c[0] for c in candidates[:3]]

            # 📺 FORMAT FOR ARDUINO
            msg = f"{book}|{recs[0]}|{recs[1]}|{recs[2]}"
            print(f"🎯 Sending → {msg}")

            # 🔥 SEND
            ser.write(f"LCD:{msg}\n".encode())

    time.sleep(0.05)