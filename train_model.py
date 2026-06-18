

import os
import re
import string
import sys

import joblib
import nltk
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

# ── NLTK stopwords ───────────────────────────────────────────────────
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

STOP_WORDS = frozenset(stopwords.words("english"))

# ── Preprocessing ────────────────────────────────────────────────────
def preprocess(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(tokens)


# ── Training data ─────────────────────────────────────────────────────
# Extended balanced corpus: positive, negative, neutral
CORPUS = [
    # Positive
    ("This movie was absolutely fantastic, I loved every moment of it!", "positive"),
    ("Outstanding performance by the entire cast, a true masterpiece.", "positive"),
    ("I thoroughly enjoyed this film. The plot was engaging and the acting superb.", "positive"),
    ("A wonderful experience from start to finish. Highly recommended!", "positive"),
    ("Brilliant storytelling with breathtaking visuals. One of the best films of the year.", "positive"),
    ("The product exceeded all my expectations. Works perfectly and looks great.", "positive"),
    ("Exceptional quality and fast shipping. I'm very pleased with this purchase.", "positive"),
    ("Amazing customer service and a great product. Will definitely buy again.", "positive"),
    ("The food was delicious and the service was top-notch. Excellent restaurant!", "positive"),
    ("Very happy with the results. This solution worked exactly as described.", "positive"),
    ("Loved it! Best purchase I've made this year.", "positive"),
    ("Incredible value for money. Quality far exceeds the price point.", "positive"),
    ("Absolutely delightful. Made me smile from start to finish.", "positive"),
    ("The best I've ever tried. Will recommend to all my friends.", "positive"),
    ("Superb craftsmanship and attention to detail. Truly impressive work.", "positive"),
    ("Great experience overall. Everything went smoothly and efficiently.", "positive"),
    ("Five stars! Couldn't be happier with this product.", "positive"),
    ("Exceeded expectations in every way. Highly impressed!", "positive"),
    ("Beautiful design, works flawlessly, and arrived ahead of schedule.", "positive"),
    ("What a treat! This completely changed my mind about the brand.", "positive"),
    # Negative
    ("Terrible movie, I wasted two hours of my life watching this garbage.", "negative"),
    ("The worst film I've seen in years. Awful acting and a nonsensical plot.", "negative"),
    ("Extremely disappointed. The product broke after just one week of use.", "negative"),
    ("Horrible customer service and the item never arrived. Complete scam!", "negative"),
    ("I hated every minute of this. The storyline made no sense whatsoever.", "negative"),
    ("Very poor quality. The material is cheap and it fell apart immediately.", "negative"),
    ("Dreadful experience. I will never shop here again.", "negative"),
    ("The food was cold, tasteless, and overpriced. A total disaster.", "negative"),
    ("Do not waste your money on this. It's a complete rip-off.", "negative"),
    ("Awful. Just awful. Nothing worked as advertised.", "negative"),
    ("Regret buying this. Stopped working after two days.", "negative"),
    ("Disgusting quality and zero support from the company.", "negative"),
    ("Misleading description and terrible build quality.", "negative"),
    ("Shocking customer care. Took 3 weeks to get a response.", "negative"),
    ("Completely useless product. Returned immediately.", "negative"),
    ("One of the worst decisions I've made. Total waste of money.", "negative"),
    ("Absolutely dreadful. The experience ruined my evening.", "negative"),
    ("Faulty out of the box. Customer service refused to help.", "negative"),
    ("Nothing positive to say. Avoid at all costs.", "negative"),
    ("Broken, cheap, and poorly designed. Very unhappy.", "negative"),
    # Neutral
    ("The movie was okay, nothing special but not terrible either.", "neutral"),
    ("It's an average product. Does what it says but nothing more.", "neutral"),
    ("The film had some good moments and some not so good ones.", "neutral"),
    ("Fairly standard experience. Met basic expectations.", "neutral"),
    ("Not bad, not great. Just somewhere in the middle.", "neutral"),
    ("The product functions as described. No complaints but no praise.", "neutral"),
    ("It's alright. I've seen better and I've seen worse.", "neutral"),
    ("The service was adequate. Nothing remarkable either way.", "neutral"),
    ("A mediocre experience overall. Some things worked, some didn't.", "neutral"),
    ("Does the job but lacks any distinguishing features.", "neutral"),
    ("Reasonable quality for the price. Nothing to write home about.", "neutral"),
    ("Average performance. Neither impressed nor disappointed.", "neutral"),
    ("It's fine for occasional use. Not suitable for heavy-duty tasks.", "neutral"),
    ("Passable experience. Would consider alternatives next time.", "neutral"),
    ("Meets the bare minimum requirements. Could be improved.", "neutral"),
    ("OK product. Delivery was on time. No issues to report.", "neutral"),
    ("Acceptable. Did what was required but left me unmoved.", "neutral"),
    ("Standard quality, standard price. Nothing special.", "neutral"),
    ("Works as expected. No issues but also no excitement.", "neutral"),
    ("Decent enough. Probably buy again if nothing better appears.", "neutral"),
]

texts = [preprocess(t) for t, _ in CORPUS]
labels = [label for _, label in CORPUS]


def main() -> None:
    os.makedirs("models", exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Build sklearn Pipeline: TF-IDF → Logistic Regression
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=5000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=2000,
                    random_state=42,
                    class_weight="balanced",
                    solver="saga",   # saga handles multiclass natively; no SciPy L-BFGS-B warnings
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    # --- Evaluation ---
    y_pred = pipeline.predict(X_test)
    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["negative", "neutral", "positive"]))

    # --- Save artifacts ---

    vectorizer = pipeline.named_steps["tfidf"]
    model = pipeline.named_steps["clf"]

    joblib.dump(vectorizer, "models/tfidf_vectorizer.joblib", compress=3)
    joblib.dump(model, "models/sentiment_model.joblib", compress=3)

    print("\n✅  Saved:")
    print("    models/tfidf_vectorizer.joblib")
    print("    models/sentiment_model.joblib")

    # Quick smoke-test
    test_cases = [
        ("Absolutely amazing product! Loved it.", "positive"),
        ("Terrible, broken, waste of money.", "negative"),
        ("It was okay, nothing special.", "neutral"),
    ]
    print("\n=== Smoke Test ===")
    for text, expected in test_cases:
        cleaned = preprocess(text)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0].max()
        status = "✅" if pred == expected else "❌"
        print(f"  {status}  '{text[:50]}...'  →  {pred} ({proba:.2%})  [expected: {expected}]")


if __name__ == "__main__":
    main()
