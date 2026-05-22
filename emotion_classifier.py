"""
Unstress.ai Emotion-Aware Coping Recommender
---------------------------------------------
Classifies a journal entry into one of 5 emotions (anxiety, sadness, anger,
joy, neutral) and returns a curated coping strategy. Designed as a cheap,
deterministic pre-filter that runs before any LLM call.

Why this matters in production:
- Pre-filtering before LLM saves API cost (~70% of calls are routine)
- Latency drops from ~2s (LLM round-trip) to ~50ms (classifier)
- Coping responses are *curated*, not generated - safer for wellness
  context where LLM hallucinations are unacceptable
- Emits a deterministic emotion label, useful for cohort dashboards

Escalation rule (production): if confidence < 0.45 OR entry contains
safety keywords ("hurt myself", "give up", etc.), route to LLM with full
guardrails. This script handles only the fast path.

Design choices:
- Word + character n-gram TF-IDF (FeatureUnion): char n-grams catch
  morphology like "anxi-" or "worri-" which is huge with small data.
- LogisticRegression with class_weight='balanced': protects against
  majority-class collapse, fast inference, interpretable per-class weights.
- 5-fold stratified CV: with 100 entries a single train/test split is too
  noisy. CV gives a robust performance signal.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, FeatureUnion


COPING_STRATEGIES = {
    'anxiety': (
        "Try a 4-7-8 breathing exercise: inhale for 4, hold for 7, exhale for 8. "
        "Repeat 4 times. It signals your nervous system to slow down."
    ),
    'sadness': (
        "Reach out to one person who feels safe to you, even with a 5-word message. "
        "Connection helps more than solving it alone."
    ),
    'anger': (
        "Try a 10-minute walk or a body scan. Anger usually lifts once the body moves. "
        "Don't make any decisions in the next hour."
    ),
    'joy': (
        "Write down what's going right - even 3 lines. Anchoring good moments helps "
        "you find them again on harder days."
    ),
    'neutral': (
        "Take a 2-minute quiet check-in. What does your body feel right now? "
        "What's one thing you'd like to leave behind today?"
    ),
}


def load_data(path: str = "journal_entries.csv") -> pd.DataFrame:
    """Load labeled journal entries."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} entries across {df['emotion'].nunique()} emotion classes.")
    print("Class counts:")
    print(df['emotion'].value_counts().to_string())
    return df


def build_pipeline() -> Pipeline:
    """Build a word + char n-gram TF-IDF + Logistic Regression pipeline.

    Why FeatureUnion?
    - Word n-grams capture phrases like "feeling sad", "so happy"
    - Char n-grams capture morphology: "anxi-", "worri-", "happy-"
    - Combining both helps the model generalize on small datasets
    """
    features = FeatureUnion([
        ('word', TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words='english',
            max_features=1500,
            min_df=1,
        )),
        ('char', TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(3, 5),
            max_features=2000,
            sublinear_tf=True,
        )),
    ])

    return Pipeline([
        ('features', features),
        ('clf', LogisticRegression(
            max_iter=2000,
            class_weight='balanced',
            C=2.0,
            random_state=42,
        )),
    ])


def evaluate_with_cv(df: pd.DataFrame) -> Pipeline:
    """Evaluate with 5-fold stratified CV, then refit on full data.

    Why CV not a single split?
    - With 100 entries a single 25-entry test set is too noisy
    - CV averages 5 evaluations on different folds - far more reliable
    - After evaluation, refit on all data so nothing is wasted at inference
    """
    X = df['entry_text']
    y = df['emotion']

    pipeline = build_pipeline()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n--- 5-fold stratified cross-validation ---")
    scores_acc = cross_val_score(pipeline, X, y, cv=skf, scoring='accuracy')
    scores_f1 = cross_val_score(pipeline, X, y, cv=skf, scoring='f1_macro')

    print(f"Accuracy:  {scores_acc.mean():.3f} (+/- {scores_acc.std():.3f})")
    print(f"Macro F1:  {scores_f1.mean():.3f} (+/- {scores_f1.std():.3f})")
    print(f"Fold accuracies: {[round(s, 3) for s in scores_acc]}")

    pipeline.fit(X, y)
    print("\nRefit on full dataset for inference.")
    return pipeline


def recommend(entry: str, pipeline: Pipeline) -> dict:
    """Predict emotion and return a coping strategy with confidence."""
    emotion = pipeline.predict([entry])[0]
    probs = pipeline.predict_proba([entry])[0]
    confidence = round(float(max(probs)), 3)

    return {
        'entry': entry,
        'predicted_emotion': emotion,
        'confidence': confidence,
        'coping_strategy': COPING_STRATEGIES[emotion],
        'escalate_to_llm': confidence < 0.45,
    }


def run_sample_predictions(model) -> None:
    """Run 6 fixed demo entries — useful for first-time users
    cloning the repo or recruiters reviewing the project."""
    sample_entries = [
        "I can't stop thinking about the viva tomorrow. My chest feels tight.",
        "Finally cleared the certification! Feeling on top of the world.",
        "I'm so tired of explaining myself to my parents. Nothing is ever enough.",
        "Just had a quiet evening at home. Nothing special, but okay.",
        "I miss my best friend. We haven't really spoken in months.",
        "Got a thoughtful gift from a senior at work, didn't expect it.",
    ]
    print("\n" + "#" * 70)
    print("# DEMO: Sample predictions on 6 journal entries")
    print("#" * 70)
    for entry in sample_entries:
        r = recommend(entry, model)
        print_recommendation(r)


def print_recommendation(r: dict) -> None:
    """Format a recommendation cleanly for display."""
    print(f"\nEntry: {r['entry']}")
    print(f"  -> Emotion: {r['predicted_emotion']} (confidence: {r['confidence']})")
    print(f"  -> Escalate to LLM: {r['escalate_to_llm']}")
    print(f"  -> Suggestion: {r['coping_strategy']}")


def run_interactive(model) -> None:
    """Interactive REPL — type a journal entry, get emotion + coping strategy."""
    print("\n" + "#" * 70)
    print("# INTERACTIVE MODE")
    print("# Type a journal entry (how you're feeling today) and press Enter.")
    print("# Type 'exit' (or press Enter on an empty line) to quit.")
    print("#" * 70)

    while True:
        try:
            entry = input("\nJournal entry > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if entry.lower() in ('exit', 'quit', ''):
            print("Goodbye.")
            break

        r = recommend(entry, model)
        print_recommendation(r)


if __name__ == "__main__":
    df = load_data()
    model = evaluate_with_cv(df)

    # Step 1: Show 6 demo predictions
    run_sample_predictions(model)

    # Step 2: Drop into interactive mode for live testing
    run_interactive(model)