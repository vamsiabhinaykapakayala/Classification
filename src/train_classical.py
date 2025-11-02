# src/train_classical.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from preprocess import clean_text, remove_stopwords

def load_dataset(path):
    df = pd.read_csv(path)
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError("CSV must contain 'text' and 'label' columns")
    df = df.dropna(subset=['text', 'label'])
    return df

def prepare_texts(df, text_col='text'):
    texts = df[text_col].astype(str).map(clean_text).map(remove_stopwords).tolist()
    return texts

def train(train_csv='data/train.csv', output_path='models/best_model.joblib'):
    # Load and prepare data
    df = load_dataset(train_csv)
    X = prepare_texts(df)
    y = df['label'].tolist()

    # Automatically adjust split for small datasets
    if len(X) < 10:
        test_size = 0.5  # half for validation if very small
    elif len(X) < 30:
        test_size = 0.3
    else:
        test_size = 0.15

    # Disable stratify if classes too small
    stratify_param = None
    try:
        if len(set(y)) > 1 and all(y.count(cls) > 1 for cls in set(y)) and len(X) > 5:
            stratify_param = y
    except Exception:
        stratify_param = None

    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify_param
    )

    # Build pipeline (TF-IDF + Logistic Regression)
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1,2), min_df=1, max_df=0.95)),
        ('clf', LogisticRegression(max_iter=1000))
    ])

    print(f"Training on {len(X_train)} samples, validating on {len(X_val)} samples...")
    pipe.fit(X_train, y_train)
    print("✅ Training complete.\n")

    # Evaluate
    if len(X_val) > 0:
        y_pred = pipe.predict(X_val)
        print("=== Validation Results ===")
        print(classification_report(y_val, y_pred))
        print("Confusion matrix:")
        print(confusion_matrix(y_val, y_pred))
    else:
        print("⚠️ Not enough samples for validation; model trained on all data.")

    # Save model
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(pipe, output_path)
    print(f"\n💾 Saved model to {output_path}")

if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else "data/train.csv"
    train(csv)
