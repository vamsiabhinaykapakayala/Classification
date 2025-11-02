# src/evaluate.py
import joblib
import pandas as pd
from preprocess import clean_text, remove_stopwords
from sklearn.metrics import classification_report, confusion_matrix

MODEL_PATH = "models/best_model.joblib"
TEST_CSV = "data/train.csv"  # change to data/test.csv if you have a separate test set

def load_model(path=MODEL_PATH):
    return joblib.load(path)

def evaluate(model, csv=TEST_CSV):
    df = pd.read_csv(csv)
    df = df.dropna(subset=['text', 'label'])
    texts = df['text'].astype(str).map(clean_text).map(remove_stopwords).tolist()
    y_true = df['label'].tolist()
    y_pred = model.predict(texts)
    print(classification_report(y_true, y_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    model = load_model()
    evaluate(model)
