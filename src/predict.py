# src/predict.py
import joblib
from preprocess import clean_text, remove_stopwords

MODEL_PATH = "models/best_model.joblib"

def load_model(path=MODEL_PATH):
    return joblib.load(path)

def predict_text(model, text):
    processed = remove_stopwords(clean_text(text))
    return model.predict([processed])[0]

if __name__ == "__main__":
    model = load_model()
    print("Enter document text (type 'quit' to exit):")
    while True:
        s = input(">>> ")
        if s.strip().lower() in ('quit','exit'):
            break
        print("Prediction:", predict_text(model, s))
