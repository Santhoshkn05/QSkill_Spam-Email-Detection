import string
from pathlib import Path
import pickle

import nltk
from flask import Flask, render_template, request
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "template"),
    static_folder=str(BASE_DIR / "template"),
    static_url_path="/template",
)


def ensure_nltk_data():
    resources = {
        "tokenizers/punkt": "punkt",
        "corpora/stopwords": "stopwords",
    }

    for resource_path, package in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package, quiet=True)


ensure_nltk_data()

with open(BASE_DIR / "spam_model.pkl", "rb") as file:
    model = pickle.load(file)

with open(BASE_DIR / "tfidf_vectorizer.pkl", "rb") as file:
    tfidf = pickle.load(file)


def preprocess_text(text):
    text = text.lower()
    text = "".join(char for char in text if char not in string.punctuation)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)


def classify_message(message):
    processed_message = preprocess_text(message)
    message_vector = tfidf.transform([processed_message])
    prediction = model.predict(message_vector)[0]
    probabilities = model.predict_proba(message_vector)[0]

    return {
        "label": "Spam" if prediction == 1 else "Ham",
        "ham_probability": round(probabilities[0] * 100, 2),
        "spam_probability": round(probabilities[1] * 100, 2),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    message = ""

    if request.method == "POST":
        message = request.form.get("message", "").strip()

        if message:
            result = classify_message(message)
        else:
            error = "enter a message before predicting."

    return render_template("index.html", message=message, result=result, error=error)


if __name__ == "__main__":
    app.run(debug=True)
