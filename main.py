import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, f1_score, classification_report
import pickle 

# NLTK resources are download
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

# Load and prepare the dataset
df = pd.read_csv("data/SMSSpamCollection", sep="\t", names=["label", "message"])

df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Text Preprocessing Function
def preprocess_text(text):
    text = text.lower()
    text = "".join(char for char in text if char not in string.punctuation)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

# preprocessing
df["processed_message"] = df["message"].apply(preprocess_text)

# Vectorization and Feature Setup
tfidf = TfidfVectorizer()
X = tfidf.fit_transform(df["processed_message"])
y = df["label"]  # Assigned correctly after label mapping

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model Training
model = MultinomialNB()
model.fit(X_train, y_train) 
print("Model trained successfully!")

# 6. Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy:  {accuracy:.4f} (Overall correctness)")
print(f"Precision: {precision:.4f} (Ability to avoid flagging safe mail as spam)")
print(f"F1-Score:  {f1:.4f} (Balanced harmonic mean of the system)")
print("\nDetailed Classification Report:\n", classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

with open("spam_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(tfidf, file)

print("Saved model")
