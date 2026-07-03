import pickle
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

# ensuring nltk resources modules
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

# Load saved models
with open("spam_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("tfidf_vectorizer.pkl", 'rb') as file:
    tfidf = pickle.load(file)

message = input("Enter a message: ")

# Preprocessing
def preprocess_text(text):
    text = text.lower()
    text = "".join(char for char in text if char not in string.punctuation)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

processed_message = preprocess_text(message)
message_vector = tfidf.transform([processed_message])

prediction = model.predict(message_vector)
probabilities = model.predict_proba(message_vector)

spam_prob = probabilities[0][1] * 100
ham_prob = probabilities[0][0] * 100

if prediction[0] == 1:
    print("Classification: Spam")
else:
    print("Classification: Ham")

print(f"Ham Probability: {ham_prob:.2f}%")
print(f"Spam Probability: {spam_prob:.2f}%")
