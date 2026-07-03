# Spam Email/SMS Detector

A machine learning-based spam detection system that classifies messages as spam or ham (legitimate) using Natural Language Processing and a Naive Bayes classifier.

## Features

- Text Preprocessing: Lowercase conversion, punctuation removal, tokenization, and stopword removal
- Feature Extraction: TF-IDF vectorization for converting text to numerical features
- Machine Learning Model: Multinomial Naive Bayes classifier
- Web Interface: Flask-based web application for real-time spam detection
- Model Persistence: Trained model and vectorizer saved as pickle files

## Project Structure

Spam Email Detection/
├── app.py                      # Flask web application
├── main.py                     # Model training script
├── predict.py                  # Prediction utility
├── spam_model.pkl              # Trained Naive Bayes model
├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
├── data/
│   └── SMSSpamCollection       # SMS spam dataset
├── template/
│   └── index.html              # Web interface template
└── requirements.txt            # Python dependencies

## Installation

1. Clone the repository or download the project files

2. Install required dependencies:
bash
pip install flask nltk pandas scikit-learn

3. Download NLTK data (automatically handled by the scripts, but can be done manually):
bash
python -m nltk.downloader punkt stopwords

## Usage

### Training the Model

If you want to train the model from scratch:

bash
python main.py

This will:
- Load the SMS spam dataset from `data/SMSSpamCollection`
- Preprocess the text data
- Train a Multinomial Naive Bayes classifier
- Evaluate the model (accuracy, precision, F1-score)
- Save the trained model and TF-IDF vectorizer as pickle files

### Running the Web Application

To start the Flask web server:

bash
python app.py

Then open your browser and navigate to `http://127.0.0.1:5000`

### Making Predictions

You can also use the prediction utility directly:

bash
python predict.py

## Dataset

The project uses the SMS Spam Collection dataset, which contains:
- Ham messages: Legitimate SMS messages
- Spam messages: Unsolicited spam messages

The dataset should be placed in the `data/` directory as `SMSSpamCollection` in tab-separated format with columns: `label` and message.

## Model Performance

The model is evaluated using:
- Accuracy: Overall correctness of predictions
- Precision: Ability to avoid flagging safe mail as spam
- F1-Score: Balanced harmonic mean of precision and recall

## Technical Details

### Text Preprocessing Pipeline
1. Convert text to lowercase
2. Remove punctuation
3. Tokenize text into words
4. Remove English stopwords
5. Join tokens back into a processed string

### Classification Algorithm
- Algorithm: Multinomial Naive Bayes
- Feature Extraction: TF-IDF (Term Frequency-Inverse Document Frequency)
- Label Encoding: Ham → 0, Spam → 1

## Dependencies

- Flask: Web framework
- NLTK: Natural language processing toolkit
- Pandas: Data manipulation
- Scikit-learn: Machine learning algorithms
- Pickle: Model serialization
