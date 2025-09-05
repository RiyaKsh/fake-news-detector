from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import nltk

# Download stopwords once
nltk.download('stopwords')

app = Flask(__name__)
CORS(app)  # allow requests from frontend

# Load trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Initialize stemmer and stopwords once
port_stem = PorterStemmer()
stop_words = set(stopwords.words('english'))

def stemming(content):
    """Preprocess text: remove non-letters, lowercase, remove stopwords, stem words"""
    content = re.sub('[^a-zA-Z]', ' ', content)
    content = content.lower().split()
    content = [port_stem.stem(word) for word in content if word not in stop_words]
    return ' '.join(content)

@app.route("/", methods=["GET"])
def home():
    return "🚀 Fake News Detection API is running! POST news text to /predict"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        text = data.get("text", "").strip()

        if not text:
            return jsonify({"error": "No text provided"}), 400

        # Preprocess and vectorize
        processed_text = stemming(text)
        vectorized_text = vectorizer.transform([processed_text])

        # Predict
        prediction = model.predict(vectorized_text)[0]

        return jsonify({"prediction": int(prediction)})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Run the app on localhost
    app.run(debug=True)