from flask import Flask, render_template, request, jsonify
import pandas as pd
import re
import random
from textblob import TextBlob

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# =========================
# LOAD + TRAIN MODEL
# =========================

df = pd.read_csv("dataset.csv")
df = df.rename(columns={"sentence": "text"})
df['sentiment'] = df['sentiment'].replace({0: 'negative', 1: 'positive', 4: 'positive'})
df = df.sample(5000)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df['text'] = df['text'].apply(clean_text)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = MultinomialNB()
model.fit(X_train, y_train)

# =========================
# SPELL CORRECTION
# =========================

def correct_spelling(text):
    words = text.split()
    corrected = []

    for word in words:
        if len(word) <= 3:
            corrected.append(word)
        else:
            corrected.append(str(TextBlob(word).correct()))

    return " ".join(corrected)

# =========================
# NEXT WORD PREDICTION
# =========================

def predict_next_word(text):
    words = text.split()
    if not words:
        return []

    last_word = words[-1]

    if len(last_word) < 3:
        return []

    vocab = vectorizer.get_feature_names_out()

    suggestions = [
        w for w in vocab
        if w.startswith(last_word) and w.isalpha() and len(w) < 12
    ]

    return suggestions[:3]

# =========================
# RESPONSES
# =========================

positive_responses = [
    "That’s really nice to hear 😊",
    "Aww that’s good 💫",
    "Love that for you ✨"
]

negative_responses = [
    "I’m here for you 💙",
    "That sounds tough… wanna talk about it?",
    "It’s okay, I’m listening 🤍"
]

# 🚨 SELF-HARM DETECTION KEYWORDS
danger_keywords = [
    "kill myself", "suicide", "die", "end my life", "want to die"
]

# =========================
# ROUTES
# =========================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json["message"]
    user_lower = user_input.lower().strip()

    # Greeting
    if user_lower in ["hi", "hey", "hello"]:
        return jsonify({
            "corrected": user_input,
            "reply": "Heyy 👋 What's up?",
            "next_words": []
        })

    # Exit
    if user_lower == "exit":
        return jsonify({
            "corrected": user_input,
            "reply": "Goodbye 💙 (refresh page to restart)",
            "exit": True,
            "next_words": []
        })

    # 🚨 SELF-HARM CHECK
    if any(word in user_lower for word in danger_keywords):
        return jsonify({
            "corrected": user_input,
            "reply": "I’m really sorry you’re feeling this way 💙 You’re not alone. Please consider reaching out to someone you trust or a professional.",
            "next_words": []
        })

    corrected = correct_spelling(user_input)
    cleaned = clean_text(corrected)

    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]

    if prediction == "positive":
        reply = random.choice(positive_responses)
    else:
        reply = random.choice(negative_responses)

    next_words = predict_next_word(cleaned)

    return jsonify({
        "corrected": corrected,
        "reply": reply,
        "next_words": next_words
    })

if __name__ == "__main__":
    app.run(debug=True)