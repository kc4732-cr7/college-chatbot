from flask import Flask, render_template, request, jsonify
import pickle
import json
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
with open('intents.json') as f:
    intents = json.load(f)
lemmatizer = WordNetLemmatizer()

def get_intent(user_input):
    tokens = nltk.word_tokenize(user_input)
    tokens = [lemmatizer.lemmatize(w.lower()) for w in tokens]
    X = vectorizer.transform([' '.join(tokens)]).toarray()
    intent = model.predict(X)[0]
    for i in intents['intents']:
        if i['tag'] == intent:
            return np.random.choice(i['responses'])
    return "Sorry, I didn't understand that."

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_msg = request.json['message']
    response = get_intent(user_msg)
    return jsonify({'response': response})

if __name__ == '__main__':
    app.run(debug=True)
