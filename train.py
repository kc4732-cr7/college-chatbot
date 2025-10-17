import nltk
nltk.data.path.clear()
nltk.data.path.append(r"C:\Users\HP\AppData\Roaming\nltk_data")

import json
import nltk
import pickle
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

nltk.download('punkt')
nltk.download('wordnet')

with open('intents.json') as file:
    data = json.load(file)

corpus = []
labels = []
lemmatizer = WordNetLemmatizer()
for intent in data['intents']:
    for pattern in intent['patterns']:
        tokens = nltk.word_tokenize(pattern)
        tokens = [lemmatizer.lemmatize(w.lower()) for w in tokens]
        corpus.append(' '.join(tokens))
        labels.append(intent['tag'])

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(corpus).toarray()

model = MultinomialNB()
model.fit(X, labels)

pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))
