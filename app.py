from flask import Flask, render_template, request, jsonify
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import pad_sequences, to_categorical
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense

# Creating app
app = Flask(__name__)

# Global Variables
chat_history = []
tokenizer = Tokenizer()
model = None
max_len = 0
training_status = False


def train_model():
    global model
    global tokenizer
    global max_len
    global training_status

    if len(chat_history) < 1:
        return

    training_status = True

    text = " ".join(chat_history).lower()

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([text])

    vocab_size = len(tokenizer.word_index) + 1

    token_list = tokenizer.texts_to_sequences([text])[0]

    sequences = []

    for i in range(1, len(token_list)):
        sequences.append(token_list[:i + 1])

    if len(sequences) == 0:
        return

    max_len = max([len(i) for i in sequences])

    sequences = pad_sequences(
        sequences,
        maxlen=max_len,
        padding="pre"
    )

    # FIXED
    x = sequences[:, :-1]
    y = sequences[:, -1]

    y = to_categorical(y, num_classes=vocab_size)

    model = Sequential([
        Embedding(
            input_dim=vocab_size,
            output_dim=64,
            input_length=x.shape[1]
        ),
        SimpleRNN(128),
        Dense(vocab_size, activation='softmax')
    ])

    # FIXED metrics spelling
    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    model.fit(x, y, epochs=150, verbose=0)

    training_status = False


def predict_next_word(seed_text, top_k=5):
    global model
    global tokenizer
    global max_len

    if model is None:
        return []

    token_list = tokenizer.texts_to_sequences([seed_text])[0]

    if len(token_list) == 0:
        return []

    token_list = pad_sequences(
        [token_list],
        maxlen=max_len - 1,
        padding='pre'
    )

    preds = model.predict(token_list, verbose=0)[0]

    top_indices = preds.argsort()[-top_k:][::-1]

    predicted_words = []

    # FIXED tokenizer.word_index
    for pred_index in top_indices:
        for word, index in tokenizer.word_index.items():
            if index == pred_index:
                predicted_words.append(word)

    return predicted_words


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/chat', methods=['POST'])
def chat():
    data = request.json

    user = data.get('user')
    message = data.get('message')

    if message.strip() == '':
        return jsonify({'status': 'empty'})

    full_message = f"{user}: {message}"

    chat_history.append(full_message)

    train_model()

    predictions = predict_next_word(
        seed_text=message,
        top_k=5
    )

    return jsonify({
        "status": "success",
        "predictions": predictions,
        "chat_history": chat_history
    })


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    text = data.get('text')

    # FIXED strip spelling
    if text.strip() == '':
        return jsonify({"predictions": []})

    predictions = predict_next_word(
        seed_text=text,
        top_k=5
    )

    return jsonify({
        "status": "success",
        "predictions": predictions
    })


if __name__ == '__main__':
    app.run(debug=True)