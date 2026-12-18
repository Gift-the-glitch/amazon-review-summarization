"""Abstractive text summarization on Amazon Fine Food Reviews.

Seq2seq model: 3-layer stacked LSTM encoder, LSTM decoder, and attention.

Usage:
    python summarization.py                      # train on the full dataset
    python summarization.py --sample-size 50000  # quicker run on a subset
    python summarization.py --skip-training      # load saved weights and only generate
                                                 # (use the same --sample-size as when training)
"""

import argparse
import os
import re

import nltk
import numpy as np
import pandas as pd
import tensorflow as tf
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    LSTM,
    Attention,
    Concatenate,
    Dense,
    Embedding,
    Input,
    TimeDistributed,
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_URL = "https://confrecordings.ams3.digitaloceanspaces.com/reviews_amazon.csv"

MAX_TEXT_LEN = 80  # max words in a review
MAX_SUMMARY_WORDS = 8  # max words in a summary (before start/end tokens)
MAX_SUMMARY_LEN = MAX_SUMMARY_WORDS + 2  # including 'start' and 'end'

TEXT_RARE_THRESHOLD = 4
SUMMARY_RARE_THRESHOLD = 6

LATENT_DIM = 300
EMBEDDING_DIM = 100
SEED = 0


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
_STOP_WORDS = None


def _stop_words():
    global _STOP_WORDS
    if _STOP_WORDS is None:
        _STOP_WORDS = set(stopwords.words("english"))
    return _STOP_WORDS


def textcleaner(text, remove_stopwords=True):
    """Lowercase, drop parenthesized text and non-letters, optionally drop stopwords."""
    text = str(text).lower()
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = re.sub(r"m{2,}", "mm", text)
    tokens = text.split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in _stop_words()]
    return " ".join(t for t in tokens if len(t) > 1)


def load_and_clean(sample_size=None):
    """Load the CSV, clean it, filter by length, and add start/end tokens to summaries."""
    nltk.download("stopwords", quiet=True)
    data = pd.read_csv(DATA_URL)
    print("Shape of data:", data.shape)

    data = data.dropna(subset=["Text", "Summary"])
    if sample_size:
        data = data.sample(n=min(sample_size, len(data)), random_state=SEED)

    # Reviews: stopwords removed. Summaries: stopwords kept so output reads naturally.
    data["cleaned_text"] = data["Text"].apply(lambda t: textcleaner(t, remove_stopwords=True))
    data["cleaned_summary"] = data["Summary"].apply(lambda s: textcleaner(s, remove_stopwords=False))

    cleaned = data[["cleaned_text", "cleaned_summary"]].replace("", np.nan).dropna()

    keep = (cleaned["cleaned_text"].str.split().str.len() <= MAX_TEXT_LEN) & (
        cleaned["cleaned_summary"].str.split().str.len() <= MAX_SUMMARY_WORDS
    )
    df = cleaned[keep].rename(columns={"cleaned_text": "text", "cleaned_summary": "summary"})
    df["summary"] = "start " + df["summary"] + " end"
    df = df.reset_index(drop=True)
    print(f"{len(df)} review/summary pairs after cleaning and filtering")
    print(df.head(2))
    return df


def fit_tokenizer(texts, rare_threshold, name):
    """Fit a tokenizer, then refit it keeping only words seen at least `rare_threshold` times."""
    tok = Tokenizer()
    tok.fit_on_texts(texts)

    total_words = len(tok.word_counts)
    rare_words = sum(1 for c in tok.word_counts.values() if c < rare_threshold)
    total_freq = sum(tok.word_counts.values())
    rare_freq = sum(c for c in tok.word_counts.values() if c < rare_threshold)
    print(f"[{name}] rare words: {rare_words / total_words:.1%} of vocabulary, "
          f"{rare_freq / total_freq:.1%} of all occurrences")

    tok = Tokenizer(num_words=total_words - rare_words)
    tok.fit_on_texts(texts)
    return tok


def prepare_data(sample_size=None):
    df = load_and_clean(sample_size)

    x_tr, x_val, y_tr, y_val = train_test_split(
        df["text"].to_numpy(), df["summary"].to_numpy(),
        test_size=0.1, random_state=SEED, shuffle=True,
    )
    print("x_tr:", x_tr.shape, "x_val:", x_val.shape)

    x_tok = fit_tokenizer(list(x_tr), TEXT_RARE_THRESHOLD, "text")
    y_tok = fit_tokenizer(list(y_tr), SUMMARY_RARE_THRESHOLD, "summary")

    x_tr = pad_sequences(x_tok.texts_to_sequences(x_tr), maxlen=MAX_TEXT_LEN, padding="post")
    x_val = pad_sequences(x_tok.texts_to_sequences(x_val), maxlen=MAX_TEXT_LEN, padding="post")
    y_tr = pad_sequences(y_tok.texts_to_sequences(y_tr), maxlen=MAX_SUMMARY_LEN, padding="post")
    y_val = pad_sequences(y_tok.texts_to_sequences(y_val), maxlen=MAX_SUMMARY_LEN, padding="post")

    # Drop samples whose summary collapsed to just 'start' and 'end'
    tr_mask = (y_tr != 0).sum(axis=1) > 2
    val_mask = (y_val != 0).sum(axis=1) > 2
    x_tr, y_tr = x_tr[tr_mask], y_tr[tr_mask]
    x_val, y_val = x_val[val_mask], y_val[val_mask]

    x_voc = x_tok.num_words + 1
    y_voc = y_tok.num_words + 1
    print("x_voc:", x_voc, "y_voc:", y_voc)
    return x_tr, x_val, y_tr, y_val, x_tok, y_tok, x_voc, y_voc


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_models(x_voc, y_voc):
    """Build the training model plus the encoder/decoder models used for inference."""
    # Encoder
    encoder_inputs = Input(shape=(MAX_TEXT_LEN,))
    enc_emb = Embedding(x_voc, EMBEDDING_DIM, trainable=True)(encoder_inputs)

    encoder_lstm1 = LSTM(LATENT_DIM, return_sequences=True, return_state=True,
                         dropout=0.4, recurrent_dropout=0.4)
    enc_out1, _, _ = encoder_lstm1(enc_emb)
    encoder_lstm2 = LSTM(LATENT_DIM, return_sequences=True, return_state=True,
                         dropout=0.4, recurrent_dropout=0.4)
    enc_out2, _, _ = encoder_lstm2(enc_out1)
    encoder_lstm3 = LSTM(LATENT_DIM, return_sequences=True, return_state=True,
                         dropout=0.4, recurrent_dropout=0.4)
    encoder_outputs, state_h, state_c = encoder_lstm3(enc_out2)

    # Decoder
    decoder_inputs = Input(shape=(None,))
    dec_emb_layer = Embedding(y_voc, EMBEDDING_DIM, trainable=True)
    dec_emb = dec_emb_layer(decoder_inputs)

    decoder_lstm = LSTM(LATENT_DIM, return_sequences=True, return_state=True,
                        dropout=0.4, recurrent_dropout=0.2)
    decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=[state_h, state_c])

    # Attention over encoder outputs, then softmax over the summary vocabulary
    attention = Attention()
    attn_out = attention([decoder_outputs, encoder_outputs])
    merged = Concatenate(axis=-1, name="concat_layer")([decoder_outputs, attn_out])
    decoder_dense = TimeDistributed(Dense(y_voc, activation="softmax"))
    final_outputs = decoder_dense(merged)

    model = Model([encoder_inputs, decoder_inputs], final_outputs)

    # Inference: encoder
    encoder_model = Model(encoder_inputs, [encoder_outputs, state_h, state_c])

    # Inference: decoder (one step at a time, reusing the trained layers)
    dec_state_in_h = Input(shape=(LATENT_DIM,))
    dec_state_in_c = Input(shape=(LATENT_DIM,))
    dec_hidden_in = Input(shape=(MAX_TEXT_LEN, LATENT_DIM))

    dec_emb2 = dec_emb_layer(decoder_inputs)
    dec_out2, dec_h2, dec_c2 = decoder_lstm(dec_emb2, initial_state=[dec_state_in_h, dec_state_in_c])
    attn_out2 = attention([dec_out2, dec_hidden_in])
    merged2 = Concatenate(axis=-1, name="concat_layer_inf")([dec_out2, attn_out2])
    dec_probs = decoder_dense(merged2)

    decoder_model = Model(
        [decoder_inputs, dec_hidden_in, dec_state_in_h, dec_state_in_c],
        [dec_probs, dec_h2, dec_c2],
    )
    return model, encoder_model, decoder_model


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
def decode_sequence(input_seq, encoder_model, decoder_model, y_tok):
    """Greedy-decode a summary for one padded review of shape (1, MAX_TEXT_LEN)."""
    enc_out, h, c = encoder_model.predict(input_seq, verbose=0)
    target_seq = np.array([[y_tok.word_index["start"]]])

    words = []
    for _ in range(MAX_SUMMARY_LEN):
        probs, h, c = decoder_model.predict([target_seq, enc_out, h, c], verbose=0)
        idx = int(np.argmax(probs[0, -1, :]))
        word = y_tok.index_word.get(idx, "")
        if idx == 0 or word == "end":
            break
        words.append(word)
        target_seq = np.array([[idx]])
    return " ".join(words)


def seq2text(seq, x_tok):
    return " ".join(x_tok.index_word[i] for i in seq if i != 0 and i in x_tok.index_word)


def seq2summary(seq, y_tok):
    skip = {0, y_tok.word_index["start"], y_tok.word_index["end"]}
    return " ".join(y_tok.index_word[i] for i in seq if i not in skip and i in y_tok.index_word)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Amazon review summarization (seq2seq + attention)")
    parser.add_argument("--sample-size", type=int, default=None,
                        help="use a random subset of the reviews (faster training)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--weights", default="seq2seq.weights.h5", help="where to save/load weights")
    parser.add_argument("--skip-training", action="store_true", help="load saved weights instead of training")
    parser.add_argument("--examples", type=int, default=5, help="validation examples to summarize")
    args = parser.parse_args()

    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    x_tr, x_val, y_tr, y_val, x_tok, y_tok, x_voc, y_voc = prepare_data(args.sample_size)
    model, encoder_model, decoder_model = build_models(x_voc, y_voc)
    model.summary()

    if args.skip_training:
        if not os.path.exists(args.weights):
            raise SystemExit(f"No weights found at {args.weights}. Train first.")
        model.load_weights(args.weights)
        print("Loaded weights from", args.weights)
    else:
        model.compile(optimizer="rmsprop", loss="sparse_categorical_crossentropy")
        early_stop = EarlyStopping(monitor="val_loss", mode="min", patience=2,
                                   restore_best_weights=True, verbose=1)
        # Teacher forcing: decoder input is the summary minus its last token,
        # and the target is the same summary shifted one step ahead.
        model.fit(
            [x_tr, y_tr[:, :-1]], y_tr[:, 1:],
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=[early_stop],
            validation_data=([x_val, y_val[:, :-1]], y_val[:, 1:]),
        )
        model.save_weights(args.weights)
        print("Saved weights to", args.weights)

    # Show predictions on held-out validation data
    for i in range(min(args.examples, len(x_val))):
        print("Review:", seq2text(x_val[i], x_tok))
        print("Original Summary:", seq2summary(y_val[i], y_tok))
        print("Predicted Summary:",
              decode_sequence(x_val[i].reshape(1, MAX_TEXT_LEN), encoder_model, decoder_model, y_tok))
        print("\n" + "-" * 100 + "\n")


if __name__ == "__main__":
    main()
