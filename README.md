# 📝 Abstractive Text Summarization on Amazon Fine Food Reviews

A sequence-to-sequence deep learning model that generates short, human-like summaries of Amazon food reviews. Built with a **3-layer stacked LSTM encoder**, an **LSTM decoder**, and an **attention mechanism** in TensorFlow/Keras.

## How It Works

1. **Preprocessing:** lowercase, remove parentheses and non-letters, strip stopwords, and drop very short words
2. **Filtering:** keep reviews of at most 80 words and summaries of at most 10 words
3. **Tokenization:** rare words (low frequency) are excluded from the vocabulary; sequences are padded
4. **Model:** embedding → 3 stacked LSTMs (encoder) → LSTM decoder with attention → softmax over the vocabulary
5. **Inference:** separate encoder and decoder models generate summaries word by word, from a `start` token to an `end` token

## Tech Stack

Python · TensorFlow/Keras · NLTK · Pandas · NumPy · scikit-learn

## Getting Started

```bash
git clone https://github.com/Gift-the-glitch/amazon-review-summarization.git
cd amazon-review-summarization
pip install -r requirements.txt
python summarization.py
```

## Example Output

```
Review: <original review>
Original Summary: <human-written summary>
Predicted Summary: <model-generated summary>
```

*(Replace with real results after training.)*

## Dataset

Amazon Fine Food Reviews (`Text` and `Summary` columns), loaded from a hosted CSV.

## Possible Improvements

- Pretrained embeddings (GloVe)
- Beam search decoding
- ROUGE score evaluation
- Transformer-based summarization (T5, BART)
