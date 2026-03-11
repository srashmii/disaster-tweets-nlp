# Disaster Tweets NLP – Model benchmarks

NLP text classification on Kaggle “Disaster Tweets”: classical baseline, Keras models (Dense/LSTM/GRU/BiRNN/Conv1D), and TensorFlow Hub Universal Sentence Encoder — compared on accuracy, precision, recall, and F1.

---

## Overview

Classify tweets as **real disaster** (1) or **not** (0). This repo is set up as a small case study:

- Strong classical baseline (TF-IDF + Naive Bayes)
- Several neural architectures
- Transfer learning with **Universal Sentence Encoder (USE)**
- Same evaluation metrics across all runs

Dataset: [Kaggle NLP Getting Started](https://www.kaggle.com/competitions/nlp-getting-started). Do not commit the raw data; keep it local (see below).

---

## Models

- **Baseline:** TF-IDF + Multinomial Naive Bayes  
- **Neural:** simple_dense, lstm, gru, bidirectional, conv1d (TextVectorization → Embedding → architecture → sigmoid)  
- **Transfer:** USE from TensorFlow Hub with a small classifier head  
- **Low-data:** USE trained on 10% of data

Metrics: accuracy, precision, recall, F1.

---

## Setup

**Requirements:** Python 3.10+, pip. GPU optional.

```bash
git clone https://github.com/srashmii/disaster-tweets-nlp.git
cd disaster-tweets-nlp
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Data:** Download from [Kaggle](https://www.kaggle.com/competitions/nlp-getting-started/data). Place `nlp_getting_started.zip` in the same folder as `NLP_Project.ipynb`, or put `train.csv`, `test.csv`, and `sample_submission.csv` there.

---

## Run

```bash
jupyter notebook   # or jupyter lab
```

Open `NLP_Project.ipynb` and run all cells (Restart Kernel & Run All for full reproducibility).

`helper_functions.py` provides TensorBoard callbacks, plotting, and metric helpers.

---

## References

- [Kaggle competition](https://www.kaggle.com/competitions/nlp-getting-started)
- [TensorFlow Hub USE](https://www.tensorflow.org/hub/tutorials/semantic_similarity_with_tf_hub_universal_encoder)
- [Keras TextVectorization](https://www.tensorflow.org/api_docs/python/tf/keras/layers/TextVectorization)
- [sklearn TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)

---

## License

MIT. See `LICENSE`.
