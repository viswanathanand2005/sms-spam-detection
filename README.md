# SMS Spam Classification

This project implements and compares three different approaches for classifying SMS messages as either "Ham" (legitimate) or "Spam". It utilizes Deep Learning (Dense Neural Networks, Bi-LSTM) and traditional Machine Learning (Support Vector Machines).

## Project Overview

The goal of this notebook is to detect spam messages using Natural Language Processing (NLP) techniques. The project covers the full pipeline from data preprocessing and visualization to model training and performance comparison.

### Models Implemented

1.  **Dense Neural Network (DNN):** A deep learning model using Learnable Embeddings and Global Average Pooling.
2.  **Bidirectional LSTM:** A Recurrent Neural Network (RNN) architecture capable of learning dependencies in both forward and backward directions of the text sequence.
3.  **Support Vector Machine (SVM):** A traditional machine learning classifier using TF-IDF features and text lemmatization.

## Dataset

The project relies on the **SMS Spam Collection Dataset** (typically named `spam.csv`).

- **Input:** Text SMS messages.
- **Target:** Label (`ham` or `spam`).

_Note: You must have the `spam.csv` file in the same directory as the notebook for it to run successfully._

## Prerequisites

To run this project, you will need Python installed along with the libraries listed in `requirements.txt`.

### Key Libraries Used

- **TensorFlow/Keras:** For building and training the Deep Learning models.
- **Scikit-Learn:** For the SVM model, TF-IDF vectorization, data splitting, and evaluation metrics.
- **NLTK:** For text preprocessing (Lemmatization) in the ML approach.
- **Pandas & NumPy:** For data manipulation.
- **Matplotlib & Seaborn:** For plotting graphs and confusion matrices.

## Installation

1.  Clone this repository or download the files.
2.  Install the required dependencies using pip:

````bash
pip install -r requirements.txt


---

## 📌 Methodology

### 1. Data Preprocessing

#### Cleaning
- Dropped unnecessary columns (e.g., `Unnamed`)
- Handled missing values

#### Label Encoding
- Converted categorical labels (`ham` / `spam`) into binary values (`0` / `1`)

#### Text Processing – Deep Learning Models
- Tokenization and standardization using **Keras `TextVectorization`**
- Automatic lowercasing and punctuation handling

#### Text Processing – SVM Model
- Lowercasing text
- Regex-based cleaning:
  - Removed URLs
  - Removed numbers
  - Removed special characters
- Lemmatization using **NLTK WordNetLemmatizer**
- TF-IDF vectorization to convert text into numerical feature vectors

---

### 2. Model Training

#### Dense Neural Network (DNN)
- Embedding layer with 128-dimensional vectors
- Dropout layer for regularization

#### Bidirectional LSTM
- Embedding layer followed by a Bidirectional LSTM
- Captures both forward and backward contextual information

#### Support Vector Machine (SVM)
- Trained on TF-IDF vectors
- Radial Basis Function (RBF) kernel used

---

### 3. Model Evaluation

Models were evaluated on a **20% held-out test set** using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score

---

## 📊 Results

| Model | Accuracy |
|------|---------|
| Dense Embedding Model | ~97% |
| Bidirectional LSTM | ~97.9% |
| SVM (TF-IDF + RBF) | ~98.1% |

> **Note:** Results may vary slightly due to random initialization and data splitting.

---

## 📈 Visualizations

The notebook generates the following visual outputs:

- Bar chart showing class distribution (imbalance check)
- Confusion matrix heatmap for the deep learning model
- Grouped bar chart comparing performance metrics of all three models

---

## 🚀 Usage

To run the project, open a terminal and execute:

```bash
jupyter notebook test.ipynb
````
