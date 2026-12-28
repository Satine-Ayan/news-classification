# News Article Classification

A multi-class Machine Learning pipeline that classifies news articles into 7 categories (**International**, **Business**, **Technology**, **Entertainment**, **Sports**, **General**, and **Health**) by combining cleaned article text, extracted URL tokens, and structured metadata (source, PageRank, temporal features, and article length).

- **Full Report:** [docs/report.pdf](docs/report.pdf)

---

## Project Overview

The dataset contains **100,000** news records split into **80,000** labeled development records and **20,000** unlabeled evaluation records. Because the class distribution is imbalanced (e.g., *International* is the largest class while *Health* is the smallest), models are evaluated using **Macro F1-score** with 5-fold stratified cross-validation.

### Feature Engineering & Preprocessing
- **URL Tokenization:** Extracts the first URL from each article before text cleaning, strips domains/numbers/punctuation, and tokenizes path segments as a separate TF-IDF feature.
- **Text Cleaning:** Decodes HTML entities, removes HTML tags, URLs, and non-alphanumeric characters, lowercases text, and concatenates `title` + `article`.
- **Duplicate Resolution:** Removes duplicate `(source, title, article)` records in the training split while keeping the most frequent label per group.
- **Metadata & Temporal Features:**
  - Groups rare news sources (`count ≤ 5` in train) into `"OTHER"` to reduce one-hot sparsity (1,359 unique sources originally, ~70% appearing ≤5 times).
  - Applies **cyclic sine/cosine encoding** to `month` and `dayofweek`, and one-hot encodes `year` and `page_rank`.
  - Adds standardized `article_length` (word count of the cleaned article).
- **Vectorization:** Uses separate `TfidfVectorizer` pipelines for article text (`max_features=100,000`, unigrams & bigrams) and URL tokens (`max_features=20,000`), integrated with `ColumnTransformer` to prevent data leakage.

---

## Model & Tuning

Three linear model families suitable for high-dimensional sparse TF-IDF features were compared via `GridSearchCV` (5-fold stratified CV, optimizing **Macro F1**):
- Logistic Regression (`saga` solver)
- LinearSVC
- **SGDClassifier** *(selected)* — `loss="log_loss"`, `penalty="l2"`, `alpha=1e-5`, `class_weight="balanced"`, `tol=1e-5`, `max_iter=1000`

---

## Results

The final `SGDClassifier` pipeline achieves a **Macro F1-score of 0.73** on the held-out test split (80/20 stratified split):

- **Strongest categories:** *Sports* (~0.86 F1) and *Technology* (~0.84 F1), followed by *Business* and *International* (~0.77–0.79 F1).
- **Most challenging categories:** *Entertainment* (~0.57 F1) and *General* (~0.54 F1), which share overlapping vocabulary with *International* and specific domains.

See [docs/report.pdf](docs/report.pdf) for class distributions, word clouds, the full confusion matrix, and per-class F1 plots.

---

## Repository Structure

```text
.
├── data/
│   ├── development.csv         # Labeled training/validation data (not tracked in Git)
│   └── evaluation.csv          # Unlabeled evaluation data (not tracked in Git)
├── docs/
│   └── report.pdf              # Full EDA, methodology, tuning, and error analysis
├── src/
│   └── main.py                # End-to-end preprocessing, training, evaluation, and prediction script
├── .gitignore
├── requirements.txt
└── README.md
```

## How to Run
1. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2. Place development.csv and evaluation.csv ([data](https://drive.google.com/drive/folders/1ugpbemnhgzXnzYDdvJWLTTHgazZNFlya?usp=sharing)) inside the data/ folder.

3. Run the pipeline:
    ```bash
    python src/main.py
    ```
This prints the held-out classification report and writes evaluation predictions to submission.csv.

## Author
Satine Aghababyan — Individual project (Politecnico di Torino)