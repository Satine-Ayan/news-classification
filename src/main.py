import numpy as np
import pandas as pd
import re
import html
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report

np.random.seed(42)

def main(): 
    df_dev = pd.read_csv('data/development.csv')
    df_eval = pd.read_csv('data/evaluation.csv')

    def clean_data(df_dev):
        df_dev.replace(r"^\s*\\N\s*$", pd.NA, regex=True, inplace=True)

        def normalize_text_light(text):
            if pd.isna(text):
                return text
            return str(text).strip()
        
        def extract_first_url(df, text_column):
            url_pattern = r'(https?://[^\s"<>]+)'
            url_series = df[text_column].astype(str).str.extract(url_pattern, expand=False)
            content = url_series.str.replace(r'^https?://[^/]+/', '', regex=True)
            final_content = content.str.replace(r'(https?://|www\.|[\w-]+\.(com|net|org|gov|edu))', '', regex=True)
            return np.array(final_content)
        
        df_dev['first_url'] = extract_first_url(df_dev, 'article')

        def first_url_to_tokens(text):
            if not isinstance(text, str) or text.strip() == "":
                return ""
            
            text = text.lower()

            text = re.sub(r'https?://', ' ', text)
            
            tokens = re.split(r"[\/_\-\.\*\\=:\?&0-9]", text)
            
            tokens_str = ""
            for t in tokens:
                if len(t) > 2:
                    tokens_str = tokens_str + t + " "
            
            return tokens_str
        
        df_dev["first_url_tokens"] = df_dev["first_url"].apply(first_url_to_tokens)

        df_dev["title"] = df_dev["title"].apply(normalize_text_light)
        df_dev["article"] = df_dev["article"].apply(normalize_text_light)

        def clean_text(text):
            if pd.isna(text):
                return text
            
            # Decode HTML entities
            text = html.unescape(text)
            
            # Remove HTML tags
            text = re.sub(r"<.*?>", " ", text)
            
            # Remove URLs
            text = re.sub(r"http\S+", " ", text)
            
            # Remove non-alphanumeric characters
            text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
            
            # Normalize spaces
            text = re.sub(r"\s+", " ", text).strip()
            
            return text.lower()

        df_dev.loc[:, "title"] = df_dev["title"].apply(clean_text)
        df_dev.loc[:, "article"] = df_dev["article"].apply(clean_text)
        df_dev["article_length"] = df_dev["article"].fillna("").str.split().apply(len)

        df_dev = df_dev.copy()
        df_dev["text"] = df_dev["title"].fillna("") + " " + df_dev["article"].fillna("")

        df_dev["timestamp"] = pd.to_datetime(df_dev["timestamp"], errors="coerce")
        df_dev["year"] = df_dev["timestamp"].dt.year
        df_dev["month"] = df_dev["timestamp"].dt.month
        df_dev["dayofweek"] = df_dev["timestamp"].dt.dayofweek
        df_dev["month"] = df_dev["month"].fillna(df_dev["month"].mode()[0]).astype(int)
        df_dev["dayofweek"] = df_dev["dayofweek"].fillna(df_dev["dayofweek"].mode()[0]).astype(int)

        df_dev["month_sin"] = np.sin(2 * np.pi * df_dev["month"] / 12)
        df_dev["month_cos"] = np.cos(2 * np.pi * df_dev["month"] / 12)

        df_dev["dow_sin"] = np.sin(2 * np.pi * df_dev["dayofweek"] / 7)
        df_dev["dow_cos"] = np.cos(2 * np.pi * df_dev["dayofweek"] / 7)

        df_dev = df_dev.replace({pd.NA: np.nan})
        return df_dev

    df_dev = clean_data(df_dev)
    df_eval = clean_data(df_eval)
    
    X = df_dev.drop(columns=["label"])
    y = df_dev["label"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    def solve_duplicates(df, feature_cols, label_col):
            df['label_freq'] = df.groupby(feature_cols + [label_col])[label_col].transform('count')
            df_sorted = df.sort_values(by='label_freq', ascending=False, kind='stable')
            result = df_sorted.drop_duplicates(subset=feature_cols, keep='first')
            return result.drop(columns=['label_freq'])
    features = ['source', 'title', 'article']
    X_y_train = pd.concat([X_train, y_train], axis=1)
    X_y_train = solve_duplicates(X_y_train, features, 'label')
    X_train = X_y_train.drop(columns=['label'])
    y_train = X_y_train['label']

    source_counts = X_train['source'].value_counts()
    min_freq = 5
    rare_sources = source_counts.loc[source_counts <= min_freq].index
    frequent_sources = source_counts.loc[source_counts > min_freq].index
    X_train["source_grouped"] = X_train.loc[:, "source"].replace(rare_sources, "OTHER")
    X_test["source_grouped"] = X_test["source"].apply(lambda x: x if x in frequent_sources else "OTHER")
    df_eval["source_grouped"] = df_eval["source"].apply(lambda x: x if x in frequent_sources else "OTHER")

    scaler = StandardScaler()
    sin_cos_cols = ["month_sin", "month_cos", "dow_sin", "dow_cos"]
    X_train[sin_cos_cols] = scaler.fit_transform(X_train[sin_cos_cols])
    X_test[sin_cos_cols] = scaler.transform(X_test[sin_cos_cols])
    df_eval[sin_cos_cols] = scaler.transform(df_eval[sin_cos_cols])

    scaler_len = StandardScaler()
    X_train['article_length'] = scaler_len.fit_transform(X_train[['article_length']])
    X_test['article_length'] = scaler_len.transform(X_test[['article_length']])
    df_eval['article_length'] = scaler_len.fit_transform(df_eval[['article_length']])

    features_to_keep = [
        "text",
        "first_url_tokens",
        "page_rank",
        "source_grouped",
        "year",
        "month_sin",
        "month_cos", 
        "dow_sin", 
        "dow_cos", 
        "article_length"
    ]

    X_train_final = X_train[features_to_keep]
    X_test_final = X_test[features_to_keep]

    tfidf = TfidfVectorizer(
        max_features=100_000,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.95, 
        sublinear_tf=True,
        stop_words="english"
    )

    tfidf2 = TfidfVectorizer(
        max_features=20_000,
        min_df=5,
        max_df=0.95, 
        sublinear_tf=True,
        stop_words="english"
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", tfidf, "text"),
            ("first_url_tokens", tfidf2, "first_url_tokens"),
            ("num", "passthrough", [
                "month_sin",
                "month_cos", 
                "dow_sin", 
                "dow_cos",
                "article_length",
            ]), 
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("ohe1", OneHotEncoder(handle_unknown="ignore"))
            ]), ["source_grouped"]), 
            ("cat_rk", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value=-1)),
            ("ohe2", OneHotEncoder(handle_unknown="ignore"))
            ]), ["page_rank"]),
            ("cat_year", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value=-1)),
            ("ohe3", OneHotEncoder(handle_unknown="ignore"))
            ]), ["year"])
        ]
    )

    best_model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "clf",
                SGDClassifier(
                    max_iter=1000,
                    alpha = 1e-5,
                    loss = "log_loss",
                    n_jobs=-1,
                    penalty = "l2",
                    class_weight="balanced",
                    tol = 1e-5,
                    random_state=42,
                ),
            ),
        ]
    )
    
    best_model.fit(X_train_final, y_train)
    y_pred = best_model.predict(X_test_final)

    print(classification_report(y_test, y_pred))

    df_eval_final = df_eval[features_to_keep]

    y_pred_eval = best_model.predict(df_eval_final)
    result = pd.DataFrame(y_pred_eval, columns=['Predicted'])
    result.index.name = 'Id'
    result.to_csv('submission.csv')
    print(result)

if __name__ == '__main__': 
    main()