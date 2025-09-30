import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import numpy as np
import os
import sys

# Import the necessary preprocessing function from the local module
from src.preprocessing import normalize_text


def train(data_path: str):
    """
    Loads data, trains a Logistic Regression model with TfidfVectorizer, 
    evaluates it, and saves the model artifacts.

    Args:
        data_path: Path to the CSV file containing 'title' and 'category' columns.
    """
    print(f"[INFO] Starting training process with data from: {data_path}")
    
    # Load dataset
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"[ERROR] Data file not found at {data_path}")
        sys.exit(1)

    if "title" not in df.columns or "category" not in df.columns:
        raise ValueError("CSV must contain 'title' and 'category' columns")

    # --- Preprocessing ---
    # Apply text normalization to the titles
    X = df["title"].apply(normalize_text).values
    y = df["category"].values

    n_classes = len(np.unique(y))
    print(f"[INFO] Found {n_classes} unique categories (classes).")

    # --- Split Configuration ---
    # Ensure test size is large enough to contain at least one instance of every class (for stratification)
    test_size = 0.15
    min_test_size = n_classes / len(y)
    
    if test_size < min_test_size:
        # Adjust test size if it's too small for stratified sampling
        test_size = min_test_size
        print(f"[INFO] Adjusted test_size to {test_size:.4f} to ensure adequate sample for stratification.")

    # Split dataset (stratify=y ensures balanced class representation in splits)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )

    print(f"[INFO] Training samples: {len(X_train)}, Validation samples: {len(X_val)}")

    # --- Vectorization (Feature Extraction) ---
    vectorizer = TfidfVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    print(f"[INFO] Vectorization complete. Feature count: {X_train_vec.shape[1]}")

    # --- Model Training ---
    model = LogisticRegression(max_iter=200, solver='lbfgs', multi_class='auto', n_jobs=-1)
    print("[INFO] Training Logistic Regression model...")
    model.fit(X_train_vec, y_train)

    # --- Evaluation ---
    y_pred = model.predict(X_val_vec)
    acc = accuracy_score(y_val, y_pred)
    print(f"[INFO] Validation Accuracy: {acc:.4f}")

    # --- Save Artifacts ---
    # Create the models directory if it doesn't exist
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    # Save the fitted vectorizer and the trained model
    joblib.dump(vectorizer, os.path.join(models_dir, "vectorizer.pkl"))
    joblib.dump(model, os.path.join(models_dir, "model.pkl"))

    print(f"[INFO] Model and vectorizer saved to '{models_dir}/' directory. Ready for API consumption.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m src.train_baseline <data_path>")
        sys.exit(1)

    data_path = sys.argv[1]
    train(data_path)
    print("[INFO] Training complete.")
    