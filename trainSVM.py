import os
import glob
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# Paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
MODEL_DIR = os.path.join(PROJECT_ROOT, "data", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

def load_all_csvs(data_dir: str):
    """Load and concatenate all gesture CSV files from data/raw."""
    pattern = os.path.join(data_dir, "hand_gestures_*.csv")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    dfs = []
    for f in files:
        print(f"Loading {f}")
        df = pd.read_csv(f)
        dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)
    return full_df

def main():
    # 1) Load data
    print("Loading data from:", DATA_DIR)
    df = load_all_csvs(DATA_DIR)

    # Expect first column 'gesture', rest are features
    if "gesture" not in df.columns:
        raise ValueError("CSV must have a 'gesture' column as first column.")

    labels = df["gesture"].values
    feature_cols = [c for c in df.columns if c != "gesture"]
    X = df[feature_cols].values.astype(np.float32)

    print("Total samples:", len(labels))
    print("Feature dimensionality:", X.shape[1])

    # 2) Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    print("Train size:", len(y_train), "Test size:", len(y_test))

    # 3) Build SVM pipeline (scaling + RBF kernel SVM)
    clf = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10, gamma="scale", probability=False)
    )

    # 4) Train
    print("Training SVM...")
    clf.fit(X_train, y_train)
    print("Training done.")

    # 5) Evaluate
    y_pred = clf.predict(X_test)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    # 6) Save model
    model_path = os.path.join(MODEL_DIR, "svm_gesture_model.pkl")
    joblib.dump({
        "model": clf,
        "feature_names": feature_cols,
        "classes": np.unique(labels)
    }, model_path)

    print(f"\nModel saved to: {model_path}")

if __name__ == "__main__":
    main()
