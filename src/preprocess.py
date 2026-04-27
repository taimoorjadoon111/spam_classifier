
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV and print basic info."""
    df = pd.read_csv("C:\\Users\\Laptop\\Downloads\\archive (1).zip")
    print(f"[preprocess] Dataset loaded  →  {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def check_missing(df: pd.DataFrame) -> None:
    
    missing = df.isnull().sum().sum()
    if missing == 0:
        print("[preprocess] No missing values found ✓")
    else:
        missing_cols = df.isnull().sum()
        missing_cols = missing_cols[missing_cols > 0]
        print(f"[preprocess] WARNING — {missing} missing values found:")
        print(missing_cols)
        raise ValueError("Dataset contains missing values. Clean the data before training.")


def split_features_target(df: pd.DataFrame, target_col: str = "spam"):
    """Separate features (X) from the target label (y)."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    print(f"[preprocess] Features : {X.shape[1]} columns")
    print(f"[preprocess] Target   : '{target_col}'  |  "
          f"Ham={int((y==0).sum())}  Spam={int((y==1).sum())}")
    return X, y


def split_train_test(X, y, test_size: float = 0.2, random_state: int = 42):
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"[preprocess] Train samples : {len(X_train)}")
    print(f"[preprocess] Test  samples : {len(X_test)}")
    return X_train, X_test, y_train, y_test


def normalize(X_train, X_test):
   
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    print("[preprocess] Features normalized with StandardScaler ✓")
    return X_train_scaled, X_test_scaled, scaler


def run_preprocessing(filepath: str):
    
    df = load_data(filepath)
    check_missing(df)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    X_train_scaled, X_test_scaled, scaler = normalize(X_train, X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler