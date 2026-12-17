"""Synthetic clean training script used as a negative-control fixture."""
import argparse
import random

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SEEDS = [0, 1, 2]
WINDOW = 20
STRIDE = 1
GAP = WINDOW


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def build_windows(values, window, stride):
    return [values[i:i + window] for i in range(0, len(values) - window + 1, stride)]


def train_model(X_train, y_train, X_val, y_val, seed):
    set_seed(seed)
    return {"seed": seed}


def evaluate(model, X_test, y_test):
    return float(np.mean(np.abs(X_test - y_test)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    target_col = "rul"
    feature_cols = ["voltage", "current", "temperature"]
    X = df[feature_cols]
    y = df[target_col]

    n = len(df)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train + GAP:n_train + GAP + n_val]
    test_df = df.iloc[n_train + n_val + 2 * GAP:]

    for seed in SEEDS:
        set_seed(seed)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[feature_cols])
        X_val = scaler.transform(val_df[feature_cols])
        X_test = scaler.transform(test_df[feature_cols])
        y_train = train_df[target_col].to_numpy()
        y_val = val_df[target_col].to_numpy()
        y_test = test_df[target_col].to_numpy()
        model = train_model(X_train, y_train, X_val, y_val, seed)
        score = evaluate(model, X_test, y_test)
        print(f"seed={seed} score={score:.4f}")


if __name__ == "__main__":
    main()
