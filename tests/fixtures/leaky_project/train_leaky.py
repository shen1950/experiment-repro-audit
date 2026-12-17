"""Synthetic leaky training script used only as a scanner test fixture."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

WINDOW = 24
STRIDE = 1
EPOCHS = 50


def build_windows(series, window=WINDOW, stride=STRIDE):
    return [series[i:i + window] for i in range(0, len(series) - window + 1, stride)]


def fit_one_epoch(X_train, y_train):
    return {"coef": float(np.mean(X_train))}


def evaluate(model, X_test, y_test):
    return float(np.mean(np.abs(y_test - model["coef"])))


def main():
    np.random.seed(42)
    df = pd.read_csv("battery.csv")
    target_col = "rul"
    feature_cols = ["voltage", "current", "rul_next"]
    X_raw = df[feature_cols].to_numpy()
    y_raw = df[target_col].to_numpy()

    # 错误示例 1：在全量数据上标准化，之后才划分
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # 错误示例 2：先对全序列造滑动窗口，再按窗口序号划分
    windows = build_windows(X_scaled, WINDOW, STRIDE)
    labels = build_windows(y_raw, WINDOW, STRIDE)
    X_train, X_test, y_train, y_test = train_test_split(
        np.array(windows), np.array(labels), test_size=0.2, random_state=42
    )

    # 错误示例 3：用测试集指标挑 epoch
    best_rmse = float("inf")
    best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
        model = fit_one_epoch(X_train, y_train)
        test_rmse = evaluate(model, X_test, y_test)
        if test_rmse < best_rmse:
            best_rmse = test_rmse
            best_epoch = epoch
    print("selected epoch", best_epoch, best_rmse)


if __name__ == "__main__":
    main()
