"""Synthetic fixture: a training loop that never sets a random seed."""
import numpy as np
from sklearn.linear_model import Ridge


def train_baseline(X_train, y_train):
    model = Ridge(alpha=1.0)
    for epoch in range(10):
        model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    return float(np.sqrt(np.mean((pred - y_test) ** 2)))
