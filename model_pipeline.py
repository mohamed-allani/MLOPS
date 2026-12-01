"""Modular ML pipeline for customer churn prediction."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """Load the CSV, preprocess it, and return X_train, X_test, y_train, y_test."""
    df = pd.read_csv(csv_path)

    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = df.drop(columns=["Surname", "Geography"])

    x = df.drop(columns=["Exited", "RowNumber", "CustomerId"])
    y = df["Exited"]

    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Train a RandomForestClassifier and return the fitted model."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Print the metrics and return the accuracy (in %)."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy score:", accuracy * 100)
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    return accuracy


def save_model(model, path="classifier.joblib"):
    """Save the trained model to disk with joblib."""
    joblib.dump(model, path)
    print(f"Model saved to {path}")


def load_model(path="classifier.joblib"):
    """Load a saved model from disk."""
    return joblib.load(path)
