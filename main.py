import os
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Settings

RANDOM_STATE = 42
TEST_SIZE = 0.20
CORRELATION_LIMIT = 0.95

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def save_figure(filename):
    """Save the current figure in the results folder, then show it."""
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150)
    plt.show()
    plt.close()

# 2. Data loading

def load_data():
    """Load the dataset. Target: 1 = malignant (cancer), 0 = benign."""
    raw = load_breast_cancer()
    data = pd.DataFrame(raw.data, columns=raw.feature_names)
    # scikit-learn uses 0 = malignant. We flip it so that precision and
    # recall measure how well cancer cases are detected.
    data["target"] = 1 - raw.target
    data.to_csv(os.path.join(DATASET_DIR, "breast_cancer.csv"), index=False)
    return data

# 3. Data exploration and cleaning

def explore_and_clean(data):
    print("\n--- DATA EXPLORATION ---")
    print("Shape: {} rows, {} columns".format(data.shape[0], data.shape[1]))
    print(data.head())
    print(data.describe().T[["mean", "std", "min", "max"]])

    missing = int(data.isnull().sum().sum())
    duplicates = int(data.duplicated().sum())
    print("Missing values: {}".format(missing))
    print("Duplicate rows: {}".format(duplicates))

    data = data.drop_duplicates()
    # This dataset has no missing values. The line below protects the program
    # if you replace it with another numeric dataset.
    data = data.fillna(data.median())
    return data

# 4. Graphs about the dataset

def plot_dataset(data):
    counts = data["target"].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    plt.bar(["Benign (0)", "Malignant (1)"], counts.values,
            color=["seagreen", "indianred"])
    for position, value in enumerate(counts.values):
        plt.text(position, value + 4, str(value), ha="center")
    plt.title("Dataset Class Distribution")
    plt.xlabel("Diagnosis")
    plt.ylabel("Number of samples")
    plt.ylim(0, counts.max() * 1.12)
    save_figure("dataset_distribution.png")

    plt.figure(figsize=(16, 13))
    sns.heatmap(data.corr(), cmap="coolwarm", vmin=-1, vmax=1, square=True,
                cbar_kws={"label": "Correlation"})
    plt.title("Feature Correlation Heatmap")
    save_figure("correlation_heatmap.png")

# 5. Split and feature selection

def split_and_select(data):
    features = data.drop("target", axis=1)
    target = data["target"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE, stratify=target,
        random_state=RANDOM_STATE)

    # Remove one feature from each highly correlated pair. Only training data
    # is used, so no information from the test set leaks into the model.
    corr = x_train.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    dropped = [column for column in upper.columns
               if (upper[column] > CORRELATION_LIMIT).any()]

    print("\n--- FEATURE SELECTION ---")
    print("Removed {} features: {}".format(len(dropped), ", ".join(dropped)))
    x_train = x_train.drop(dropped, axis=1)
    x_test = x_test.drop(dropped, axis=1)
    print("Features used: {}".format(x_train.shape[1]))
    print("Training samples: {}, testing samples: {}".format(
        len(x_train), len(x_test)))
    return x_train, x_test, y_train, y_test

# 6. Models

def build_models():
    # Only Logistic Regression needs feature scaling. The Pipeline learns the
    # scaling from training data only.
    return [
        ("Logistic Regression", Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(solver="lbfgs", max_iter=5000,
                                         random_state=RANDOM_STATE))])),
        ("Decision Tree", DecisionTreeClassifier(
            max_depth=4, random_state=RANDOM_STATE)),
        ("Random Forest", RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE))
    ]

# 7. Training and evaluation

def train_and_evaluate(x_train, x_test, y_train, y_test):
    folds = StratifiedKFold(n_splits=5, shuffle=True,
                            random_state=RANDOM_STATE)
    rows = []
    outputs = []
    for name, model in build_models():
        cv_f1 = cross_val_score(model, x_train, y_train, cv=folds,
                                scoring="f1").mean()
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        probability = model.predict_proba(x_test)[:, 1]

        rows.append({
            "Model": name,
            "CV F1": cv_f1,
            "Accuracy": accuracy_score(y_test, predicted),
            "Precision": precision_score(y_test, predicted),
            "Recall": recall_score(y_test, predicted),
            "F1 Score": f1_score(y_test, predicted),
            "ROC-AUC": roc_auc_score(y_test, probability)
        })
        outputs.append((name, model, confusion_matrix(y_test, predicted),
                        probability))

    columns = ["Model", "CV F1", "Accuracy", "Precision", "Recall",
               "F1 Score", "ROC-AUC"]
    return pd.DataFrame(rows)[columns], outputs

# 8. Result graphs

def plot_confusion_matrices(outputs):
    figure, axes = plt.subplots(1, len(outputs), figsize=(15, 4.5))
    labels = ["Benign", "Malignant"]
    for axis, (name, _, matrix, _) in zip(axes, outputs):
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, annot_kws={"size": 16},
                    xticklabels=labels, yticklabels=labels, ax=axis)
        # Fix for some matplotlib versions that cut the top and bottom rows
        axis.set_ylim(len(labels), 0)
        axis.set_title(name)
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("Actual label")
    save_figure("confusion_matrix.png")


def plot_model_comparison(table):
    positions = np.arange(len(table))
    plt.figure(figsize=(8, 5))
    plt.bar(positions, table["Accuracy"], color="steelblue", label="Accuracy")
    for position, value in enumerate(table["Accuracy"]):
        plt.text(position, value + 0.01, "{:.2%}".format(value), ha="center")
    plt.xticks(positions, table["Model"])
    plt.ylim(0, 1.15)
    plt.title("Model Accuracy Comparison (Test Set)")
    plt.xlabel("Model")
    plt.ylabel("Accuracy")
    plt.legend(loc="upper right")
    save_figure("model_comparison.png")


def plot_roc_curves(y_test, outputs):
    plt.figure(figsize=(7, 6))
    for name, _, _, probability in outputs:
        false_rate, true_rate, _ = roc_curve(y_test, probability)
        auc = roc_auc_score(y_test, probability)
        plt.plot(false_rate, true_rate, linewidth=2,
                 label="{} (AUC = {:.4f})".format(name, auc))
    plt.plot([0, 1], [0, 1], "k--", label="Random guess (AUC = 0.5)")
    plt.title("ROC Curve Comparison")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    save_figure("roc_curve.png")

# 9. Main program

def main():
    for folder in (DATASET_DIR, MODELS_DIR, RESULTS_DIR):
        if not os.path.isdir(folder):
            os.makedirs(folder)
    sns.set_style("white")

    data = explore_and_clean(load_data())
    plot_dataset(data)
    x_train, x_test, y_train, y_test = split_and_select(data)
    table, outputs = train_and_evaluate(x_train, x_test, y_train, y_test)

    print("\n--- MODEL COMPARISON ---")
    print(table.to_string(index=False, float_format="{:.4f}".format))
    table.to_csv(os.path.join(RESULTS_DIR, "metrics.csv"), index=False)

    print("\nConfusion matrices [[TN, FP], [FN, TP]]:")
    for name, _, matrix, _ in outputs:
        print("{}: {}".format(name, matrix.tolist()))

    plot_confusion_matrices(outputs)
    plot_model_comparison(table)
    plot_roc_curves(y_test, outputs)

    # The model is chosen by cross-validation on the training data, so the
    # test set remains a fair final check.
    best_index = table["CV F1"].values.argmax()
    best_name, best_model = outputs[best_index][0], outputs[best_index][1]
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    print("\nBest model: {}".format(best_name))
    print("All graphs saved in: {}".format(RESULTS_DIR))


if __name__ == "__main__":
    try:
        main()
    except (IOError, OSError) as error:
        print("File error: {}".format(error))
        sys.exit(1)
    except ValueError as error:
        print("Data error: {}".format(error))
        sys.exit(1)
