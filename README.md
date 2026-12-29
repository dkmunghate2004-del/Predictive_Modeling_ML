# Predictive Modeling Using Machine Learning

## Project Overview
A supervised learning project that predicts whether a breast tumour is **malignant** or **benign**,
comparing Logistic Regression, Decision Tree and Random Forest classifiers.

## Problem Statement
Given 30 measurements computed from a digitised image of a breast mass, classify the mass as
malignant or benign, and find which algorithm does this best.

## Objectives
- Explore, clean and preprocess the data
- Train and test three supervised learning models
- Evaluate them with standard classification metrics
- Visualise the data and the results

## Technologies Used
Python 3.5, Spyder, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn, joblib

## Dataset Description
Breast Cancer Wisconsin (Diagnostic), included in scikit-learn: 569 samples, 30 numeric features,
357 benign and 212 malignant. See `dataset/README.md`.

## Algorithms Implemented
1. Logistic Regression (with feature scaling)
2. Decision Tree Classifier (maximum depth 4)
3. Random Forest Classifier (200 trees)

## Installation Instructions
Python 3.5 is no longer maintained, so use a separate environment (Anaconda Prompt):

```
conda create -n ml35 python=3.5
conda activate ml35
pip install -r requirements.txt
```

## How to Run in Spyder
**Option A: Spyder inside the environment**
```
conda install spyder=3
spyder
```
**Option B: if Spyder does not install for Python 3.5 on your system**, install
Anaconda 4.2.0 (ships Python 3.5 with Spyder) from the Anaconda archive, then run
`pip install -r requirements.txt` in its Anaconda Prompt and open Spyder.

Then:
1. Open `main.py`.
2. Press **F5**.
3. In the console, check that `import sys; print(sys.version)` shows 3.5.

Command line alternative: `python main.py`

## Expected Output
- Data summary, selected features and a model comparison table in the console
- `results/`: `dataset_distribution.png`, `correlation_heatmap.png`, `confusion_matrix.png`,
  `model_comparison.png`, `roc_curve.png`, `metrics.csv`
- `models/best_model.pkl`

## Results and Conclusion
Test set of 114 samples; precision, recall and F1 refer to the malignant class.

| Model | CV F1 | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9574 | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9954 |
| Decision Tree | 0.9073 | 0.9386 | 0.9730 | 0.8571 | 0.9114 | 0.9425 |
| Random Forest | 0.9452 | 0.9474 | 0.9737 | 0.8810 | 0.9250 | 0.9940 |

**Logistic Regression** performed best, both in cross-validation and on the test set.
This is an academic project and must not be used for medical diagnosis.

![Model comparison](results/model_comparison.png)
![ROC curves](results/roc_curve.png)
![Confusion matrices](results/confusion_matrix.png)
