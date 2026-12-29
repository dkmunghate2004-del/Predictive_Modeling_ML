# Project Report: Predictive Modeling Using Machine Learning

## 1. Introduction
Machine learning lets a computer learn patterns from examples instead of following hand-written
rules. In **supervised learning**, each example has a known answer (label), and the model learns to
predict that label for new data. This project applies supervised classification to the diagnosis of
breast tumours, using measurements taken from images of cell nuclei. Three algorithms are trained on
the same data and compared, showing the full workflow from data loading to evaluation.

## 2. Problem Statement
Build a model that classifies a breast mass as malignant or benign from 30 numeric features.
A missed malignant case (false negative) is more serious than a false alarm, so recall is examined
alongside accuracy.

## 3. Objectives
1. Load, explore and clean the dataset.
2. Select useful features and preprocess the data.
3. Train Logistic Regression, Decision Tree and Random Forest models.
4. Evaluate them using accuracy, precision, recall, F1, confusion matrix, ROC curve and ROC-AUC.
5. Present the results graphically and identify the best model.

## 4. Existing System
Diagnosis relies on a specialist examining a sample of cells under a microscope. It depends on the
examiner's experience, takes time, and borderline cases can be judged differently by different people.

## 5. Proposed System
A program that takes the measured features of a sample and predicts its class with a probability.
It is intended as a decision-support aid, not a replacement for a doctor. It gives repeatable
results, runs in seconds and compares several algorithms before choosing one.

## 6. System Architecture
```
Dataset (scikit-learn)
        |
Exploration and cleaning ---> Distribution graph, heatmap
        |
Stratified split (80% train / 20% test)
        |
Feature selection (fitted on training data)
        |
   +----+---------------------+---------------------+
   |                          |                     |
Scaling + Logistic       Decision Tree        Random Forest
Regression
   +----+---------------------+---------------------+
        |
Cross-validation and test evaluation
        |
Confusion matrices, ROC curves, accuracy chart, saved best model
```

## 7. Dataset Description
The Breast Cancer Wisconsin (Diagnostic) dataset has 569 samples: 357 benign (62.7%) and 212
malignant (37.3%). Ten properties are measured for each cell nucleus: radius, texture, perimeter,
area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension. Each is
summarised as its mean, standard error and worst value, giving 30 features. There are no missing
values or duplicate rows. The target is encoded as 1 for malignant and 0 for benign.

![Distribution](../results/dataset_distribution.png)

## 8. Methodology
1. **Loading:** the data is read into a Pandas DataFrame.
2. **Exploration:** shape, sample rows and summary statistics are printed.
3. **Cleaning:** missing values and duplicates are checked; median filling is kept as a safeguard.
4. **Splitting:** 80% training (455) and 20% testing (114), stratified, random state 42.
5. **Feature selection:** for every pair with absolute correlation above 0.95 in the training data,
   one feature is removed. Seven size-related features are dropped, leaving 23.
6. **Preprocessing:** standard scaling, z = (x - mean) / standard deviation, for Logistic Regression.
   Tree models do not need it.
7. **Validation:** 5-fold stratified cross-validation on the training data, used to choose the model.
8. **Testing:** each model is evaluated on the unseen test set.

![Heatmap](../results/correlation_heatmap.png)

## 9. Algorithms
**Logistic Regression.** Computes a weighted sum of the features and passes it through the sigmoid
function, p = 1 / (1 + e^(-z)), giving the probability of malignancy. A probability above 0.5 is
classed as malignant.

**Decision Tree.** Splits the data repeatedly on the feature and threshold that best separate the
classes, using Gini impurity (1 - sum of squared class proportions). Depth is limited to 4 to reduce
overfitting.

**Random Forest.** Trains 200 trees on random samples of the data, each considering random subsets
of features, and averages their predictions. This usually varies less than a single tree.

## 10. Implementation
The program is a single file, `main.py`, written for Python 3.5 and divided into functions:

| Function | Purpose |
|---|---|
| `load_data` | Load data, set target, save CSV |
| `explore_and_clean` | Summaries and cleaning |
| `plot_dataset` | Distribution graph and heatmap |
| `split_and_select` | Train/test split and feature selection |
| `build_models` | Define the three models |
| `train_and_evaluate` | Cross-validation, training and metrics |
| `plot_*` | Result graphs |
| `main` | Run all steps and save the best model |

Metrics, where TP, TN, FP and FN are true/false positives/negatives:
- Accuracy = (TP + TN) / total
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 x Precision x Recall / (Precision + Recall)
- ROC-AUC = area under the curve of true positive rate against false positive rate

## 11. Results and Analysis
| Model | CV F1 | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9574 | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9954 | 71 | 1 | 3 | 39 |
| Decision Tree | 0.9073 | 0.9386 | 0.9730 | 0.8571 | 0.9114 | 0.9425 | 71 | 1 | 6 | 36 |
| Random Forest | 0.9452 | 0.9474 | 0.9737 | 0.8810 | 0.9250 | 0.9940 | 71 | 1 | 5 | 37 |

Logistic Regression was best: it had the highest cross-validation F1 and missed only 3 of 42
malignant cases. Random Forest had an almost equal ROC-AUC but missed 5. The single Decision Tree
was weakest, missing 6. All models produced only one false alarm. The test set is small, so a
difference of one or two samples should not be over-interpreted.

![Confusion matrices](../results/confusion_matrix.png)
![Accuracy](../results/model_comparison.png)
![ROC](../results/roc_curve.png)

## 12. Advantages
- Fast to train and run on an ordinary computer
- Reproducible through fixed random states
- Compares multiple algorithms fairly, with no test data used in fitting
- Logistic Regression is relatively easy to explain

## 13. Limitations
- Small dataset from a single source
- Uses pre-computed features, not the images themselves
- Hyperparameters were not tuned extensively
- Not clinically validated
- Depends on Python 3.5 and old library versions that no longer receive updates

## 14. Conclusion
The project built and compared three supervised classifiers. All exceeded 93% test accuracy, and
Logistic Regression performed best with 96.49% accuracy and 0.9954 ROC-AUC, showing that a simple
model can match or beat more complex ones on well-structured data.

## 15. Future Scope
- Hyperparameter tuning with grid search
- Lowering the decision threshold (chosen on training data) to improve recall
- Testing on larger, independent datasets
- A simple web or desktop interface for entering measurements
- Moving to a supported Python version

## References
1. UCI Machine Learning Repository, Breast Cancer Wisconsin (Diagnostic) dataset.
2. Pedregosa et al., "Scikit-learn: Machine Learning in Python", JMLR 12, 2011.
3. L. Breiman, "Random Forests", Machine Learning 45, 2001.
