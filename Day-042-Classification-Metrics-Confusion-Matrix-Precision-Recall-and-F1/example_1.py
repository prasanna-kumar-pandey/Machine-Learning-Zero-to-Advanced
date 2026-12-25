# Day 042 · Classification Metrics: Confusion Matrix, Precision, Recall and F1 — Building the confusion matrix and metrics by hand
# Run: python example_1.py

import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0])
y_pred = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0])
TP = ((y_pred == 1) & (y_true == 1)).sum(); FP = ((y_pred == 1) & (y_true == 0)).sum()
FN = ((y_pred == 0) & (y_true == 1)).sum(); TN = ((y_pred == 0) & (y_true == 0)).sum()
P, R = TP / (TP + FP), TP / (TP + FN)
print(f"TP={TP} FP={FP} FN={FN} TN={TN}")
print(f"precision={P:.3f} recall={R:.3f} F1={2 * P * R / (P + R):.3f} accuracy={(TP + TN) / len(y_true):.3f}")
print("sklearn:", *(round(float(f(y_true, y_pred)), 3) for f in [precision_score, recall_score, f1_score, accuracy_score]))
print(confusion_matrix(y_true, y_pred))
