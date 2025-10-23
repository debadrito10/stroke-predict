# Stroke Risk Classifier (XGBoost)

**Data:** Kaggle Healthcare Stroke Dataset (split 80/20, stratified).  
**Features used:** age, gender, bmi, smoking_status, hypertension, ±avg_glucose_level, ±heart_disease (as available).  
**Target:** stroke (0/1).  
**Metric focus:** AUC, accuracy@threshold, F1(+class), recall(+).

**Training details (Grid Search)**
- Best params: `{'clf__colsample_bytree': 0.8, 'clf__learning_rate': 0.05, 'clf__max_depth': 3, 'clf__n_estimators': 200, 'clf__subsample': 0.8}`
- Classifier: `XGBClassifier(objective='binary:logistic', tree_method='hist')`
- Threshold policy: tuned post-hoc; results below shown at **t = 0.90**

**Validation (2025-10-23)**
- **AUC:** 0.8449  
- **Accuracy @ t=0.90:** 0.9530  
- **F1(+ class):** 0.1111  
- **Recall(+ class):** 0.0600  
- **Precision(+ class):** 0.7500

**Confusion Matrix (t = 0.90)**
[[971 1]
[ 47 3]]
Rows = true class (0, 1), Columns = predicted class (0, 1)

**Classification Report**
markdown

precision    recall     f1-score    support
0.9538      0.9990      0.9759      972
0.7500      0.0600      0.1111      50

accuracy 0.9530 1022
macro avg 0.8519 0.5295 0.5435 1022
weighted avg 0.9439 0.9530 0.9336 1022

---

## Intended Use
Screening/risk stratification support to flag potentially higher-risk cases for further evaluation. **Not** a diagnostic tool and must not be used as the sole basis for clinical decisions.

## Limitations
- **Class imbalance:** Positive class (~5%) leads to high accuracy at the expense of recall at high thresholds.
- **Glucose field:** `avg_glucose_level` is not a formal diabetes diagnosis; treat as a risk proxy.
- **Dataset provenance:** Kaggle dataset; may not generalize to other settings or populations without revalidation.
- **Fairness/bias:** Potential subgroup performance differences; subgroup evaluation recommended before deployment.

## Versioning
- **Version:** v0.1  
- **Commit SHA:** _fill after `git commit` (e.g., `git rev-parse --short HEAD`)_  
