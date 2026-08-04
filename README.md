# Telco Customer Churn Prediction

Predicting customer churn on the Telco Customer Churn dataset, comparing three classifiers
and explaining the best one with SHAP.

The pipeline handles the class imbalance (~26% churn) with SMOTE applied inside a
cross-validation-safe `imblearn` pipeline, so oversampling never leaks into the test set.

## Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7374 | 0.5034 | 0.7941 | 0.6162 | 0.8399 |
| Random Forest | 0.7672 | 0.5487 | 0.6925 | 0.6123 | 0.8362 |
| **Gradient Boosting** | **0.7743** | **0.5617** | 0.6818 | 0.6159 | **0.8401** |

Gradient Boosting has the best ROC-AUC and accuracy. Logistic Regression trades a lot of
precision for the highest recall (0.79) — worth considering if the cost of missing a churner
outweighs the cost of a wasted retention offer.

![ROC Curve](roc_curve.png)

![SHAP Feature Importance](shap_feature_importance.png)

## Dataset

`telco_churn.csv` — 7,043 customers, 21 columns (demographics, subscribed services,
account/billing details, and the `Churn` target).

Preprocessing:
- `TotalCharges` coerced to numeric; blanks (new customers with zero tenure) filled with the mean
- `customerID` dropped
- `Churn` mapped to 1/0
- Numeric features standardized, categorical features one-hot encoded

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python churn_prediction.py
```

Writes `model_metrics.csv`, `shap_feature_importance.png`, and `roc_curve.png` to the
working directory. Runs are deterministic (`random_state=42` throughout).

## Project structure

```
churn_prediction.py            # Full pipeline: load, train, evaluate, explain
telco_churn.csv                # Input dataset
model_metrics.csv              # Generated: per-model metrics
roc_curve.png                  # Generated: ROC curves for all three models
shap_feature_importance.png    # Generated: SHAP summary for the best model
requirements.txt
```

## License

MIT — see [LICENSE](LICENSE).
