import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import shap
import warnings

warnings.filterwarnings("ignore")

# Load dataset
try:
    data = pd.read_csv("telco_churn.csv")
except FileNotFoundError:
    print("CSV file not found.")
    exit()

# Clean data
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
data["TotalCharges"].fillna(data["TotalCharges"].mean(), inplace=True)
data.drop("customerID", axis=1, inplace=True)
data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

X = data.drop("Churn", axis=1)
y = data["Churn"]

# Preprocessing
categorical_cols = X.select_dtypes("object").columns
numeric_cols = X.select_dtypes(["int64", "float64"]).columns

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Define models
models = {
    "Logistic Regression": LogisticRegression(solver="liblinear", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=5, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
}

smote = SMOTE(random_state=42)
trained_models = {}
metrics_list = []

for name, clf in models.items():
    pipe = ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", smote),
        ("classifier", clf)
    ])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "Confusion Matrix": confusion_matrix(y_test, y_pred).tolist()
    }

    trained_models[name] = pipe
    metrics_list.append(metrics)
    print(f"{name} ROC-AUC: {metrics['ROC-AUC']:.4f}")

metrics_df = pd.DataFrame(metrics_list).set_index("Model")

# Save metrics
metrics_df.to_csv("model_metrics.csv")
print("Metrics saved to 'model_metrics.csv'.")

# SHAP for best model
best_name = metrics_df["ROC-AUC"].idxmax()
best_model = trained_models[best_name]

preprocessor.fit(X_train)
num_features = list(preprocessor.transformers_[0][2])
cat_features = list(preprocessor.transformers_[1][1].get_feature_names_out(categorical_cols))
features = num_features + cat_features

X_test_transformed = preprocessor.transform(X_test)

if best_name in ["Random Forest", "Gradient Boosting"]:
    explainer = shap.TreeExplainer(best_model["classifier"])
    shap_values = explainer.shap_values(X_test_transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
else:
    explainer = shap.LinearExplainer(best_model["classifier"], X_test_transformed)
    shap_values = explainer.shap_values(X_test_transformed)

shap.summary_plot(shap_values, X_test_transformed, feature_names=features, show=False)
plt.savefig("shap_feature_importance.png")
plt.close()
print("SHAP plot saved.")

# ROC curve
plt.figure(figsize=(8,6))
for name, model in trained_models.items():
    y_prob = model.predict_proba(X_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("roc_curve.png")
plt.close()
print("ROC curve saved.")
