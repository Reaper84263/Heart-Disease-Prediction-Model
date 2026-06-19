"""
Heart Disease Prediction Model
================================
Dataset: UCI Heart Disease (Cleveland), 13 clinical features -> binary target
  0 = no heart disease, 1 = heart disease present

Models: Logistic Regression (interpretable coefficients/odds ratios)
        Decision Tree (interpretable rules)
Both are easy to explain to a non-technical audience, per request.

Run: python3 heart_disease_model.py
Requires: pandas, numpy, scikit-learn, matplotlib, seaborn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    confusion_matrix, RocCurveDisplay
)

RANDOM_STATE = 42


# 1. LOAD DATA

df = pd.read_csv("heart.csv")

# Friendly column descriptions (for reference / printing)
FEATURE_DESCRIPTIONS = {
    "age": "Age in years",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (1-4; 4 = asymptomatic)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = true)",
    "restecg": "Resting ECG result (0-2)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1 = yes)",
    "oldpeak": "ST depression induced by exercise",
    "slope": "Slope of peak exercise ST segment (1-3)",
    "ca": "Number of major vessels colored by fluoroscopy (0-3)",
    "thal": "Thalassemia result (3=normal,6=fixed defect,7=reversible defect)",
}

print("=" * 70)
print("HEART DISEASE PREDICTION MODEL")
print("=" * 70)
print(f"\nDataset: {df.shape[0]} patients, {df.shape[1]-1} features")
print(f"Heart disease present: {df['target'].sum()} ({df['target'].mean()*100:.1f}%)")
print(f"Heart disease absent:  {(df['target']==0).sum()} ({(df['target']==0).mean()*100:.1f}%)")


# 2. TRAIN / TEST SPLIT

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Scale features (important for logistic regression coefficients to be comparable)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 3. MODEL 1: LOGISTIC REGRESSION 

print("\n" + "=" * 70)
print("MODEL 1: LOGISTIC REGRESSION")
print("=" * 70)

logreg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
logreg.fit(X_train_scaled, y_train)

y_pred_lr = logreg.predict(X_test_scaled)
y_prob_lr = logreg.predict_proba(X_test_scaled)[:, 1]

acc_lr = accuracy_score(y_test, y_pred_lr)
auc_lr = roc_auc_score(y_test, y_prob_lr)
cv_scores_lr = cross_val_score(logreg, scaler.fit_transform(X), y, cv=5, scoring="accuracy")

print(f"Test accuracy: {acc_lr:.3f}")
print(f"Test ROC-AUC:  {auc_lr:.3f}")
print(f"5-fold CV accuracy: {cv_scores_lr.mean():.3f} (+/- {cv_scores_lr.std():.3f})")
print("\nClassification report:")
print(classification_report(y_test, y_pred_lr, target_names=["No Disease", "Disease"]))

# Odds ratios -- the cleanest way to interpret logistic regression
coef_df = pd.DataFrame({
    "feature": X.columns,
    "coefficient": logreg.coef_[0],
    "odds_ratio": np.exp(logreg.coef_[0]),
}).sort_values("odds_ratio", ascending=False)

print("\nFEATURE IMPORTANCE (Odds Ratios)")
print("-" * 70)
print("Odds ratio > 1 -> increases disease risk; < 1 -> decreases risk")
print("(based on a 1 std-deviation increase in the feature)\n")
for _, row in coef_df.iterrows():
    direction = "increases" if row["odds_ratio"] > 1 else "decreases"
    print(f"  {row['feature']:10s} odds_ratio={row['odds_ratio']:.2f}  "
          f"({direction} risk) - {FEATURE_DESCRIPTIONS.get(row['feature'], '')}")


# 4. MODEL 2: DECISION TREE 

print("\n" + "=" * 70)
print("MODEL 2: DECISION TREE (depth-limited for interpretability)")
print("=" * 70)

tree = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE, min_samples_leaf=8)
tree.fit(X_train, y_train)

y_pred_tree = tree.predict(X_test)
y_prob_tree = tree.predict_proba(X_test)[:, 1]

acc_tree = accuracy_score(y_test, y_pred_tree)
auc_tree = roc_auc_score(y_test, y_prob_tree)
cv_scores_tree = cross_val_score(tree, X, y, cv=5, scoring="accuracy")

print(f"Test accuracy: {acc_tree:.3f}")
print(f"Test ROC-AUC:  {auc_tree:.3f}")
print(f"5-fold CV accuracy: {cv_scores_tree.mean():.3f} (+/- {cv_scores_tree.std():.3f})")

tree_importance = pd.DataFrame({
    "feature": X.columns,
    "importance": tree.feature_importances_
}).sort_values("importance", ascending=False)
print("\nTop features used by the tree:")
for _, row in tree_importance[tree_importance["importance"] > 0].iterrows():
    print(f"  {row['feature']:10s} importance={row['importance']:.3f}")


# 5. VISUALIZATIONS

sns.set_style("whitegrid")

# 5a. Odds ratio bar chart
fig, ax = plt.subplots(figsize=(9, 6))
colors = ["#d62728" if v > 1 else "#1f77b4" for v in coef_df["odds_ratio"]]
ax.barh(coef_df["feature"], coef_df["odds_ratio"], color=colors)
ax.axvline(1, color="black", linestyle="--", linewidth=1)
ax.set_xlabel("Odds Ratio (>1 = raises risk, <1 = lowers risk)")
ax.set_title("What Drives Heart Disease Risk? (Logistic Regression Odds Ratios)")
plt.tight_layout()
plt.savefig("odds_ratios.png", dpi=150)
plt.close()

# 5b. Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, pred) in zip(axes, [("Logistic Regression", y_pred_lr), ("Decision Tree", y_pred_tree)]):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Disease", "Disease"], yticklabels=["No Disease", "Disease"])
    ax.set_title(f"{name}\nAccuracy: {accuracy_score(y_test, pred):.3f}")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.close()

# 5c. ROC curves
fig, ax = plt.subplots(figsize=(7, 6))
RocCurveDisplay.from_predictions(y_test, y_prob_lr, name="Logistic Regression", ax=ax)
RocCurveDisplay.from_predictions(y_test, y_prob_tree, name="Decision Tree", ax=ax)
ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random guess")
ax.set_title("ROC Curves")
ax.legend()
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150)
plt.close()

# 5d. Decision tree diagram
fig, ax = plt.subplots(figsize=(20, 10))
plot_tree(tree, feature_names=X.columns, class_names=["No Disease", "Disease"],
          filled=True, rounded=True, fontsize=9, ax=ax)
plt.title("Decision Tree: How Predictions Are Made")
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=150)
plt.close()

print("\nSaved charts: odds_ratios.png, confusion_matrices.png, roc_curves.png, decision_tree.png")


# 6. PREDICT ON A NEW PATIENT (example)

print("\n" + "=" * 70)
print("EXAMPLE: PREDICTING FOR A NEW PATIENT")
print("=" * 70)

new_patient = pd.DataFrame([{
    "age": 58, "sex": 1, "cp": 4, "trestbps": 150, "chol": 283,
    "fbs": 1, "restecg": 0, "thalach": 124, "exang": 1,
    "oldpeak": 2.0, "slope": 2, "ca": 1, "thal": 7
}])

new_patient_scaled = scaler.transform(new_patient)
prob = logreg.predict_proba(new_patient_scaled)[0, 1]
pred = logreg.predict(new_patient_scaled)[0]

print(f"Patient profile: {new_patient.iloc[0].to_dict()}")
print(f"\nPredicted probability of heart disease: {prob*100:.1f}%")
print(f"Prediction: {'HEART DISEASE LIKELY' if pred == 1 else 'NO HEART DISEASE LIKELY'}")

print("\n" + "=" * 70)
print("DONE. Edit the 'new_patient' dict above to test other patients.")
print("=" * 70)
