import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

np.random.seed(42)

def generate_heart_disease_data(n_samples=303):
    age = np.random.randint(29, 78, n_samples)
    sex = np.random.randint(0, 2, n_samples)
    cp = np.random.randint(0, 4, n_samples)
    trestbps = np.random.randint(94, 201, n_samples)
    chol = np.random.randint(126, 565, n_samples)
    fbs = np.random.randint(0, 2, n_samples)
    restecg = np.random.randint(0, 3, n_samples)
    thalach = np.random.randint(71, 203, n_samples)
    exang = np.random.randint(0, 2, n_samples)
    oldpeak = np.round(np.random.uniform(0, 6.2, n_samples), 1)
    slope = np.random.randint(0, 3, n_samples)
    ca = np.random.randint(0, 5, n_samples)
    thal = np.random.randint(0, 4, n_samples)

    risk_score = (
        0.03 * age + 2 * cp - 0.02 * trestbps + 0.01 * chol
        - 0.04 * thalach + 2.5 * exang + 1.5 * oldpeak + 1.2 * ca
        + np.random.normal(0, 3, n_samples)
    )
    target = (risk_score > np.median(risk_score)).astype(int)

    df = pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal, "target": target
    })
    return df

df = generate_heart_disease_data()
df.to_csv("heart.csv", index=False)

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

dt_full = DecisionTreeClassifier(random_state=42)
dt_full.fit(X_train, y_train)
dt_full_train_acc = accuracy_score(y_train, dt_full.predict(X_train))
dt_full_test_acc = accuracy_score(y_test, dt_full.predict(X_test))
print(f"Full Decision Tree - Train Accuracy: {dt_full_train_acc:.4f}, Test Accuracy: {dt_full_test_acc:.4f}")

plt.figure(figsize=(20, 10))
plot_tree(dt_full, feature_names=X.columns, class_names=["No Disease", "Disease"], filled=True, max_depth=3, fontsize=8)
plt.savefig("decision_tree_full.png", dpi=150, bbox_inches="tight")
plt.close()

depths = range(1, 15)
train_scores = []
test_scores = []
for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt.fit(X_train, y_train)
    train_scores.append(accuracy_score(y_train, dt.predict(X_train)))
    test_scores.append(accuracy_score(y_test, dt.predict(X_test)))

plt.figure(figsize=(8, 5))
plt.plot(depths, train_scores, marker="o", label="Train Accuracy")
plt.plot(depths, test_scores, marker="o", label="Test Accuracy")
plt.xlabel("Max Depth")
plt.ylabel("Accuracy")
plt.title("Overfitting Analysis: Accuracy vs Tree Depth")
plt.legend()
plt.grid(True)
plt.savefig("overfitting_analysis.png", dpi=150, bbox_inches="tight")
plt.close()

best_depth = depths[np.argmax(test_scores)]
dt_best = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
dt_best.fit(X_train, y_train)
dt_best_test_acc = accuracy_score(y_test, dt_best.predict(X_test))
print(f"Best Max Depth: {best_depth}, Test Accuracy: {dt_best_test_acc:.4f}")

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_train_acc = accuracy_score(y_train, rf.predict(X_train))
rf_test_acc = accuracy_score(y_test, rf.predict(X_test))
print(f"Random Forest - Train Accuracy: {rf_train_acc:.4f}, Test Accuracy: {rf_test_acc:.4f}")

importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature Importances:")
print(importances)

plt.figure(figsize=(8, 6))
importances.plot(kind="barh")
plt.gca().invert_yaxis()
plt.xlabel("Importance")
plt.title("Random Forest Feature Importances")
plt.tight_layout()
plt.savefig("feature_importances.png", dpi=150, bbox_inches="tight")
plt.close()

dt_cv_scores = cross_val_score(DecisionTreeClassifier(max_depth=best_depth, random_state=42), X, y, cv=5)
rf_cv_scores = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=42), X, y, cv=5)

print(f"\nDecision Tree CV Scores: {dt_cv_scores}")
print(f"Decision Tree CV Mean Accuracy: {dt_cv_scores.mean():.4f}")
print(f"Random Forest CV Scores: {rf_cv_scores}")
print(f"Random Forest CV Mean Accuracy: {rf_cv_scores.mean():.4f}")

results = pd.DataFrame({
    "Model": ["Decision Tree (Full)", f"Decision Tree (depth={best_depth})", "Random Forest"],
    "Test Accuracy": [dt_full_test_acc, dt_best_test_acc, rf_test_acc],
    "CV Mean Accuracy": [None, dt_cv_scores.mean(), rf_cv_scores.mean()]
})
results.to_csv("results_summary.csv", index=False)
print("\nResults Summary:")
print(results)
