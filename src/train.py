"""Train and compare models, then save the best one to models/."""
import json, joblib, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay

DATA = "data/sleep_health_dataset.csv"
CAT = ["Gender", "Occupation", "BMI_Category"]
NUM = ["Age", "Sleep_Duration", "Quality_of_Sleep", "Physical_Activity",
       "Stress_Level", "Heart_Rate", "Daily_Steps"]

df = pd.read_csv(DATA, keep_default_na=False)
df["Sleep_Disorder"] = df["Sleep_Disorder"].replace("", "None")
X, y = df[CAT + NUM], df["Sleep_Disorder"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                         ("num", StandardScaler(), NUM)])
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

results, fitted = {}, {}
for name, clf in models.items():
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    cv = cross_val_score(pipe, Xtr, ytr, cv=5, scoring="f1_macro").mean()
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    results[name] = dict(cv_f1=round(cv, 4), test_accuracy=round(accuracy_score(yte, pred), 4),
                         test_f1_macro=round(f1_score(yte, pred, average="macro"), 4))
    fitted[name] = pipe
    print(f"{name:20s} {results[name]}")

best = max(results, key=lambda k: results[k]["test_f1_macro"])
print("\nBest model:", best)
pred = fitted[best].predict(Xte)
print(classification_report(yte, pred))

joblib.dump(fitted[best], "models/sleepmetric_model.joblib")
json.dump({"best_model": best, "results": results}, open("models/metrics.json", "w"), indent=2)
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(yte, pred, ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Confusion matrix: {best}")
plt.tight_layout(); plt.savefig("models/confusion_matrix.png", dpi=150)
print("Saved models/")
