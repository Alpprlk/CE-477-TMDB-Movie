"""CE 477 Assignment #3 - Ensemble Learning (+ bonus: Random Forest feature importance).

Same target, features and 60/20/20 split as the Assignment 2 classification
(Classification.py), so the results can be compared directly.

Models
  - Decision Tree (base classifier)
  - AdaBoost with a Decision Tree as the weak learner
  - Random Forest
The validation set is used to choose a few hyperparameters of AdaBoost and
Random Forest; the test set is used only once, for the final comparison.

Input : data/tmdb_5000_movies.csv, data/tmdb_5000_credits.csv
Output: ensemble_out/*.csv, figures/ensemble_*.png
"""
import ast
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

SEED = 42
DATA = "data/"
OUT = "ensemble_out/"
FIG = "figures/"
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
CLASSES = ["Low", "Medium", "High"]


def names(cell):
    try:
        return [d["name"] for d in ast.literal_eval(cell)]
    except (ValueError, SyntaxError):
        return []


# ---------------- data preparation (same as Classification.py) ----------------
movies = pd.read_csv(DATA + "tmdb_5000_movies.csv")
credits = pd.read_csv(DATA + "tmdb_5000_credits.csv")
credits = credits.drop(columns=["title"]).rename(columns={"movie_id": "id"})
df = movies.merge(credits, on="id", how="inner")

df["genre_list"] = df["genres"].apply(names)
top_genres = pd.Series([g for gl in df["genre_list"] for g in gl]).value_counts().index.tolist()
for g in top_genres:
    df[f"genre_{g}"] = df["genre_list"].apply(lambda gl, g=g: int(g in gl))
df["cast_size"] = df["cast"].apply(lambda c: len(names(c)))
df["crew_size"] = df["crew"].apply(lambda c: len(names(c)))
date = pd.to_datetime(df["release_date"], errors="coerce")
df["release_year"] = date.dt.year
df["release_month"] = date.dt.month
df["is_english"] = (df["original_language"] == "en").astype(int)

df = df[df["vote_count"] >= 20].copy()          # reliable ratings only
for col in ["budget", "runtime"]:
    df[col] = df[col].replace(0, np.nan)        # zero = missing

df["rating_class"] = pd.qcut(df["vote_average"], q=3, labels=CLASSES)
FEATURES = (["budget", "runtime", "cast_size", "crew_size", "release_year",
             "release_month", "is_english"] + [f"genre_{g}" for g in top_genres])
X = df[FEATURES]
y = df["rating_class"].astype(str)

# 60 / 20 / 20 stratified split (identical to Classification.py)
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)
med = X_train[["budget", "runtime", "release_year", "release_month"]].median()
X_train, X_val, X_test = X_train.fillna(med), X_val.fillna(med), X_test.fillna(med)
print(f"train {len(X_train)}, validation {len(X_val)}, test {len(X_test)}")


def scores(model, Xs, ys):
    p = model.predict(Xs)
    pr, rc, f1, _ = precision_recall_fscore_support(ys, p, labels=CLASSES, average="macro", zero_division=0)
    return {"Accuracy": accuracy_score(ys, p), "Precision": pr, "Recall": rc, "F1": f1}


# ---------------- small validation search ----------------
search = []
ada_best, ada_f1 = None, -1
for depth in (1, 2, 3):
    for n in (100, 300):
        m = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=depth, random_state=SEED),
                               n_estimators=n, learning_rate=0.5, random_state=SEED).fit(X_train, y_train)
        f1 = scores(m, X_val, y_val)["F1"]
        search.append({"Model": "AdaBoost", "Setting": f"depth={depth}, n={n}", "Validation F1": f1})
        if f1 > ada_f1:
            ada_best, ada_f1, ada_cfg = m, f1, (depth, n)

rf_best, rf_f1 = None, -1
for depth in (8, 12, None):
    for leaf in (1, 3, 5):
        m = RandomForestClassifier(n_estimators=300, max_depth=depth, min_samples_leaf=leaf,
                                   n_jobs=-1, random_state=SEED).fit(X_train, y_train)
        f1 = scores(m, X_val, y_val)["F1"]
        search.append({"Model": "Random Forest", "Setting": f"max_depth={depth}, leaf={leaf}", "Validation F1": f1})
        if f1 > rf_f1:
            rf_best, rf_f1, rf_cfg = m, f1, (depth, leaf)
pd.DataFrame(search).to_csv(OUT + "ensemble_validation_search.csv", index=False)

dt = DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=SEED).fit(X_train, y_train)
models = {"Decision Tree": dt, "AdaBoost (Decision Tree)": ada_best, "Random Forest": rf_best}

# ---------------- evaluation ----------------
rows = []
for name, m in models.items():
    for split, Xs, ys in (("Train", X_train, y_train), ("Validation", X_val, y_val), ("Test", X_test, y_test)):
        rows.append({"Model": name, "Split": split, **scores(m, Xs, ys)})
res = pd.DataFrame(rows)
res.to_csv(OUT + "ensemble_results.csv", index=False)
print(res.round(4).to_string(index=False))

baseline = (y_test == y_train.value_counts().idxmax()).mean()

# McNemar test RF vs AdaBoost on the test set
p_ada, p_rf = ada_best.predict(X_test), rf_best.predict(X_test)
b = int(((p_rf == y_test) & (p_ada != y_test)).sum())
c = int(((p_rf != y_test) & (p_ada == y_test)).sum())
from scipy.stats import chi2
mcnemar_p = float(chi2.sf((abs(b - c) - 1) ** 2 / (b + c), 1)) if b + c else 1.0

# ---------------- figures ----------------
test = res[res.Split == "Test"].set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]]
fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
test.T.plot.bar(ax=ax, rot=0, width=0.8, color=["#4C72B0", "#DD8452", "#55A868"])
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
ax.axhline(baseline, ls="--", c="grey", lw=1, label=f"Majority baseline ({baseline:.3f})")
ax.set_ylim(0, 0.8); ax.set_ylabel("Score (macro-averaged)")
ax.set_title("Test-set performance: Decision Tree vs. AdaBoost vs. Random Forest")
ax.legend(loc="upper center", ncol=4, fontsize=8)
fig.savefig(FIG + "ensemble_comparison.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
for ax, (name, m) in zip(axes, models.items()):
    ConfusionMatrixDisplay.from_predictions(y_test, m.predict(X_test), labels=CLASSES, cmap="Blues",
                                            values_format="d", ax=ax, colorbar=False)
    ax.set_title(name)
fig.savefig(FIG + "ensemble_confusion_matrices.png", dpi=180)
plt.close(fig)

# Bonus: feature importance of the Random Forest (impurity-based and permutation on test set)
imp = pd.Series(rf_best.feature_importances_, index=FEATURES)
perm = permutation_importance(rf_best, X_test, y_test, scoring="f1_macro", n_repeats=10,
                              random_state=SEED, n_jobs=-1)
perm_s = pd.Series(perm.importances_mean, index=FEATURES)
perm_sd = pd.Series(perm.importances_std, index=FEATURES)
pd.DataFrame({"mdi": imp, "permutation_mean": perm_s, "permutation_std": perm_sd}).sort_values(
    "mdi", ascending=False).to_csv(OUT + "rf_feature_importance.csv")

top = imp.sort_values(ascending=False).head(12).index[::-1]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
axes[0].barh(top, imp[top], color="#55A868")
axes[0].set_title("(a) Impurity-based importance (training data)")
axes[0].set_xlabel("Mean decrease in impurity")
axes[1].barh(top, perm_s[top], xerr=perm_sd[top], color="#4C72B0")
axes[1].axvline(0, c="k", lw=0.8)
axes[1].set_title("(b) Permutation importance (test set, macro F1)")
axes[1].set_xlabel("Drop in macro F1 when shuffled")
fig.savefig(FIG + "ensemble_rf_feature_importance.png", dpi=180)
plt.close(fig)

summary = {"n": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
           "ada_cfg": {"max_depth": ada_cfg[0], "n_estimators": ada_cfg[1], "learning_rate": 0.5},
           "rf_cfg": {"n_estimators": 300, "max_depth": rf_cfg[0], "min_samples_leaf": rf_cfg[1]},
           "majority_baseline_test_acc": baseline,
           "mcnemar_rf_vs_ada": {"rf_only_correct": b, "ada_only_correct": c, "p": mcnemar_p},
           "top_mdi": imp.sort_values(ascending=False).head(8).round(4).to_dict(),
           "top_perm": perm_s.sort_values(ascending=False).head(8).round(4).to_dict()}
json.dump(summary, open(OUT + "ensemble_summary.json", "w"), indent=2, default=str)
print(json.dumps(summary, indent=2, default=str))
