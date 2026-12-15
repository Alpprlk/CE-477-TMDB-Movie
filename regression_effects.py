
import ast
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

SEED = 42
BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TMDB_DATA", BASE / "data"))
OUT = BASE / "regression_out"
FIG = BASE / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

C_RF, C_LR, C_ICE = "#f47230", "#257de0", "#c9c9c9"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True})

movies = pd.read_csv(DATA / "tmdb_5000_movies.csv")
credits = pd.read_csv(DATA / "tmdb_5000_credits.csv")
df = movies.merge(credits[["movie_id", "cast", "crew"]], left_on="id", right_on="movie_id")
df["cast_size"] = df["cast"].apply(lambda s: len(ast.literal_eval(s)))
df["crew_size"] = df["crew"].apply(lambda s: len(ast.literal_eval(s)))
date = pd.to_datetime(df["release_date"], errors="coerce")
df["release_year"] = date.dt.year
df["release_month"] = date.dt.month
df["is_english"] = (df["original_language"] == "en").astype(int)
df["genre_list"] = df["genres"].apply(lambda s: [g["name"] for g in ast.literal_eval(s)])
genres = sorted({g for gl in df["genre_list"] for g in gl})
for g in genres:
    df["genre_" + g] = df["genre_list"].apply(lambda gl, g=g: int(g in gl))
df["budget"] = df["budget"].replace(0, np.nan)
df["runtime"] = df["runtime"].replace(0, np.nan)

FEATURES = ["budget", "runtime", "cast_size", "crew_size", "release_year",
            "release_month", "is_english"] + ["genre_" + g for g in genres]
NUMERIC = ["budget", "runtime", "cast_size", "crew_size", "release_year", "release_month"]
NICE = {"budget": "budget (USD, log scale)", "runtime": "runtime (min)",
        "cast_size": "cast size", "crew_size": "crew size",
        "release_year": "release year", "release_month": "release month"}

d1 = df[(df["budget"] >= 10000) & (df["revenue"] >= 10000)].copy()
d1["log10_roi"] = np.log10(d1["revenue"] / d1["budget"])
d2 = df[df["vote_count"] >= 20].copy()
M = 20
C = d2["vote_average"].mean()
d2["weighted_rating"] = (d2["vote_count"] / (d2["vote_count"] + M)) * d2["vote_average"] \
                        + (M / (d2["vote_count"] + M)) * C
TARGETS = {"log10_roi": (d1, r"$\log_{10}$ ROI"),
           "weighted_rating": (d2, "weighted rating")}

def fit(d, target):
    """Same split, train-only medians and models as regression_setup.py."""
    X, y = d[FEATURES].copy(), d[target].astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=SEED)
    med = Xtr.median()
    Xtr, Xte = Xtr.fillna(med).astype(float), Xte.fillna(med).astype(float)
    for part in (Xtr, Xte):
        part["budget"] = np.log10(part["budget"])
    lr = LinearRegression().fit(Xtr, ytr)
    rf = RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=3,
                               random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    return Xtr, ytr, lr, rf

for target, (d, label) in TARGETS.items():
    Xtr, ytr, lr, rf = fit(d, target)
    rng = np.random.RandomState(SEED)
    ice_idx = rng.choice(len(Xtr), size=min(100, len(Xtr)), replace=False)


    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), layout="constrained", sharey=True)
    rows = []
    for ax, f in zip(axes.ravel(), NUMERIC):
        pd_rf = partial_dependence(rf, Xtr, [f], kind="both", grid_resolution=40,
                                   percentiles=(0.02, 0.98))
        pd_lr = partial_dependence(lr, Xtr, [f], kind="average", grid_resolution=40,
                                   percentiles=(0.02, 0.98))
        grid = pd_rf["grid_values"][0]
        xs = 10 ** grid if f == "budget" else grid
        for curve in pd_rf["individual"][0][ice_idx]:
            ax.plot(xs, curve, color=C_ICE, lw=0.5, alpha=0.6, zorder=1)
        ax.plot(xs, pd_rf["average"][0], color=C_RF, lw=2.4, label="Random Forest (PDP)", zorder=3)
        ax.plot(pd_lr["grid_values"][0] if f != "budget" else 10 ** pd_lr["grid_values"][0],
                pd_lr["average"][0], color=C_LR, lw=2.4, ls="--",
                label="Linear Regression (PDP)", zorder=3)
        if f == "budget":
            ax.set_xscale("log")
        ax.plot(xs, np.full_like(xs, np.nan), color=C_ICE, label="ICE, 100 films (RF)")
        ax.set_xlabel(NICE[f])

        ax.plot(np.quantile(Xtr[f] if f != "budget" else 10 ** Xtr[f], np.linspace(0.02, 0.98, 25)),
                np.full(25, ax.get_ylim()[0]), "|", color="#666666", ms=5, zorder=2)
        for xv, a, b in zip(xs, pd_rf["average"][0], pd_lr["average"][0]):
            rows.append({"target": target, "feature": f, "value": float(xv),
                         "pdp_random_forest": float(a), "pdp_linear": float(b)})
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="outside lower center", ncol=3)
    for r in range(2):
        axes[r, 0].set_ylabel(f"predicted {label}")
    fig.suptitle(f"Feature effects on {label}: partial dependence and ICE curves")
    fig.savefig(FIG / f"regression_effects_{target}_numeric.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / f"regression_effects_{target}_numeric.csv", index=False)


    bin_feats = ["is_english"] + ["genre_" + g for g in genres]
    eff = []
    for f in bin_feats:
        X0, X1 = Xtr.copy(), Xtr.copy()
        X0[f], X1[f] = 0, 1
        eff.append({"feature": f.replace("genre_", ""),
                    "n_films": int(Xtr[f].sum()),
                    "effect_random_forest": float((rf.predict(X1) - rf.predict(X0)).mean()),
                    "effect_linear": float((lr.predict(X1) - lr.predict(X0)).mean())})
    eff = pd.DataFrame(eff).sort_values("effect_random_forest")
    eff.to_csv(OUT / f"regression_effects_{target}_binary.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6.2), layout="constrained")
    y = np.arange(len(eff))
    ax.barh(y + 0.2, eff["effect_random_forest"], height=0.38, color=C_RF, label="Random Forest")
    ax.barh(y - 0.2, eff["effect_linear"], height=0.38, color=C_LR, label="Linear Regression")
    ax.set_yticks(y, [f"{r.feature} (n={r.n_films})" for r in eff.itertuples()])
    ax.axvline(0, color="#191919", lw=0.8)
    ax.set_xlabel(f"mean change in predicted {label} when the attribute is switched from 0 to 1")
    ax.set_title(f"Effect of language and genre on {label}")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(FIG / f"regression_effects_{target}_genres.png", dpi=200)
    plt.close(fig)
    print(f"{target}: done ({len(Xtr)} training films)")
    print(eff.round(3).to_string(index=False))
