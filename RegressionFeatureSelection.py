"""CE 477 regression subset comparison. Run python RegressionFeatureSelection.py.

Default results go in regression_feature_selection_out/ and plots in figures/.
Pass --output-root NEW_DIRECTORY for another run without replacing any files.
The Assignment 2 predictions and metrics are read only to verify reproduction.
Use the versions in reproducibility.json for numerical comparisons. Different
scikit-learn versions can change tree splits and fail the baseline checks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, train_test_split

ROOT = Path(__file__).resolve().parent
MOVIES = ROOT / "data/tmdb_5000_movies.csv"
CREDITS = ROOT / "data/tmdb_5000_credits.csv"
ORIGINAL = ROOT / "regression_out"
PREDICTIONS = ORIGINAL / "regression_predictions.csv"
RESULTS = ORIGINAL / "regression_results.json"
SEED = 42
N_FOLDS = 5
ROI, RATING = "log10_roi", "weighted_rating"
LR, RF, MEAN = "Linear Regression", "Random Forest", "Mean baseline"
MODELS = (LR, RF)
RF_PARAMS = dict(n_estimators=300, max_depth=12, min_samples_leaf=3,
                 random_state=SEED, n_jobs=-1)
TIMING = ["release_year", "release_month"]
PEOPLE = ["cast_size", "crew_size"]
# Freeze the original ordered schema, including rare or absent genre flags.
GENRES = ["genre_" + g for g in json.loads(RESULTS.read_text())["genres"]]
FEATURES = ["budget", "runtime", *PEOPLE, *TIMING, "is_english", *GENRES]


def data():
    df = pd.read_csv(MOVIES).merge(
        pd.read_csv(CREDITS, usecols=["movie_id", "cast", "crew"]),
        left_on="id", right_on="movie_id", validate="one_to_one")
    for field in ["cast", "crew"]:
        df[field + "_size"] = df[field].map(lambda x: len(json.loads(x)))
    dates = pd.to_datetime(df.release_date, errors="coerce")
    df["release_year"], df["release_month"] = dates.dt.year, dates.dt.month
    df["is_english"] = (df.original_language == "en").astype(int)
    tags = df.genres.map(lambda x: {"genre_" + g["name"] for g in json.loads(x)})
    for genre in GENRES:
        df[genre] = tags.map(lambda row: int(genre in row))
    df[["budget", "runtime"]] = df[["budget", "runtime"]].replace(0, np.nan)

    money = df.loc[(df.budget >= 10000) & (df.revenue >= 10000)]
    rated = df.loc[df.vote_count >= 20]
    # Preserve the historical label. C includes held-out ratings, but neither
    # C nor any audience-derived quantity appears in the predictor matrix.
    C = rated.vote_average.mean()
    v = rated.vote_count
    targets = {ROI: np.log10(money.revenue / money.budget),
               RATING: v / (v + 20) * rated.vote_average + 20 / (v + 20) * C}
    splits = {name: train_test_split(df.loc[y.index, FEATURES], y, test_size=.30,
                                     random_state=SEED) for name, y in targets.items()}
    return splits, df.id, float(C)


def preprocess(train, held_out):
    medians = train.median()
    X, Z = train.fillna(medians), held_out.fillna(medians)
    for frame in (X, Z):
        frame["budget"] = np.log10(frame["budget"])
    return X, Z


def predict(model, X, y, Z, columns):
    if model == RF:
        estimator = RandomForestRegressor(**RF_PARAMS)
    elif model == LR:
        estimator = LinearRegression()
    elif model == MEAN:
        estimator = DummyRegressor(strategy="mean")
    else:
        raise ValueError(model)
    return estimator.fit(X[columns], y).predict(Z[columns])


def metrics(y, pred, target):
    y = np.asarray(y)
    scores = dict(rmse=np.sqrt(np.mean((y - pred)**2)), mae=mean_absolute_error(y, pred),
                  r2=r2_score(y, pred), corr=np.corrcoef(y, pred)[0, 1] if np.ptp(pred) else None,
                  mape=mean_absolute_percentage_error(y, pred))
    if target == ROI:
        # For historical comparison only. Log MAPE is unstable near a multiple of 1.
        scores.update(rmse_ratio=np.sqrt(np.mean((10**y - 10**pred)**2)),
                      mape_ratio=mean_absolute_percentage_error(10**y, 10**pred))
    return scores


def reproduce(splits, C):
    original = json.loads(RESULTS.read_text())
    saved = pd.read_csv(PREDICTIONS, index_col=0, float_precision="round_trip")
    np.testing.assert_allclose(C, original[RATING]["C_mean_rating"], atol=1e-12, rtol=0)
    checks, predictions = [], {}
    for target, (train, test, y, truth) in splits.items():
        ref = saved.loc[saved.target == target]
        np.testing.assert_array_equal(test.index, ref.index)
        np.testing.assert_allclose(truth, ref.y_true, atol=1e-12, rtol=0)
        config = original[target]
        if (len(train), len(test), train.shape[1]) != (
                config["n_train"], config["n_test"], config["n_features"]):
            raise ValueError("Original split or feature count changed")
        X, Z = preprocess(train, test)
        for model in (MEAN, LR, RF):
            pred = predict(model, X, y, Z, FEATURES)
            scores = metrics(truth, pred, target)
            # First verify the archived metrics independently of the refits.
            archived = metrics(ref.y_true, ref[model].values, target)
            gaps = np.abs(pred - ref[model].values)
            error = np.max(gaps)
            # Small numerical differences can change a forest split. Record
            # prediction discrepancies even if aggregate scores are close.
            tolerance = 1e-5 if model == RF else 1e-9
            np.testing.assert_allclose(scores["rmse"], archived["rmse"], atol=tolerance,
                                       rtol=0, err_msg=f"Check package versions for {model}")
            np.testing.assert_allclose(pred, ref[model], atol=.001 if model == RF else 1e-9,
                                       rtol=0, err_msg=model)
            row = dict(target=target, model=model, n_train=len(X), n_test=len(Z),
                       max_abs_prediction_error=error, differences_over_1e_9=int((gaps > 1e-9).sum()),
                       max_abs_target_error=float(np.max(np.abs(truth - ref.y_true))))
            for key, expected in config["models"][model].items():
                if expected is not None:
                    np.testing.assert_allclose(archived[key], expected, atol=1e-9, rtol=0)
                row["saved_" + key] = expected
                row["recomputed_" + key] = archived[key]
                row["reproduced_" + key] = scores[key]
            checks.append(row)
            predictions[target, model] = pred
            print(f"{target} {model}: RMSE {scores['rmse']:.8f}, max prediction gap {error:.3g}",
                  flush=True)
    return pd.DataFrame(checks), predictions



FULL = "All 27"
DROPS = {
    "No budget": ["budget"],
    "No cast or crew": PEOPLE,
    "No genres": GENRES,
    "No timing": TIMING,
    "No runtime": ["runtime"],
    "No language": ["is_english"],
}
FIXED = {
    FULL: FEATURES,
    "Budget only": ["budget"],
    "Production": ["budget", *PEOPLE],
    "Content": ["runtime", "is_english", *GENRES],
    "Timing": TIMING,
    **{label: [c for c in FEATURES if c not in drop] for label, drop in DROPS.items()},
}
K_VALUES = [5, 10, 15, 20, 25]
MI_SETS = {f"MI top {k}": k for k in K_VALUES}
CANDIDATES = [*FIXED, *MI_SETS]
DISCRETE = ["release_month", "is_english", *GENRES]


def rank_features(X, y):
    """Univariate nonlinear screening. Resolve tied MI in original column order."""
    varying = X.columns[X.nunique() > 1]
    scores = mutual_info_regression(
        X[varying], y, discrete_features=varying.isin(DISCRETE),
        n_neighbors=3, random_state=SEED)
    # Constants (e.g. TV Movie for ROI) cannot carry within-sample information.
    ranking = pd.DataFrame({"feature": FEATURES, "varying": X.columns.isin(varying),
                            "mi": pd.Series(scores, index=varying).reindex(FEATURES, fill_value=0).values})
    ranking = ranking.sort_values(["mi", "varying"], ascending=False, kind="stable")
    ranking["rank"] = np.arange(1, len(FEATURES) + 1)
    for k in K_VALUES:
        ranking[f"top_{k}"] = ranking["rank"] <= k
    return ranking


def subsets(ranking):
    # Retain the original predictor order for the estimators, including the forest.
    return {**FIXED, **{label: [c for c in FEATURES if c in ranking.feature.iloc[:k].values]
                        for label, k in MI_SETS.items()}}


def cross_validate(target, train, y):
    """Only the original training partition is accepted here."""
    scores, rankings = [], []
    assignment = pd.Series(index=train.index, dtype="Int64")
    splitter = KFold(N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (fit, val) in enumerate(splitter.split(train), 1):
        X, Z = preprocess(train.iloc[fit], train.iloc[val])
        fit_y, val_y = y.iloc[fit], y.iloc[val]
        assignment.loc[Z.index] = fold
        ranking = rank_features(X, fit_y)
        rankings.append(ranking.assign(target=target, fold=fold))
        for subset, cols in subsets(ranking).items():
            for model in MODELS:
                pred = predict(model, X, fit_y, Z, cols)
                scores.append(dict(target=target, fold=fold, model=model, subset=subset,
                                   n_features=len(cols), n_fit=len(X), n_val=len(Z),
                                   columns=json.dumps(cols), **metrics(val_y, pred, target)))
        print(f"{target}: fold {fold}/{N_FOLDS} complete", flush=True)
    if assignment.isna().any():
        raise ValueError("Incomplete out-of-fold coverage")
    return pd.DataFrame(scores), pd.concat(rankings, ignore_index=True), assignment


def summarize(folds):
    pair = ["target", "model", "fold"]
    reference = folds.loc[folds.subset == FULL, pair + ["rmse"]].rename(columns={"rmse": "full_rmse"})
    folds = folds.merge(reference, on=pair, validate="many_to_one")
    folds["delta_rmse"] = folds.rmse - folds.full_rmse
    keys = ["target", "model", "subset", "n_features"]
    measures = ["rmse", "mae", "r2", "corr", "mape", "delta_rmse"]
    summary = folds.groupby(keys, sort=False)[measures].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary = summary.reset_index()
    summary["selected"] = False
    # In exact ties idxmin picks the first candidate listed, starting with full.
    best = summary.groupby(["target", "model"], sort=False).rmse_mean.idxmin()
    summary.loc[best, "selected"] = True
    return folds, summary



def run_experiments():
    splits, ids, C = data()
    checks, baseline = reproduce(splits, C)
    fold_scores, rank_tables, assignments = [], [], []
    for target, (train, test, y, truth) in splits.items():
        scores, ranks, fold_id = cross_validate(target, train, y)
        fold_scores.append(scores)
        rank_tables.append(ranks)
        for role, frame in [("train", train), ("test", test)]:
            assignments.append(pd.DataFrame({
                "target": target, "partition": role, "row_index": frame.index,
                "movie_id": ids.loc[frame.index].values,
                "validation_fold": fold_id.reindex(frame.index).values,
            }))
    folds, summary = summarize(pd.concat(fold_scores, ignore_index=True))
    print(summary[summary.selected].to_string(index=False), flush=True)

    # Freeze all four choices before evaluating any selected subset on test.
    stability, columns, comparisons, predictions = [], [], [], []
    ranks = pd.concat(rank_tables, ignore_index=True)
    saved = pd.read_csv(PREDICTIONS, index_col=0, float_precision="round_trip")
    for target, (train, test, y, truth) in splits.items():
        X, Z = preprocess(train, test)
        full_ranking = rank_features(X, y)
        options = subsets(full_ranking)
        grouped = ranks.loc[ranks.target == target].groupby("feature")
        stats = grouped.agg(mean_rank=("rank", "mean"), sd_rank=("rank", "std"),
                            mean_mi=("mi", "mean"), sd_mi=("mi", "std"))
        for k in K_VALUES:
            stats[f"top_{k}_folds"] = grouped[f"top_{k}"].sum()
        stability.append(full_ranking.merge(stats, on="feature").assign(target=target))
        for subset, cols in options.items():
            columns.append(dict(target=target, subset=subset, n_features=len(cols),
                                kind="MI refit on training" if subset in MI_SETS else "fixed",
                                columns=json.dumps(cols)))
        for model in MODELS:
            choice = summary.loc[(summary.target == target) & (summary.model == model) &
                                 summary.selected].iloc[0]
            cols = options[choice.subset]
            refit = baseline[target, model]
            chosen = refit if choice.subset == FULL else predict(model, X, y, Z, cols)
            historical = saved.loc[saved.target == target, model].values
            for role, subset, pred in [("archived", FULL, historical), ("full", FULL, refit),
                                       ("selected", choice.subset, chosen)]:
                comparisons.append(dict(target=target, model=model, role=role, subset=subset,
                                        n_features=len(options[subset]), n_test=len(truth),
                                        **metrics(truth, pred, target)))
            predictions.append(pd.DataFrame(dict(target=target, model=model, row_index=test.index,
                                                  movie_id=ids.loc[test.index].values, y_true=truth.values,
                                                  archived=historical, full=refit, selected=chosen)))
    definitions = pd.DataFrame(columns)
    selected = summary.loc[summary.selected].merge(definitions, on=["target", "subset", "n_features"])
    return {
        "baseline_reproduction": checks, "partitions": pd.concat(assignments, ignore_index=True),
        "subset_definitions": definitions, "fold_scores": folds, "cv_summary": summary,
        "fold_rankings": ranks, "feature_stability": pd.concat(stability, ignore_index=True),
        "selected_features": selected, "test_metrics": pd.DataFrame(comparisons),
        "test_predictions": pd.concat(predictions, ignore_index=True)
    }, C



TARGET_NAMES = {ROI: r"$\log_{10}$ ROI", RATING: "Weighted rating"}
COLORS = {LR: "#2465a0", RF: "#bd5017"}
INK = "#192f45"
LIGHT = "#e1e7ec"


def performance_plot(plt, summary):
    """Two-column figure. Absolute errors and paired changes answer different questions."""
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(7.16, 3.95))
    left = fig.add_axes([.005, .07, .525, .86])
    left.set(xlim=(0, 6.55), ylim=(16.7, -2.3))
    left.axis("off")
    left.text(0, -2.6, "(a)  Mean five-fold RMSE", fontsize=9, weight="bold", color=INK)
    for i, label in enumerate(CANDIDATES):
        left.text(0, i, label, fontsize=7.3, va="center", color=INK)
    for i in (4.5, 10.5):
        left.plot([0, 6.52], [i, i], lw=.65, color="#95a8b7")
    for j, target in enumerate(TARGET_NAMES):
        x = 2.15 + j * 2.23
        left.text(x + 1.03, -1.87, TARGET_NAMES[target], ha="center", fontsize=8, weight="bold")
        for col, model in enumerate(MODELS):
            cx = x + col * 1.05
            left.text(cx + .51, -.96, ["Linear", "Forest"][col], ha="center",
                      color=COLORS[model], weight="bold")
            block = summary.loc[(summary.target == target) & (summary.model == model)].set_index("subset")
            for i, name in enumerate(CANDIDATES):
                row = block.loc[name]
                left.add_patch(Rectangle((cx, i - .46), 1.02, .92,
                                         color=COLORS[model] if row.selected else
                                         ("#e6eef4" if i % 2 == 0 else "#f4f7fa"), lw=0))
                left.text(cx + .51, i, f"{row.rmse_mean:.4f}", va="center", ha="center",
                          color="white" if row.selected else INK, weight="bold" if row.selected else "normal")
    left.text(0, 16.3, "Bold cells mark the lowest error in each column.", fontsize=7, color=INK)
    for x, model, symbol in [(0.10, LR, "o"), (2.70, RF, "s")]:
        left.plot(x, 17.45, symbol, ms=4, color=COLORS[model], clip_on=False)
        left.text(x + .18, 17.45, model, va="center", fontsize=7.1, color=INK)
    fig.text(.566, .945, "(b)  Change after removal", fontsize=9, weight="bold", color=INK)
    for j, target in enumerate(TARGET_NAMES):
        ax = fig.add_axes([.691, .563 - .418*j, .291, .292])
        ax.set_title(TARGET_NAMES[target], fontsize=8, weight="bold", pad=5)
        ax.axvline(0, color="#576979", lw=.8)
        ax.grid(axis="x", color=LIGHT, lw=.5)
        ax.set_axisbelow(True)
        for model, shift, marker in [(LR, -.16, "o"), (RF, .16, "s")]:
            block = summary.loc[(summary.target == target) & (summary.model == model)]
            rows = block.set_index("subset").loc[list(DROPS)]
            ax.errorbar(rows.delta_rmse_mean, np.arange(len(DROPS)) + shift, xerr=rows.delta_rmse_std,
                        fmt=marker, color=COLORS[model], ms=3.3, capsize=1.8, lw=.85)
        ax.set_yticks(range(6), ["Budget", "Cast + crew", "Genres", "Timing", "Runtime", "Language"])
        ax.set_ylim(5.6, -.6)
        ax.tick_params(length=0, pad=2)
        ax.set_xticks([0, .02, .04, .06])
        ax.spines[:].set_visible(False)
        ax.set_xlim(-.007, .067)
    fig.text(.565, .040, "Paired RMSE change ± 1 fold SD", fontsize=7.1, color=INK)
    fig.text(.565, .010, "Positive values indicate higher error.", fontsize=7.1, color=INK)
    return fig



def ranking_plot(plt, stability, selected):
    """Show marginal ranks, variability of the top ten, and actual model inputs."""
    names = {"budget": "Log budget", "is_english": "English", "cast_size": "Cast size",
             "crew_size": "Crew size", "runtime": "Runtime", "release_year": "Year",
             "release_month": "Month"}
    fig = plt.figure(figsize=(7.16, 4.85))
    scale = stability.mi.max()
    for i, target in enumerate(TARGET_NAMES):
        ax = fig.add_axes([.005 + i * .507, .085, .48, .87])
        ax.axis("off")
        ax.set(xlim=(0, 100), ylim=(26.7, -2.8))
        ax.text(0, -2.35, TARGET_NAMES[target], fontsize=9, weight="bold", color=INK)
        col_names = [("Rank", 4, INK), ("Attribute", 18, INK), ("MI (nats)", 53, INK),
                     ("Top 10", 78, INK), ("LR", 90, COLORS[LR]), ("RF", 97, COLORS[RF])]
        for text, x, color in col_names:
            ax.text(x, -1.05, text, ha="center", color=color, weight="bold")
        rows = stability.loc[stability.target == target].sort_values("rank")
        choices = selected.loc[selected.target == target].set_index("model")
        for j, row in enumerate(rows.itertuples()):
            if j % 2 == 0:
                ax.axhspan(j - .5, j + .5, color="#f0f4f7", lw=0, zorder=0)
            label = names.get(row.feature, row.feature.removeprefix("genre_"))
            ax.text(4, j, str(j + 1), ha="center", va="center", color="#536679")
            ax.text(9.5, j, label, va="center", color=INK)
            ax.barh(j, 19 * row.mi / scale, height=.54, left=39, color="#46827f")
            ax.text(70, j, f"{row.mi:.3f}", ha="right", va="center", color=INK)
            ax.text(78, j, f"{row.top_10_folds}/5", ha="center", va="center", color=INK)
            for model, x in zip(MODELS, [90, 97]):
                keep = row.feature in json.loads(choices.loc[model, "columns"])
                ax.scatter(x, j, s=18, marker="s" if keep else "x",
                           color=COLORS[model] if keep else INK, linewidths=.9 if not keep else 0)
    fig.text(.005, .049, "Mutual information (MI) from each training set. Top 10 counts folds in which the attribute ranked among the first ten.",
             color=INK)
    fig.text(.005, .018, "Squares mark retained inputs for linear regression (LR) and random forest (RF). A cross marks an omitted input.",
             color=INK)
    return fig


def figures(tables, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 7.2, "font.family": "DejaVu Sans", "axes.unicode_minus": True}):
        charts = {
            "performance": performance_plot(plt, tables["cv_summary"]),
            "rankings": ranking_plot(plt, tables["feature_stability"], tables["selected_features"]),
        }
        for name, fig in charts.items():
            path = directory / f"regression_feature_selection_{name}.png"
            with path.open("xb") as stream:
                fig.savefig(stream, format="png", dpi=400, bbox_inches="tight", pad_inches=.04)
            plt.close(fig)


def metadata(C):
    import matplotlib
    import platform
    return {
        "inputs_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (MOVIES, CREDITS, RESULTS, PREDICTIONS, Path(__file__).resolve())},
        "versions": {"platform": platform.platform(), "python": sys.version.split()[0],
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
        "targets": {
            ROI: "log10(revenue / budget), both recorded amounts >= 10000. A gross multiple, not profit.",
            RATING: "v/(v+20) * vote_average + 20/(v+20) * C for vote_count v >= 20.",
            "C": C,
            "limitation": "Historical C uses all eligible ratings, including held-out outcomes. "
                          "This couples the labels across splits. No vote data or C enter the predictors.",
        },
        "test": "Original random 30% holdouts, already used in Assignment 2. Retrospective comparisons only.",
        "split": "train_test_split followed by shuffled five-fold KFold on each training partition.",
        "random_state": SEED, "folds": N_FOLDS,
        "preprocessing": "Fixed original columns. Zero budget/runtime treated as missing. "
                         "Median imputation fitted on each fit partition, then log10 budget.",
        "models": {LR: "LinearRegression() with intercept", RF: RF_PARAMS},
        "features": FEATURES, "ablations": DROPS,
        "mi": {"method": "mutual_info_regression", "n_neighbors": 3, "top_k": K_VALUES,
               "discrete": DISCRETE,
               "rationale": "Marginal nonlinear association with a continuous target. "
                            "Mixed discrete and continuous inputs. No interaction or causality claims.",
               "ranking": "Recomputed on each fold's fitting rows, then on full training data for refit. "
                          "Constants last, ties by schema order. Fold stability is descriptive."},
        "selection": "Smallest unweighted mean validation RMSE per target and model. Exact ties by subset order.",
        "subset_order": CANDIDATES,
        "delta_rmse": "Subset minus all 27 on the same fold. Positive means worse. SD uses ddof=1.",
        "test_roles": "archived = original export, full = same-environment refit, selected = CV choice. "
                      "No test values enter selection. See baseline_reproduction.csv for numerical checks.",
        "metrics": "R2 is 1 - SSE/SST. corr is Pearson r. MAPE is a fraction. "
                   "Log ROI MAPE is unstable near zero (revenue near budget), so use RMSE for selection. "
                   "Suffix _ratio indicates the original revenue/budget scale and only applies to ROI.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    root = parser.parse_args().output_root
    out = root / "regression_feature_selection_out"
    plots = root / "figures"
    if out.exists() or any(plots.glob("regression_feature_selection_*.png")):
        parser.error("Outputs already exist. Specify a fresh --output-root to avoid replacement.")
    tables, C = run_experiments()
    out.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, mode="x")
    with (out / "reproducibility.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata(C), stream, indent=2)
        stream.write("\n")
    figures(tables, plots)
    print(tables["test_metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
