"""CE 477 Assignment #3 - Clustering Part I: K-Means and DBSCAN.

Descriptive clustering of TMDB movies on standardized numeric attributes.
Popularity, vote count and vote average are allowed here because the goal is
to describe natural groups of released films, not to predict before release.

Input : data/tmdb_5000_movies.csv
Output: clustering_out/*.csv, clustering_out/clustering1_results.json,
        figures/clustering_*.png

The prepared, standardized matrix is saved to clustering_out/clustering_data.csv
so that other clustering methods (e.g. hierarchical) can use exactly the same data.
"""
import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEED = 42
BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "clustering_out"
FIG = BASE / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# fixed categorical order (colorblind-validated palette); noise is always gray
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
          "#008a17", "#6a4ce2", "#ec4647"]
NOISE_COLOR = "#9c9c9c"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True})

# ======================================================================
# 1. DATA PREPARATION
# ======================================================================
movies = pd.read_csv(DATA / "tmdb_5000_movies.csv")
movies["release_year"] = pd.to_datetime(movies["release_date"], errors="coerce").dt.year
movies["genre_list"] = movies["genres"].apply(
    lambda s: [g["name"] for g in ast.literal_eval(s)])

# Same filter as the regression part: budget and revenue of at least 10,000 USD
# (zeros = missing, smaller values are suspicious). Zero runtime = missing.
df = movies[(movies["budget"] >= 10_000) & (movies["revenue"] >= 10_000)
            & (movies["runtime"] > 0) & movies["release_year"].notna()
            & (movies["vote_count"] > 0)].copy()

# Right-skewed attributes are log-transformed before standardization so that
# a handful of blockbusters do not dominate the Euclidean distances.
df["log_budget"] = np.log10(df["budget"])
df["log_revenue"] = np.log10(df["revenue"])
df["log_vote_count"] = np.log10(df["vote_count"] + 1)
df["log_popularity"] = np.log10(df["popularity"] + 1)

FEATURES = ["log_budget", "log_revenue", "runtime", "release_year",
            "vote_average", "log_vote_count", "log_popularity"]
LABELS = {"log_budget": "log10 budget", "log_revenue": "log10 revenue",
          "runtime": "runtime", "release_year": "release year",
          "vote_average": "vote average", "log_vote_count": "log10 vote count",
          "log_popularity": "log10 popularity"}

scaler = StandardScaler()
X = scaler.fit_transform(df[FEATURES])
n, d = X.shape
print(f"Clustering data: {n} films x {d} features")

prepared = df[["id", "title"] + FEATURES].copy()
prepared[[f + "_z" for f in FEATURES]] = X
prepared.to_csv(OUT / "clustering_data.csv", index=False)

# 2-D PCA projection, used only for plotting
pca = PCA(n_components=2, random_state=SEED)
P = pca.fit_transform(X)
pc_var = pca.explained_variance_ratio_

# genre one-hot, used only to interpret clusters (not as clustering input)
genres = sorted({g for gl in df["genre_list"] for g in gl})
G = pd.DataFrame({g: df["genre_list"].apply(lambda gl, g=g: int(g in gl)) for g in genres},
                 index=df.index)


def profile(labels):
    """Size, mean of the original attributes and top genres for each cluster."""
    t = df.assign(cluster=labels)
    prof = t.groupby("cluster").agg(
        size=("id", "size"),
        budget_median_musd=("budget", lambda s: s.median() / 1e6),
        revenue_median_musd=("revenue", lambda s: s.median() / 1e6),
        runtime_mean=("runtime", "mean"),
        release_year_mean=("release_year", "mean"),
        vote_average_mean=("vote_average", "mean"),
        vote_count_median=("vote_count", "median"),
        popularity_median=("popularity", "median"),
    )
    prof["share_pct"] = 100 * prof["size"] / len(t)
    gshare = G.assign(cluster=labels).groupby("cluster").mean() * 100
    top = gshare.apply(lambda r: ", ".join(f"{g} {v:.0f}%" for g, v in
                                           r.sort_values(ascending=False).head(3).items()),
                       axis=1)
    prof["top_genres"] = top
    return prof.round(2), gshare.round(1)


# ======================================================================
# 2. K-MEANS: choosing k
# ======================================================================
k_range = range(2, 11)
k_rows = []
for k in k_range:
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
    k_rows.append({"k": k, "inertia": km.inertia_,
                   "silhouette": silhouette_score(X, km.labels_),
                   "davies_bouldin": davies_bouldin_score(X, km.labels_),
                   "calinski_harabasz": calinski_harabasz_score(X, km.labels_)})
k_scan = pd.DataFrame(k_rows)
k_scan.to_csv(OUT / "kmeans_k_selection.csv", index=False)
print("\nK-Means model selection\n", k_scan.round(4).to_string(index=False))

K = 4  # chosen from the elbow and silhouette analysis (see report)
kmeans = KMeans(n_clusters=K, n_init=50, random_state=SEED).fit(X)
km_raw = kmeans.labels_

# Relabel clusters by median revenue (0 = lowest) so names are stable across runs
order = df.assign(c=km_raw).groupby("c")["revenue"].median().sort_values().index
remap = {old: new for new, old in enumerate(order)}
km_labels = np.array([remap[c] for c in km_raw])
centers_z = kmeans.cluster_centers_[list(order)]
centers_orig = pd.DataFrame(scaler.inverse_transform(centers_z), columns=FEATURES)
centers_orig.index.name = "cluster"
centers_readable = pd.DataFrame({
    "budget_musd": 10 ** centers_orig["log_budget"] / 1e6,
    "revenue_musd": 10 ** centers_orig["log_revenue"] / 1e6,
    "runtime_min": centers_orig["runtime"],
    "release_year": centers_orig["release_year"],
    "vote_average": centers_orig["vote_average"],
    "vote_count": 10 ** centers_orig["log_vote_count"] - 1,
    "popularity": 10 ** centers_orig["log_popularity"] - 1,
}).round(2)
centers_z_df = pd.DataFrame(centers_z, columns=FEATURES).round(3)
centers_z_df.index.name = "cluster"

km_prof, km_genres = profile(km_labels)
km_sil = silhouette_score(X, km_labels)
centers_readable.to_csv(OUT / "kmeans_centroids.csv")
centers_z_df.to_csv(OUT / "kmeans_centroids_standardized.csv")
km_prof.to_csv(OUT / "kmeans_cluster_profile.csv")
km_genres.to_csv(OUT / "kmeans_genre_share.csv")
print(f"\nK-Means (k={K}) silhouette = {km_sil:.4f}")
print("Centroids (original units)\n", centers_readable.to_string())
print("Centroids (z-scores)\n", centers_z_df.to_string())
print("Profile\n", km_prof.to_string())

# stability check: different random initialisations give the same partition?
stab = [adjusted_rand_score(km_raw, KMeans(n_clusters=K, n_init=10, random_state=s).fit(X).labels_)
        for s in range(1, 11)]
print(f"ARI vs. 10 other seeds: min {min(stab):.4f}, mean {np.mean(stab):.4f}")

# ======================================================================
# 3. DBSCAN: choosing eps and min_samples
# ======================================================================
MIN_SAMPLES = 2 * d  # common rule of thumb: 2 x number of dimensions
nn = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X)
kdist = np.sort(nn.kneighbors(X)[0][:, -1])

# Knee of the sorted k-distance curve (chord / "kneedle" method): the point
# farthest below the straight line joining the ends of the curve. The top 1% of
# distances (extreme outliers, up to ~8) is clipped so it does not flatten the curve.
y_k = kdist[: int(len(kdist) * 0.99)]
x_k = np.linspace(0, 1, len(y_k))
knee_idx = int(np.argmax(x_k - (y_k - y_k[0]) / (y_k[-1] - y_k[0])))
knee_eps = float(y_k[knee_idx])
print(f"\nKnee of the {MIN_SAMPLES}-distance curve: film #{knee_idx}, distance {knee_eps:.3f}")

db_rows = []
for ms in (7, MIN_SAMPLES, 21):
    for eps in np.round(np.arange(0.6, 2.05, 0.1), 2):
        lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
        n_cl = len(set(lab)) - (-1 in lab)
        sizes = pd.Series(lab[lab != -1]).value_counts().tolist()
        mask = lab != -1
        sil = silhouette_score(X[mask], lab[mask]) if n_cl >= 2 else np.nan
        db_rows.append({"min_samples": ms, "eps": eps, "n_clusters": n_cl,
                        "n_noise": int((lab == -1).sum()),
                        "noise_pct": 100 * (lab == -1).mean(),
                        "largest_cluster": sizes[0] if sizes else 0,
                        "silhouette_non_noise": sil})
db_scan = pd.DataFrame(db_rows)
db_scan.to_csv(OUT / "dbscan_parameter_scan.csv", index=False)
print("\nDBSCAN parameter scan\n", db_scan.round(3).to_string(index=False))

EPS = round(knee_eps, 1)  # knee of the k-distance curve (= 1.2)
db_labels = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit_predict(X)
noise = db_labels == -1
db_sizes = pd.Series(db_labels).value_counts().sort_index()
db_prof, db_genres = profile(db_labels)
db_prof.to_csv(OUT / "dbscan_cluster_profile.csv")
print(f"\nDBSCAN eps={EPS}, min_samples={MIN_SAMPLES}")
print("Sizes\n", db_sizes.to_string())
print("Profile\n", db_prof.to_string())

# ---- noise analysis ----
# Which attributes make a film noise? Compare z-scores of noise vs core points
zdf = pd.DataFrame(X, columns=FEATURES, index=df.index)
noise_cmp = pd.DataFrame({
    "mean_z_clustered": zdf[~noise].mean(),
    "mean_z_noise": zdf[noise].mean(),
    "mean_abs_z_clustered": zdf[~noise].abs().mean(),
    "mean_abs_z_noise": zdf[noise].abs().mean(),
    "share_noise_beyond_2sd_pct": (zdf[noise].abs() > 2).mean() * 100,
    "share_clustered_beyond_2sd_pct": (zdf[~noise].abs() > 2).mean() * 100,
}).round(3)
noise_cmp.to_csv(OUT / "dbscan_noise_vs_clustered.csv")
max_abs_z = zdf.abs().max(axis=1)
dominant = zdf.abs().idxmax(axis=1)
noise_reason = dominant[noise].map(LABELS).value_counts()
print("\nNoise vs clustered (z-scores)\n", noise_cmp.to_string())
print("Most extreme attribute of noise films\n", noise_reason.to_string())
print(f"Noise films with |z|>2 in at least one attribute: "
      f"{(max_abs_z[noise] > 2).mean() * 100:.1f}%  (clustered: "
      f"{(max_abs_z[~noise] > 2).mean() * 100:.1f}%)")

noise_films = df.loc[noise, ["title", "release_year", "budget", "revenue", "runtime",
                             "vote_average", "vote_count", "popularity"]].copy()
noise_films["most_extreme_attribute"] = dominant[noise].map(LABELS)
noise_films["max_abs_z"] = max_abs_z[noise].round(2)
noise_films = noise_films.sort_values("max_abs_z", ascending=False)
noise_films.to_csv(OUT / "dbscan_noise_films.csv", index=False)
print("Most extreme noise films\n", noise_films.head(15).to_string(index=False))

# relation between the two partitions
ct = pd.crosstab(pd.Series(km_labels, name="kmeans"), pd.Series(db_labels, name="dbscan"))
ct.to_csv(OUT / "kmeans_vs_dbscan_crosstab.csv")
noise_by_km = pd.Series(noise).groupby(km_labels).mean() * 100
print("\nK-Means x DBSCAN\n", ct.to_string())
print("Noise share in each K-Means cluster (%)\n", noise_by_km.round(2).to_string())

# ======================================================================
# 4. FIGURES
# ======================================================================
KM_NAMES = {i: f"C{i}" for i in range(K)}

# (a) k selection: elbow + silhouette (two separate panels, never a dual axis)
fig, ax = plt.subplots(1, 2, figsize=(8, 2.9))
ax[0].plot(k_scan["k"], k_scan["inertia"], color=COLORS[0], lw=2, marker="o", ms=5)
ax[0].set(xlabel="number of clusters $k$", ylabel="inertia (within-cluster SS)",
          title="(a) Elbow curve")
ax[1].plot(k_scan["k"], k_scan["silhouette"], color=COLORS[0], lw=2, marker="o", ms=5)
ax[1].set(xlabel="number of clusters $k$", ylabel="mean silhouette",
          title="(b) Silhouette score")
for a in ax:
    a.axvline(K, color="#666666", ls="--", lw=1)
    a.set_xticks(list(k_range))
ax[1].annotate(f"chosen k = {K}", xy=(K, k_scan.set_index("k").loc[K, "silhouette"]),
               xytext=(K + 0.6, k_scan["silhouette"].max()), fontsize=8, color="#191919")
fig.tight_layout()
fig.savefig(FIG / "clustering_kmeans_k_selection.png", dpi=200)
plt.close(fig)

# (b) PCA scatter of K-Means clusters with centroids
fig, ax = plt.subplots(figsize=(5.2, 4.2))
cp = pca.transform(centers_z)
for c in range(K):
    m = km_labels == c
    ax.scatter(P[m, 0], P[m, 1], s=9, color=COLORS[c], alpha=0.55, lw=0,
               label=f"{KM_NAMES[c]} (n={m.sum():,})")
ax.scatter(cp[:, 0], cp[:, 1], s=140, marker="X", color="#191919",
           edgecolor="white", lw=1.5, label="centroid", zorder=5)
ax.set(xlabel=f"PC1 ({pc_var[0] * 100:.1f}% of variance)",
       ylabel=f"PC2 ({pc_var[1] * 100:.1f}% of variance)",
       title=f"K-Means clusters (k={K}) in the first two principal components")
ax.legend(fontsize=7.5, markerscale=1.6, frameon=False, loc="best")
fig.tight_layout()
fig.savefig(FIG / "clustering_kmeans_pca.png", dpi=200)
plt.close(fig)

# (c) centroid heat map (z-scores, diverging blue-gray-orange)
from matplotlib.colors import LinearSegmentedColormap
div = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#d05a14"])
fig, ax = plt.subplots(figsize=(6.4, 2.5))
vmax = np.abs(centers_z).max()
im = ax.imshow(centers_z, cmap=div, vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(range(d), [LABELS[f] for f in FEATURES], rotation=25, ha="right")
ax.set_yticks(range(K), [f"{KM_NAMES[c]} (n={(km_labels == c).sum():,})" for c in range(K)])
ax.grid(False)
for i in range(K):
    for j in range(d):
        v = centers_z[i, j]
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(v) > 0.65 * vmax else "#191919")
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cb.set_label("centroid z-score", fontsize=8)
ax.set_title("K-Means centroids (standardized units)")
fig.tight_layout()
fig.savefig(FIG / "clustering_kmeans_centroids.png", dpi=200)
plt.close(fig)

# (d) k-distance plot for eps selection
fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.plot(np.arange(n), kdist, color=COLORS[0], lw=2)
ax.axhline(EPS, color="#666666", ls="--", lw=1)
ax.scatter([knee_idx], [knee_eps], s=60, color=COLORS[1], edgecolor="white", lw=1.5, zorder=5)
ax.text(n * 0.03, EPS + 0.12, f"knee: eps = {EPS}", fontsize=8, color="#191919")
ax.set(xlabel="films sorted by distance", ylabel=f"distance to {MIN_SAMPLES}th neighbour",
       title=f"Sorted {MIN_SAMPLES}-distance graph for DBSCAN")
fig.tight_layout()
fig.savefig(FIG / "clustering_dbscan_kdistance.png", dpi=200)
plt.close(fig)

# (e) PCA scatter of DBSCAN clusters with noise
fig, ax = plt.subplots(figsize=(5.2, 4.2))
ax.scatter(P[noise, 0], P[noise, 1], s=14, marker="x", color=NOISE_COLOR, lw=0.8,
           label=f"noise (n={noise.sum():,})", zorder=3)
for i, c in enumerate(sorted(set(db_labels) - {-1})):
    m = db_labels == c
    ax.scatter(P[m, 0], P[m, 1], s=9, color=COLORS[i], alpha=0.55, lw=0,
               label=f"cluster {c} (n={m.sum():,})")
ax.set(xlabel=f"PC1 ({pc_var[0] * 100:.1f}% of variance)",
       ylabel=f"PC2 ({pc_var[1] * 100:.1f}% of variance)",
       title=f"DBSCAN (eps={EPS}, min_samples={MIN_SAMPLES}) in PCA space")
ax.legend(fontsize=7.5, markerscale=1.6, frameon=False, loc="best")
fig.tight_layout()
fig.savefig(FIG / "clustering_dbscan_pca.png", dpi=200)
plt.close(fig)

# (f) noise analysis: mean |z| per attribute, noise vs clustered
fig, ax = plt.subplots(figsize=(5.6, 3.2))
ypos = np.arange(d)
h = 0.38
ax.barh(ypos + h / 2, noise_cmp["mean_abs_z_clustered"], height=h - 0.04,
        color=COLORS[0], label=f"clustered (n={(~noise).sum():,})")
ax.barh(ypos - h / 2, noise_cmp["mean_abs_z_noise"], height=h - 0.04,
        color=COLORS[1], label=f"noise (n={noise.sum():,})")
ax.set_yticks(ypos, [LABELS[f] for f in FEATURES])
ax.invert_yaxis()
ax.set(xlabel="mean absolute z-score (distance from the average film)",
       title="Mean |z| per attribute: noise vs clustered films")
ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2,
          bbox_to_anchor=(0.5, -0.22))
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(FIG / "clustering_dbscan_noise.png", dpi=200)
plt.close(fig)

# (g) sensitivity of DBSCAN to eps (two panels: clusters and noise share)
fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
for i, ms in enumerate((7, MIN_SAMPLES, 21)):
    s = db_scan[db_scan["min_samples"] == ms]
    ax[0].plot(s["eps"], s["n_clusters"], color=COLORS[i], lw=2, marker="o", ms=4,
               label=f"min_samples={ms}")
    ax[1].plot(s["eps"], s["noise_pct"], color=COLORS[i], lw=2, marker="o", ms=4,
               label=f"min_samples={ms}")
ax[0].set(xlabel="eps", ylabel="number of clusters", title="(a) Clusters found")
ax[1].set(xlabel="eps", ylabel="noise points (%)", title="(b) Share of noise")
for a in ax:
    a.axvline(EPS, color="#666666", ls="--", lw=1)
ax[1].legend(fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "clustering_dbscan_sensitivity.png", dpi=200)
plt.close(fig)

# ======================================================================
# 5. SAVE SUMMARY
# ======================================================================
pd.DataFrame({"id": df["id"].values, "title": df["title"].values,
              "kmeans": km_labels, "dbscan": db_labels}).to_csv(
    OUT / "cluster_labels.csv", index=False)

summary = {
    "n_films": int(n), "features": FEATURES,
    "pca_variance_pc1_pc2": [float(v) for v in pc_var],
    "kmeans": {"k": K, "silhouette": float(km_sil),
               "inertia": float(kmeans.inertia_),
               "sizes": {int(k): int(v) for k, v in pd.Series(km_labels).value_counts().sort_index().items()},
               "seed_stability_ari_min": float(min(stab)),
               "seed_stability_ari_mean": float(np.mean(stab))},
    "dbscan": {"eps": EPS, "knee_distance": knee_eps, "min_samples": MIN_SAMPLES,
               "sizes": {int(k): int(v) for k, v in db_sizes.items()},
               "n_noise": int(noise.sum()), "noise_pct": float(noise.mean() * 100),
               "k_distance_percentiles_50_90_99": [float(v) for v in np.percentile(kdist, [50, 90, 99])],
               "noise_most_extreme_attribute": {k: int(v) for k, v in noise_reason.items()},
               "noise_share_with_abs_z_gt_2": float((max_abs_z[noise] > 2).mean() * 100),
               "clustered_share_with_abs_z_gt_2": float((max_abs_z[~noise] > 2).mean() * 100),
               "noise_pct_by_kmeans_cluster": {int(k): float(v) for k, v in noise_by_km.items()}},
}
json.dump(summary, open(OUT / "clustering1_results.json", "w"), indent=2)
print("\nSaved results to", OUT, "and figures to", FIG)
