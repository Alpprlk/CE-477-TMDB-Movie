
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)

SEED = 42
sys.setrecursionlimit(20000)
BASE = Path(__file__).resolve().parent
OUT = BASE / "clustering_out"
FIG = BASE / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
          "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True})

data = pd.read_csv(OUT / "clustering_data.csv")
FEATURES = ["log_budget", "log_revenue", "runtime", "release_year",
            "vote_average", "log_vote_count", "log_popularity"]
LABELS = {"log_budget": "log10 budget", "log_revenue": "log10 revenue",
          "runtime": "runtime", "release_year": "release year",
          "vote_average": "vote average", "log_vote_count": "log10 vote count",
          "log_popularity": "log10 popularity"}
X = data[[f + "_z" for f in FEATURES]].to_numpy()
n, d = X.shape
print(f"Hierarchical clustering data: {n} films x {d} features")

prev = pd.read_csv(OUT / "cluster_labels.csv")
km_labels = prev["kmeans"].to_numpy()
db_labels = prev["dbscan"].to_numpy()

P = PCA(n_components=2, random_state=SEED).fit(X)
Pxy = P.transform(X)
pc_var = P.explained_variance_ratio_

dist = pdist(X, metric="euclidean")
METHODS = {"single": "Single linkage", "complete": "Complete linkage"}
Z = {m: linkage(dist, method=m) for m in METHODS}

coph = {}
for m in METHODS:
    c, _ = cophenet(Z[m], dist)
    coph[m] = float(c)
    print(f"{METHODS[m]}: cophenetic correlation = {c:.4f}, "
          f"last merge height = {Z[m][-1, 2]:.3f}")

K = 4
rows = []
for m in METHODS:
    for k in range(2, 11):
        lab = fcluster(Z[m], t=k, criterion="maxclust")
        sizes = np.sort(np.bincount(lab)[1:])[::-1]
        rows.append({"linkage": m, "k": k,
                     "silhouette": silhouette_score(X, lab),
                     "davies_bouldin": davies_bouldin_score(X, lab),
                     "calinski_harabasz": calinski_harabasz_score(X, lab),
                     "largest_cluster": int(sizes[0]),
                     "smallest_cluster": int(sizes[-1]),
                     "n_clusters_below_1pct": int((sizes < 0.01 * n).sum())})
scan = pd.DataFrame(rows)
scan.to_csv(OUT / "hier_k_selection.csv", index=False)
print("\nCluster-count scan\n", scan.round(3).to_string(index=False))

labels, summaries = {}, {}
for m in METHODS:
    raw = fcluster(Z[m], t=K, criterion="maxclust")

    order = pd.Series(raw).value_counts().index
    mp = {old: new for new, old in enumerate(order)}
    lab = np.array([mp[c] for c in raw])
    labels[m] = lab

    sizes = pd.Series(lab).value_counts().sort_index()
    cent_z = pd.DataFrame(X, columns=FEATURES).groupby(lab).mean()
    cent_z.index.name = "cluster"
    orig = pd.DataFrame({
        "size": sizes,
        "share_pct": 100 * sizes / n,
        "budget_musd": 10 ** data.groupby(lab)["log_budget"].mean() / 1e6,
        "revenue_musd": 10 ** data.groupby(lab)["log_revenue"].mean() / 1e6,
        "runtime_min": data.groupby(lab)["runtime"].mean(),
        "release_year": data.groupby(lab)["release_year"].mean(),
        "vote_average": data.groupby(lab)["vote_average"].mean(),
        "vote_count": 10 ** data.groupby(lab)["log_vote_count"].mean() - 1,
        "popularity": 10 ** data.groupby(lab)["log_popularity"].mean() - 1,
    }).round(2)
    orig.index.name = "cluster"
    cent_z.round(3).to_csv(OUT / f"hier_{m}_centroids_standardized.csv")
    orig.to_csv(OUT / f"hier_{m}_cluster_profile.csv")

    ct = pd.crosstab(pd.Series(km_labels, name="kmeans"), pd.Series(lab, name=m))
    ct.to_csv(OUT / f"hier_{m}_vs_kmeans_crosstab.csv")
    sil = silhouette_score(X, lab)
    summaries[m] = {
        "sizes": {int(k): int(v) for k, v in sizes.items()},
        "silhouette": float(sil),
        "davies_bouldin": float(davies_bouldin_score(X, lab)),
        "calinski_harabasz": float(calinski_harabasz_score(X, lab)),
        "ari_vs_kmeans": float(adjusted_rand_score(km_labels, lab)),
        "cut_height": float((Z[m][-K, 2] + Z[m][-K + 1, 2]) / 2),
        "cophenetic_corr": coph[m],
    }
    print(f"\n{METHODS[m]} cut at k={K}: sizes {summaries[m]['sizes']}, "
          f"silhouette {sil:.4f}, ARI vs K-Means {summaries[m]['ari_vs_kmeans']:.4f}")
    print("Centroids (z-scores)\n", cent_z.round(2).to_string())
    print("Profile (original units)\n", orig.to_string())
    print("K-Means x", m, "\n", ct.to_string())

ari_sc = float(adjusted_rand_score(labels["single"], labels["complete"]))
noise = db_labels == -1
single_small = labels["single"] != 0
extra = {
    "ari_single_vs_complete": ari_sc,
    "dbscan_noise_in_single_small_clusters_pct":
        float(100 * single_small[noise].mean()) if single_small.any() else 0.0,
    "dbscan_noise_pct_overall": float(100 * noise.mean()),
}
print("\nARI single vs complete:", round(ari_sc, 4), extra)

small_films = data.loc[single_small, ["title", "log_budget", "log_revenue", "runtime",
                                      "release_year", "vote_average", "log_vote_count",
                                      "log_popularity"]].copy()
small_films["single_cluster"] = labels["single"][single_small]
small_films["dbscan_label"] = db_labels[single_small]
small_films.to_csv(OUT / "hier_single_small_clusters_films.csv", index=False)
print("Films outside the largest single-linkage cluster:\n",
      small_films[["title", "single_cluster", "dbscan_label"]].to_string(index=False))

def draw_dendrogram(ax, m, p=40, show_cut=True):
    dn = dendrogram(Z[m], truncate_mode="lastp", p=p, ax=ax, no_labels=True,
                    color_threshold=0, above_threshold_color="#257de0",
                    leaf_rotation=90, show_leaf_counts=False)

    sizes = []
    for leaf in dn["leaves"]:
        sizes.append(1 if leaf < n else int(Z[m][leaf - n, 3]))
    xt = 10 * np.arange(len(sizes)) + 5
    for x, s in zip(xt, sizes):
        if s >= 1:
            ax.text(x, -0.005 * Z[m][-1, 2], str(s), rotation=90, ha="center",
                    va="top", fontsize=5.5, color="#555555")
    if show_cut:
        h = summaries[m]["cut_height"]
        ax.axhline(h, color="#ec4647", ls="--", lw=1.2)
        ax.text(ax.get_xlim()[1], h, f" cut for k={K}", color="#ec4647",
                fontsize=8, va="bottom", ha="right")
    ax.set_xticks([])
    ax.set_ylabel("merge distance (Euclidean, z-scores)")
    ax.grid(axis="x", visible=False)

for m in METHODS:
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    draw_dendrogram(ax, m)
    ax.set_title(f"Dendrogram, {METHODS[m].lower()} "
                 f"(truncated to 40 leaves; numbers = films per leaf)")
    fig.tight_layout()
    fig.savefig(FIG / f"clustering_hier_dendrogram_{m}.png", dpi=200)
    plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, m in zip(axes, METHODS):
    dendrogram(Z[m], no_labels=True, ax=ax, color_threshold=0,
               above_threshold_color="#257de0", no_plot=False)
    ax.set_xticks([])
    ax.axhline(summaries[m]["cut_height"], color="#ec4647", ls="--", lw=1.2)
    ax.set_title(f"{METHODS[m]}: all {n:,} films")
    ax.set_ylabel("merge distance")
    ax.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(FIG / "clustering_hier_dendrogram_full.png", dpi=200)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharex=True, sharey=True)
for ax, m in zip(axes, METHODS):
    lab = labels[m]
    for c in range(K):
        mk = lab == c
        big = mk.sum() > 0.01 * n
        ax.scatter(Pxy[mk, 0], Pxy[mk, 1], s=9 if big else 38, color=COLORS[c],
                   alpha=0.55 if big else 0.95, lw=0 if big else 0.8,
                   edgecolor=None if big else "#191919",
                   marker="o", label=f"cluster {c} (n={mk.sum():,})",
                   zorder=2 if big else 4)
    ax.set(xlabel=f"PC1 ({pc_var[0] * 100:.1f}% of variance)",
           title=f"{METHODS[m]} (k={K}, silhouette {summaries[m]['silhouette']:.2f})")
    ax.legend(fontsize=7.5, frameon=False, loc="best", markerscale=1.4)
axes[0].set_ylabel(f"PC2 ({pc_var[1] * 100:.1f}% of variance)")
fig.tight_layout()
fig.savefig(FIG / "clustering_hier_pca.png", dpi=200)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(8, 2.9))
for i, m in enumerate(METHODS):
    s = scan[scan["linkage"] == m]
    axes[0].plot(s["k"], s["silhouette"], color=COLORS[i], lw=2, marker="o", ms=4,
                 label=METHODS[m])
    axes[1].plot(s["k"], s["largest_cluster"] / n * 100, color=COLORS[i], lw=2,
                 marker="o", ms=4, label=METHODS[m])
axes[0].set(xlabel="number of clusters $k$", ylabel="mean silhouette",
            title="(a) Silhouette score")
axes[1].set(xlabel="number of clusters $k$", ylabel="largest cluster (% of films)",
            title="(b) Share of the largest cluster")
for a in axes:
    a.axvline(K, color="#666666", ls="--", lw=1)
    a.set_xticks(range(2, 11))
axes[1].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "clustering_hier_k_selection.png", dpi=200)
plt.close(fig)

from matplotlib.colors import LinearSegmentedColormap
div = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#d05a14"])
cz = pd.DataFrame(X, columns=FEATURES).groupby(labels["complete"]).mean().to_numpy()
fig, ax = plt.subplots(figsize=(6.4, 2.5))
vmax = np.abs(cz).max()
im = ax.imshow(cz, cmap=div, vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(range(d), [LABELS[f] for f in FEATURES], rotation=25, ha="right")
ax.set_yticks(range(K), [f"C{c} (n={(labels['complete'] == c).sum():,})" for c in range(K)])
ax.grid(False)
for i in range(K):
    for j in range(d):
        v = cz[i, j]
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(v) > 0.65 * vmax else "#191919")
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cb.set_label("centroid z-score", fontsize=8)
ax.set_title("Complete-linkage cluster centroids (standardized units)")
fig.tight_layout()
fig.savefig(FIG / "clustering_hier_centroids_complete.png", dpi=200)
plt.close(fig)

pd.DataFrame({"id": data["id"], "title": data["title"],
              "single": labels["single"], "complete": labels["complete"]}).to_csv(
    OUT / "hier_cluster_labels.csv", index=False)
json.dump({"n_films": int(n), "k": K, "summaries": summaries, **extra},
          open(OUT / "clustering2_results.json", "w"), indent=2)
print("\nSaved results to", OUT, "and figures to", FIG)
