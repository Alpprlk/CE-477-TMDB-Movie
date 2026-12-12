"""Mine TMDB genres and keywords with Apriori (requires mlxtend and matplotlib)."""

import ast
import csv
import json
from collections import Counter
from itertools import combinations
from math import ceil, inf
from pathlib import Path
from textwrap import fill

import matplotlib
import pandas as pd
from mlxtend.frequent_patterns import apriori
from mlxtend.preprocessing import TransactionEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


BASE_DIR = Path(__file__).resolve().parent
DATASET = "tmdb_5000_movies.csv"
OUT_DIR = BASE_DIR / "association_out"
FIGURE_DIR = BASE_DIR / "figures"
EXPECTED_MOVIES = 4803
MAX_LEN = 3
MIN_CONFIDENCE = 0.40
HIGHLIGHT_LIMIT = 6
ANALYSES = {
    "genre": (0.03, (0.02, 0.04)),
    "keyword": (0.005, (0.004, 0.0075)),
    "genre_keyword": (0.01, (0.0075, 0.015)),
}
TITLE = {
    "genre": "Genre",
    "keyword": "Keyword",
    "genre_keyword": "Genre–keyword",
}


def parse_items(cell, prefix):
    """Return distinct prefixed names and whether a nonblank cell was malformed."""
    if not cell or not cell.strip():
        return set(), False
    try:
        entries = json.loads(cell)
    except json.JSONDecodeError:
        try:
            entries = ast.literal_eval(cell)
        except (ValueError, SyntaxError):
            return set(), True
    if entries is None:
        return set(), False
    if not isinstance(entries, list):
        return set(), True

    items = set()
    malformed = False
    for entry in entries:
        name = entry.get("name") if isinstance(entry, dict) else None
        if isinstance(name, str) and name.strip():
            items.add(f"{prefix}:{name.strip()}")
        else:
            malformed = True
    return items, malformed


def load_transactions():
    dataset = BASE_DIR / DATASET
    if not dataset.is_file():
        dataset = BASE_DIR / "data" / DATASET
    transactions = []
    movie_ids = set()
    counts = Counter()
    with dataset.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if not row["id"] or row["id"] in movie_ids:
                raise ValueError(f"Missing or duplicate movie ID: {row['id']!r}")
            movie_ids.add(row["id"])
            genres, malformed_genres = parse_items(row["genres"], "genre")
            keywords, malformed_keywords = parse_items(row["keywords"], "keyword")
            transactions.append(genres | keywords)
            counts["movies_without_genres"] += not genres
            counts["movies_without_keywords"] += not keywords
            counts["movies_without_genres_or_keywords"] += not (genres or keywords)
            counts["malformed_genre_rows"] += malformed_genres
            counts["malformed_keyword_rows"] += malformed_keywords

    if len(transactions) != EXPECTED_MOVIES:
        raise ValueError(f"Expected {EXPECTED_MOVIES} movies, found {len(transactions)}.")
    return dataset, transactions, counts


def mine_itemsets(transactions):
    # A single search at the lowest support supplies all stricter experiments.
    # Remove infrequent columns using Apriori's downward closure, keeping every row.
    min_support = min(min(base, *alternatives) for base, alternatives in ANALYSES.values())
    min_count = ceil(min_support * len(transactions))
    counts = Counter(item for transaction in transactions for item in transaction)
    eligible = {item for item, count in counts.items() if count >= min_count}
    restricted = [transaction & eligible for transaction in transactions]
    if not eligible:
        return {}

    encoder = TransactionEncoder()
    encoded = encoder.fit(restricted).transform(restricted, sparse=True)
    basket = pd.DataFrame.sparse.from_spmatrix(encoded, columns=encoder.columns_)
    frequent = apriori(basket, min_support=min_support, use_colnames=True,
                       max_len=MAX_LEN, low_memory=True)
    return {
        itemset: round(support * len(transactions))
        for support, itemset in frequent.itertuples(index=False, name=None)
    }


def item_type(items):
    types = {item.split(":", 1)[0] for item in items}
    return next(iter(types)) if len(types) == 1 else "genre_keyword"


def generate_rules(itemsets, all_counts, population):
    rules = []
    for items, joint in itemsets.items():
        for size in range(1, len(items)):
            for subset in combinations(sorted(items), size):
                antecedent = frozenset(subset)
                consequent = items - antecedent
                left = all_counts[antecedent]
                right = all_counts[consequent]
                confidence = joint / left
                if confidence < MIN_CONFIDENCE or joint * population <= left * right:
                    continue
                support = joint / population
                rules.append({
                    "antecedent": tuple(sorted(antecedent)),
                    "consequent": tuple(sorted(consequent)),
                    "direction": f"{item_type(antecedent)} -> {item_type(consequent)}",
                    "antecedent_count": left,
                    "consequent_count": right,
                    "cooccurrence_count": joint,
                    "support": support,
                    "confidence": confidence,
                    "lift": (joint * population) / (left * right),
                    "leverage": (joint * population - left * right) / population**2,
                    "conviction": inf if joint == left else (1 - right / population) / (1 - confidence),
                })
    return sorted(rules, key=lambda rule: (
        -rule["leverage"], -rule["lift"], -rule["confidence"],
        rule["antecedent"], rule["consequent"],
    ))


def highlight_rules(rules, all_counts):
    """Prefer high leverage and a single conclusion with no redundant conditions."""
    highlights = []
    used_unions = set()
    selected_antecedents = {}
    for rule in rules:
        left = frozenset(rule["antecedent"])
        right = frozenset(rule["consequent"])
        union = left | right
        if len(right) != 1 or union in used_unions:
            continue
        if any(previous <= left or left <= previous
               for previous in selected_antecedents.get(right, [])):
            continue
        # With at most three items, each proper nonempty antecedent is a singleton.
        if len(left) == 2 and any(
            all_counts[frozenset({item}) | right] * rule["antecedent_count"]
            >= rule["cooccurrence_count"] * all_counts[frozenset({item})]
            for item in left
        ):
            continue
        highlights.append(rule)
        used_unions.add(union)
        selected_antecedents.setdefault(right, []).append(left)
        if len(highlights) == HIGHLIGHT_LIMIT:
            break
    return highlights


def write_csv(filename, fields, rows):
    with (OUT_DIR / filename).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_results(analysis, itemsets, rules, highlights, population):
    write_csv(f"{analysis}_itemsets.csv", ("items", "size", "count", "support"), (
        {"items": json.dumps(items, ensure_ascii=False), "size": len(items),
         "count": count, "support": count / population}
        for items, count in itemsets
    ))
    ranks = {(rule["antecedent"], rule["consequent"]): rank
             for rank, rule in enumerate(highlights, start=1)}
    write_csv(f"{analysis}_rules.csv", (
        "antecedent", "consequent", "direction", "antecedent_count",
        "consequent_count", "cooccurrence_count", "support", "confidence",
        "lift", "leverage", "conviction", "highlight_rank",
    ), (
        {**rule, "antecedent": json.dumps(rule["antecedent"], ensure_ascii=False),
         "consequent": json.dumps(rule["consequent"], ensure_ascii=False),
         "highlight_rank": ranks.get((rule["antecedent"], rule["consequent"]), "")}
        for rule in rules
    ))


def item_label(items, show_type=False):
    names = []
    for item in items:
        prefix, name = item.split(":", 1)
        names.append(f"{name} ({prefix})" if show_type else name)
    return " + ".join(names)


def plot_genre_itemsets(itemsets, population):
    fig, axes = plt.subplots(1, MAX_LEN, figsize=(11, 4.2), layout="constrained",
                             sharex=True)
    upper_support = itemsets[0][1] / population if itemsets else 0
    for size, ax in enumerate(axes, start=1):
        top = [(items, count) for items, count in itemsets if len(items) == size][:5]
        labels = [fill(item_label(items), 27) for items, _ in top]
        supports = [count / population for _, count in top]
        bars = ax.barh(labels, supports, color="tab:blue")
        ax.bar_label(bars, labels=[f"{support:.1%}" for support in supports],
                     padding=3, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, max(upper_support * 1.25, 0.1))
        ax.set_title(f"{size} genre" if size == 1 else f"{size} genres")
        ax.set_xlabel("Support")
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.tick_params(axis="y", labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Most frequent genre itemsets by size")
    fig.savefig(FIGURE_DIR / "association_genre_itemsets.png", dpi=200)
    plt.close(fig)


def plot_rules(analysis, highlights):
    fig, (ax, metrics) = plt.subplots(
        1, 2, figsize=(9.5, 3.8), layout="constrained",
        sharey=True, gridspec_kw={"width_ratios": (2.3, 1)},
    )
    label_types = analysis == "genre_keyword"
    labels = [
        fill(f"{item_label(rule['antecedent'], label_types)} → "
             f"{item_label(rule['consequent'], label_types)}", 40)
        for rule in highlights
    ]
    positions = range(len(highlights))
    ax.barh(positions, [rule["lift"] - 1 for rule in highlights], left=1, color="tab:blue")
    ax.set_yticks(positions, labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(left=1)
    ax.set_xlabel("Lift (1 = independence)")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    metrics.set_axis_off()
    for x, title, field, fmt in (
        (0.16, "Lift", "lift", ".2f"),
        (0.48, "Conf.", "confidence", ".1%"),
        (0.84, "Movies", "cooccurrence_count", ",d"),
    ):
        metrics.text(x, 1, title, ha="center", va="bottom", fontweight="bold",
                     transform=metrics.transAxes, fontsize=9)
        for index, rule in enumerate(highlights):
            metrics.text(x, index, format(rule[field], fmt), ha="center", va="center",
                         transform=metrics.get_yaxis_transform(), fontsize=9)
    if not highlights:
        ax.text(0.5, 0.5, "No qualifying rules", transform=ax.transAxes, ha="center")
    fig.suptitle(f"{TITLE[analysis]} association rules")
    fig.savefig(FIGURE_DIR / f"association_{analysis}_rules.png", dpi=200)
    plt.close(fig)


def main():
    dataset, transactions, coverage = load_transactions()
    population = len(transactions)
    all_counts = mine_itemsets(transactions)
    OUT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)

    summary = {
        "dataset": dataset.relative_to(BASE_DIR).as_posix(),
        "algorithm": "mlxtend Apriori",
        "transactions": population,
        **coverage,
        "max_itemset_size": MAX_LEN,
        "min_confidence": MIN_CONFIDENCE,
        "lift_filter": "> 1",
        "cross_type_scope": "Mixed genre-keyword itemsets and all directional splits.",
        "highlight_selection": "Ranked by leverage. Highlights have one consequent item, "
        "one rule per union, and no nested antecedents for the same consequent. "
        "Added conditions must improve confidence.",
        "analyses": {},
    }
    sensitivity = []
    for analysis, (baseline, alternatives) in ANALYSES.items():
        group = {items: count for items, count in all_counts.items()
                 if item_type(items) == analysis}
        for min_support in sorted((baseline, *alternatives)):
            min_count = ceil(min_support * population)
            frequent = {items: count for items, count in group.items() if count >= min_count}
            rules = generate_rules(frequent, all_counts, population)
            result = {
                "min_support": min_support,
                "min_cooccurrence_count": min_count,
                "frequent_itemsets": len(frequent),
                "itemsets_size_1": sum(len(items) == 1 for items in frequent),
                "itemsets_size_2": sum(len(items) == 2 for items in frequent),
                "itemsets_size_3": sum(len(items) == 3 for items in frequent),
                "positive_rules": len(rules),
            }
            sensitivity.append({"analysis": analysis, "baseline": min_support == baseline,
                                **result})
            if min_support == baseline:
                itemsets = sorted(((tuple(sorted(items)), count)
                                   for items, count in frequent.items()),
                                  key=lambda entry: (-entry[1], len(entry[0]), entry[0]))
                highlights = highlight_rules(rules, all_counts)
                export_results(analysis, itemsets, rules, highlights, population)
                plot_rules(analysis, highlights)
                if analysis == "genre":
                    plot_genre_itemsets(itemsets, population)
                summary["analyses"][analysis] = {**result, "highlighted_rules": len(highlights)}

    with (OUT_DIR / "summary.json").open("w", encoding="utf-8") as output:
        json.dump(summary, output, indent=2)
        output.write("\n")
    write_csv("support_sensitivity.csv", tuple(sensitivity[0]), sensitivity)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
