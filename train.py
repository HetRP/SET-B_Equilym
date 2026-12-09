from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from wine_utils import (
    CLASS_NAMES,
    FEATURE_NAMES,
    METADATA_PATH,
    MODEL_PATH,
    N_SPLITS,
    RANDOM_STATE,
    ROOT,
    TEST_SIZE,
)

OUT = ROOT / "outputs"
FIG = OUT / "figures"
EDA = OUT / "eda"
MET = OUT / "metrics"

K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21]
N_BOOTSTRAP = 2000
SCALE_FACTOR = 1000.0

CLASS_COLORS = ["#257de0", "#f47230", "#00b894"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": INK_2, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def section(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def make_dummy() -> Pipeline:
    return Pipeline([("model", DummyClassifier(strategy="most_frequent"))])


def make_logreg() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
    ])


def make_knn(k: int, scaled: bool = True) -> Pipeline:
    steps = [("scaler", StandardScaler())] if scaled else []
    steps.append(("model", KNeighborsClassifier(n_neighbors=k)))
    return Pipeline(steps)


def run_eda(df: pd.DataFrame, target_names: list[str]) -> dict:
    section("TASK 1 | Exploratory data analysis")
    X = df[FEATURE_NAMES]
    y = df["target"]

    print(f"Dataset shape: {df.shape[0]} rows x {X.shape[1]} features (+ target)")
    print(f"Target names : {target_names}")
    print("\nFirst 10 rows:")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.head(10).to_string())
    df.head(10).to_csv(EDA / "first_10_rows.csv", index=True)

    missing = df.isna().sum()
    n_dup_rows = int(df.duplicated().sum())
    n_dup_features = int(X.duplicated().sum())
    print(f"\nMissing values (total): {int(missing.sum())}")
    print(f"Duplicate rows (incl. target): {n_dup_rows}")
    print(f"Duplicate feature vectors   : {n_dup_features}")

    counts = y.value_counts().sort_index()
    balance = pd.DataFrame({
        "class": target_names,
        "count": counts.values,
        "share_%": (100 * counts / counts.sum()).round(1).values,
    })
    print("\nCultivar balance:\n" + balance.to_string(index=False))
    balance.to_csv(EDA / "class_balance.csv", index=False)

    desc = X.describe().T
    desc.to_csv(EDA / "feature_summary.csv")
    print("\nFeature scales (min / max / std):")
    print(desc[["min", "max", "std"]].round(3).to_string())

    class_means = df.groupby("target")[FEATURE_NAMES].mean().T
    class_means.columns = target_names
    class_means.to_csv(EDA / "class_means.csv")

    f_stat, p_val = f_classif(X, y)
    sep = (pd.DataFrame({"feature": FEATURE_NAMES, "anova_F": f_stat, "p_value": p_val})
           .sort_values("anova_F", ascending=False).reset_index(drop=True))
    sep.to_csv(EDA / "feature_separability_anova.csv", index=False)
    print("\nFeatures ranked by ANOVA F (higher = better class separation):")
    print(sep.round(4).to_string(index=False))

    corr = X.corr()
    corr.to_csv(EDA / "correlation_matrix.csv")
    pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
             .stack().rename("r").reset_index()
             .rename(columns={"level_0": "feature_a", "level_1": "feature_b"}))
    pairs = pairs.reindex(pairs["r"].abs().sort_values(ascending=False).index)
    pairs.head(10).to_csv(EDA / "top_correlated_pairs.csv", index=False)
    print("\nStrongest feature correlations:")
    print(pairs.head(6).round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    bars = ax.bar(target_names, counts.values, color=CLASS_COLORS, width=0.6,
                  edgecolor="white", linewidth=2)
    for b, n, s in zip(bars, counts.values, balance["share_%"]):
        ax.text(b.get_x() + b.get_width() / 2, n + 1, f"{n}  ({s}%)",
                ha="center", va="bottom", color=INK)
    ax.set_ylabel("samples")
    ax.set_title("Cultivar balance (n = 178)")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "01_class_balance.png")
    plt.close(fig)

    dist_features = ["flavanoids", "proline", "color_intensity"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    for ax, feat in zip(axes, dist_features):
        bins = np.histogram_bin_edges(df[feat], bins=18)
        for cls, color in enumerate(CLASS_COLORS):
            vals = df.loc[df["target"] == cls, feat]
            ax.hist(vals, bins=bins, color=color, alpha=0.18)
            ax.hist(vals, bins=bins, color=color, histtype="step", linewidth=2,
                    label=f"{target_names[cls]} (median {vals.median():.2f})")
        ax.set_title(feat)
        ax.set_xlabel(f"{feat} (raw units)")
        ax.set_ylabel("samples")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Feature distributions by cultivar", fontweight="bold", y=1.03)
    fig.savefig(FIG / "02_feature_distributions.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8.4))
    short = [f.replace("od280/od315_of_diluted_wines", "od280/od315") for f in FEATURE_NAMES]
    sns.heatmap(corr, ax=ax, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                annot=True, fmt=".2f", annot_kws={"size": 7.5},
                linewidths=1, linecolor="white", square=True,
                xticklabels=short, yticklabels=short,
                cbar_kws={"label": "Pearson r", "shrink": 0.75})
    ax.set_title("Correlation heatmap of the 13 chemical features")
    ax.grid(False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.savefig(FIG / "03_correlation_heatmap.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    markers = ["o", "s", "^"]
    for cls, (color, m) in enumerate(zip(CLASS_COLORS, markers)):
        sub = df[df["target"] == cls]
        ax.scatter(sub["flavanoids"], sub["proline"], s=36, color=color, marker=m,
                   edgecolor="white", linewidth=1, label=target_names[cls])
    ax.set_xlabel("flavanoids")
    ax.set_ylabel("proline")
    ax.set_title("Flavanoids vs proline separates the cultivars")
    ax.legend(title="cultivar")
    fig.savefig(FIG / "04_flavanoids_vs_proline.png")
    plt.close(fig)

    return {
        "n_samples": int(df.shape[0]),
        "n_features": int(X.shape[1]),
        "missing_values": int(missing.sum()),
        "duplicate_rows": n_dup_rows,
        "class_counts": {n: int(c) for n, c in zip(target_names, counts.values)},
        "top_anova_features": sep.head(5)["feature"].tolist(),
        "feature_std_min_max": [float(desc["std"].min()), float(desc["std"].max())],
    }


def cv_score(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, cv) -> dict:
    res = cross_validate(pipe, X, y, cv=cv, scoring=["accuracy", "f1_macro"],
                         return_train_score=False, n_jobs=None)
    return {
        "cv_accuracy_mean": res["test_accuracy"].mean(),
        "cv_accuracy_std": res["test_accuracy"].std(ddof=1),
        "cv_f1_macro_mean": res["test_f1_macro"].mean(),
        "cv_f1_macro_std": res["test_f1_macro"].std(ddof=1),
        "fold_accuracy": np.round(res["test_accuracy"], 4).tolist(),
        "fold_f1_macro": np.round(res["test_f1_macro"], 4).tolist(),
    }


def pick_best(rows: list[dict]) -> dict:
    return sorted(rows, key=lambda r: (-round(r["cv_f1_macro_mean"], 6),
                                       round(r["cv_f1_macro_std"], 6),
                                       -r.get("k", 0)))[0]


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, seed: int = RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, f1s = [], []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        accs.append(accuracy_score(y_true[idx], y_pred[idx]))
        f1s.append(f1_score(y_true[idx], y_pred[idx], average="macro",
                            labels=[0, 1, 2], zero_division=0))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return q(accs), q(f1s)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(min(1.0, centre + half))


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                linewidths=2, linecolor="white", annot_kws={"size": 13},
                xticklabels=[f"pred {c}" for c in CLASS_NAMES],
                yticklabels=[f"true {c}" for c in CLASS_NAMES])
    ax.set_xlabel("Predicted cultivar")
    ax.set_ylabel("True cultivar")
    ax.set_title(title)
    ax.grid(False)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    for d in (FIG, EDA, MET, MODEL_PATH.parent):
        d.mkdir(parents=True, exist_ok=True)

    data = load_wine(as_frame=True)
    assert list(data.feature_names) == FEATURE_NAMES, "feature order drifted"
    target_names = [str(t) for t in data.target_names]
    assert target_names == CLASS_NAMES
    df = data.frame.copy()

    eda_summary = run_eda(df, target_names)

    section("TASK 2 | Stratified 80/20 split")
    X, y = df[FEATURE_NAMES], df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    split_tbl = pd.DataFrame({
        "train": y_train.value_counts().sort_index().values,
        "test": y_test.value_counts().sort_index().values,
    }, index=CLASS_NAMES)
    print(f"train = {len(X_train)} rows, test = {len(X_test)} rows")
    print(split_tbl.to_string())
    split_tbl.to_csv(MET / "split_class_counts.csv")

    demo = make_logreg().fit(X_train, y_train)
    mu_fit = demo.named_steps["scaler"].mean_
    assert np.allclose(mu_fit, X_train.mean().values), "scaler saw non-train data"
    assert not np.allclose(mu_fit, X.mean().values)
    print("Check passed: StandardScaler mean_ equals the TRAINING-set mean "
          "(not the full-data mean).")

    section("TASK 3 | 5-fold stratified CV on the training set")
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows: list[dict] = []

    rows.append({"model": "Dummy (most_frequent)", "family": "dummy", "scaled": False,
                 **cv_score(make_dummy(), X_train, y_train, cv)})
    rows.append({"model": "Logistic Regression (scaled)", "family": "logreg",
                 "scaled": True, **cv_score(make_logreg(), X_train, y_train, cv)})
    for scaled in (True, False):
        for k in K_VALUES:
            tag = "scaled" if scaled else "UNSCALED"
            rows.append({"model": f"KNN k={k} ({tag})", "family": "knn", "k": k,
                         "scaled": scaled,
                         **cv_score(make_knn(k, scaled), X_train, y_train, cv)})

    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(MET / "cv_results.csv", index=False)
    show = ["model", "cv_accuracy_mean", "cv_accuracy_std",
            "cv_f1_macro_mean", "cv_f1_macro_std"]
    print(cv_df[show].round(4).to_string(index=False))

    best_knn = pick_best([r for r in rows if r["family"] == "knn" and r["scaled"]])
    best_knn_unscaled = pick_best([r for r in rows if r["family"] == "knn" and not r["scaled"]])
    logreg_row = next(r for r in rows if r["family"] == "logreg")
    dummy_row = next(r for r in rows if r["family"] == "dummy")
    print(f"\nBest scaled KNN by CV macro F1  : k={best_knn['k']}")
    print(f"Best UNSCALED KNN by CV macro F1: k={best_knn_unscaled['k']}")

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for scaled, color, label in ((True, CLASS_COLORS[0], "KNN + StandardScaler"),
                                 (False, CLASS_COLORS[1], "KNN on raw features")):
        sub = cv_df[(cv_df["family"] == "knn") & (cv_df["scaled"] == scaled)]
        m, s = sub["cv_f1_macro_mean"].values, sub["cv_f1_macro_std"].values
        ax.fill_between(sub["k"], m - s, m + s, color=color, alpha=0.12, linewidth=0)
        ax.plot(sub["k"], m, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", label=label)
        ax.annotate(label, (sub["k"].iloc[-1], m[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.axhline(dummy_row["cv_f1_macro_mean"], color=INK_2, linestyle="--", linewidth=1)
    ax.text(K_VALUES[0], dummy_row["cv_f1_macro_mean"] + 0.015,
            "Dummy baseline", color=INK_2, fontsize=9)
    ax.set_xticks(K_VALUES)
    ax.set_xlabel("n_neighbors (k)")
    ax.set_ylabel("CV macro F1 (mean ± 1 sd, 5 folds)")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, K_VALUES[-1] + 9)
    ax.set_title("KNN: effect of k and of feature scaling")
    ax.legend(loc="lower right")
    fig.savefig(FIG / "05_knn_k_curve_scaled_vs_unscaled.png")
    plt.close(fig)

    section("TASK 4 | Held-out test evaluation (used once, after CV)")
    finalists = {
        "Dummy (most_frequent)": (make_dummy(), dummy_row),
        "Logistic Regression (scaled)": (make_logreg(), logreg_row),
        f"KNN k={best_knn['k']} (scaled)": (make_knn(best_knn["k"]), best_knn),
        f"KNN k={best_knn_unscaled['k']} (UNSCALED)":
            (make_knn(best_knn_unscaled["k"], scaled=False), best_knn_unscaled),
    }

    test_rows, fitted, reports, errors = [], {}, {}, []
    for name, (pipe, cv_row) in finalists.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)
        acc = accuracy_score(y_test, pred)
        f1m = f1_score(y_test, pred, average="macro", zero_division=0)
        prec, rec, f1c, sup = precision_recall_fscore_support(
            y_test, pred, labels=[0, 1, 2], zero_division=0)
        (acc_lo, acc_hi), (f1_lo, f1_hi) = bootstrap_ci(y_test.values, pred)
        n_correct = int((pred == y_test.values).sum())
        w_lo, w_hi = wilson_interval(n_correct, len(y_test))
        row = {
            "model": name,
            "cv_f1_macro_mean": cv_row["cv_f1_macro_mean"],
            "cv_f1_macro_std": cv_row["cv_f1_macro_std"],
            "cv_accuracy_mean": cv_row["cv_accuracy_mean"],
            "test_accuracy": acc,
            "test_accuracy_wilson95": f"[{w_lo:.3f}, {w_hi:.3f}]",
            "test_accuracy_boot95": f"[{acc_lo:.3f}, {acc_hi:.3f}]",
            "test_f1_macro": f1m,
            "test_f1_macro_boot95": f"[{f1_lo:.3f}, {f1_hi:.3f}]",
            "test_errors": len(y_test) - n_correct,
        }
        for i, c in enumerate(CLASS_NAMES):
            row[f"precision_{c}"] = prec[i]
            row[f"recall_{c}"] = rec[i]
            row[f"f1_{c}"] = f1c[i]
        test_rows.append(row)

        rep = classification_report(y_test, pred, target_names=CLASS_NAMES,
                                    digits=3, zero_division=0)
        cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])
        reports[name] = {"report": rep, "cm": cm}
        print(f"\n--- {name} ---")
        print(f"accuracy = {acc:.4f}  (Wilson 95% CI [{w_lo:.3f}, {w_hi:.3f}])")
        print(f"macro F1 = {f1m:.4f}  (bootstrap 95% CI [{f1_lo:.3f}, {f1_hi:.3f}])")
        print(rep)
        print("Confusion matrix (rows = true, cols = predicted):")
        print(pd.DataFrame(cm, index=[f"true {c}" for c in CLASS_NAMES],
                           columns=[f"pred {c}" for c in CLASS_NAMES]).to_string())

        wrong = np.where(pred != y_test.values)[0]
        for j in wrong:
            rec_ = {"model": name, "dataset_index": int(X_test.index[j]),
                    "true": CLASS_NAMES[y_test.values[j]],
                    "predicted": CLASS_NAMES[pred[j]]}
            rec_.update({f"p_{c}": round(float(p), 3)
                         for c, p in zip(CLASS_NAMES, proba[j])})
            if isinstance(pipe.named_steps["model"], KNeighborsClassifier):
                Xt = pipe[:-1].transform(X_test.iloc[[j]]) if len(pipe) > 1 \
                    else X_test.iloc[[j]]
                _, nn = pipe.named_steps["model"].kneighbors(Xt)
                rec_["neighbour_labels"] = " ".join(
                    CLASS_NAMES[v][-1] for v in y_train.values[nn[0]])
            rec_.update({f: X_test.iloc[j][f] for f in FEATURE_NAMES})
            errors.append(rec_)

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(MET / "test_results.csv", index=False)
    pd.DataFrame(errors).to_csv(MET / "misclassified_test_samples.csv", index=False)
    with open(MET / "classification_reports.txt", "w", encoding="utf-8") as fh:
        for name, r in reports.items():
            fh.write(f"=== {name} ===\n{r['report']}\nConfusion matrix "
                     f"(rows=true {CLASS_NAMES}, cols=pred):\n{r['cm']}\n\n")

    candidates = {"Logistic Regression (scaled)": logreg_row,
                  f"KNN k={best_knn['k']} (scaled)": best_knn}
    selected_name = sorted(candidates, key=lambda n: (
        -round(candidates[n]["cv_f1_macro_mean"], 6),
        round(candidates[n]["cv_f1_macro_std"], 6)))[0]
    selected = fitted[selected_name]
    sel_test = test_df.set_index("model").loc[selected_name]
    print(f"\nSELECTED MODEL: {selected_name}  "
          f"(CV macro F1 {candidates[selected_name]['cv_f1_macro_mean']:.4f}, "
          f"test macro F1 {sel_test['test_f1_macro']:.4f})")

    plot_confusion(reports[selected_name]["cm"],
                   f"Test confusion matrix - {selected_name}",
                   FIG / "06_confusion_matrix_selected.png")
    for i, name in enumerate(fitted):
        plot_confusion(reports[name]["cm"], f"Test - {name}",
                       FIG / f"06_confusion_matrix_{i}_{name.split()[0].lower()}"
                             f"{'_unscaled' if 'UNSCALED' in name else ''}.png")

    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    names = test_df["model"].tolist()
    ypos = np.arange(len(names))[::-1]
    ax.barh(ypos, test_df["cv_f1_macro_mean"], xerr=test_df["cv_f1_macro_std"],
            color=CLASS_COLORS[0], height=0.5, edgecolor="white", linewidth=2,
            error_kw={"ecolor": INK_2, "elinewidth": 1.2, "capsize": 4},
            label="CV macro F1 (mean ± sd, train folds)")
    ax.scatter(test_df["test_f1_macro"], ypos, color=CLASS_COLORS[1], s=70,
               zorder=3, edgecolor="white", linewidth=1.5, marker="D",
               label="held-out test macro F1", clip_on=False)
    for yp, cvm, tm in zip(ypos, test_df["cv_f1_macro_mean"], test_df["test_f1_macro"]):
        ax.text(1.04, yp, f"CV {cvm:.3f} | test {tm:.3f}", va="center",
                fontsize=8.5, color=INK, transform=ax.get_yaxis_transform())
    ax.set_yticks(ypos, names)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("macro F1")
    ax.set_title("Model comparison")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2)
    fig.savefig(FIG / "07_model_comparison.png")
    plt.close(fig)

    section("SPECIAL QUESTION | colour_intensity on a very different scale")
    def rescale(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out["color_intensity"] = out["color_intensity"] * SCALE_FACTOR
        return out

    k_s, k_u = best_knn["k"], best_knn_unscaled["k"]
    exp_rows = []
    for label, Xtr, Xte in (("original units", X_train, X_test),
                            (f"color_intensity x{SCALE_FACTOR:g}",
                             rescale(X_train), rescale(X_test))):
        for pname, pipe in ((f"KNN k={k_u} UNSCALED", make_knn(k_u, scaled=False)),
                            (f"KNN k={k_s} + StandardScaler", make_knn(k_s)),
                            ("LogReg + StandardScaler", make_logreg())):
            cvr = cv_score(pipe, Xtr, y_train, cv)
            p = clone(pipe).fit(Xtr, y_train).predict(Xte)
            exp_rows.append({"scenario": "A: consistent units in train and test",
                             "data": label, "pipeline": pname,
                             "cv_f1_macro_mean": cvr["cv_f1_macro_mean"],
                             "test_accuracy": accuracy_score(y_test, p),
                             "test_f1_macro": f1_score(y_test, p, average="macro")})

    base_pred = selected.predict(X_test)
    for factor in (0.1, 10.0, SCALE_FACTOR):
        Xbad = X_test.copy()
        Xbad["color_intensity"] = Xbad["color_intensity"] * factor
        p = selected.predict(Xbad)
        exp_rows.append({"scenario": "B: unit mismatch only at inference",
                         "data": f"test color_intensity x{factor:g}",
                         "pipeline": f"saved model ({selected_name})",
                         "cv_f1_macro_mean": np.nan,
                         "test_accuracy": accuracy_score(y_test, p),
                         "test_f1_macro": f1_score(y_test, p, average="macro"),
                         "predictions_changed": int((p != base_pred).sum()),
                         "predicted_class_counts": str(np.bincount(p, minlength=3).tolist())})
    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_csv(MET / "scaling_experiment.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(exp_df.round(4).to_string(index=False))

    var_raw = X_train.var()
    var_big = rescale(X_train).var()
    dom = pd.DataFrame({
        "share_of_raw_variance_%": (100 * var_raw / var_raw.sum()).round(2),
        f"share_if_color_x{SCALE_FACTOR:g}_%": (100 * var_big / var_big.sum()).round(2),
    }).sort_values("share_of_raw_variance_%", ascending=False)
    dom.to_csv(MET / "distance_dominance_by_feature.csv")
    print("\nShare of total variance per feature (what unscaled Euclidean "
          "distance 'sees'):")
    print(dom.head(5).to_string())

    a = exp_df[exp_df["scenario"].str.startswith("A")]
    pipes = a["pipeline"].unique().tolist()
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    width = 0.36
    xs = np.arange(len(pipes))
    for i, (lab, color) in enumerate(zip(a["data"].unique(), CLASS_COLORS[:2])):
        vals = a[a["data"] == lab].set_index("pipeline").loc[pipes, "cv_f1_macro_mean"]
        bars = ax.bar(xs + (i - 0.5) * width, vals, width=width - 0.02, color=color,
                      edgecolor="white", linewidth=2, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                    ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(xs, pipes)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("CV macro F1 (training folds)")
    ax.set_title(f"color_intensity x{SCALE_FACTOR:g}: only the unscaled KNN changes\n"
                 "(its distance switches from proline-dominated to colour-dominated)",
                 fontsize=11)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.savefig(FIG / "08_scaling_experiment.png")
    plt.close(fig)

    section("TASK 5 | Serialize the selected inference pipeline")
    joblib.dump(selected, MODEL_PATH)
    metadata = {
        "selected_model": selected_name,
        "pipeline_steps": [s for s, _ in selected.steps],
        "feature_order": FEATURE_NAMES,
        "class_names": CLASS_NAMES,
        "training_feature_ranges": {
            f: {"min": float(X_train[f].min()), "max": float(X_train[f].max())}
            for f in FEATURE_NAMES},
        "cv": {k: v for k, v in candidates[selected_name].items()
               if k.startswith(("cv_", "fold_"))},
        "test": {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                 for k, v in sel_test.items()},
        "random_state": RANDOM_STATE,
        "split": {"test_size": TEST_SIZE, "stratified": True,
                  "n_train": len(X_train), "n_test": len(X_test)},
        "versions": {"python": platform.python_version(),
                     "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=float), encoding="utf-8")

    sel_pred = pd.Series(selected.predict(X_test), index=X_test.index)
    sel_proba = selected.predict_proba(X_test)
    ex_dir = ROOT / "examples"
    ex_dir.mkdir(exist_ok=True)
    for old in ex_dir.glob("*.json"):
        old.unlink()
    examples = []
    for cls in range(3):
        ok = y_test[(y_test == cls) & (sel_pred == cls)]
        idx = ok.index[0]
        examples.append({"dataset_index": int(idx), "true_cultivar": CLASS_NAMES[cls],
                         "features": {f: float(X.loc[idx, f]) for f in FEATURE_NAMES}})
    (ROOT / "example_input.json").write_text(
        json.dumps(examples[0]["features"], indent=2), encoding="utf-8")
    for ex in examples:
        (ex_dir / f"{ex['true_cultivar']}_sample.json").write_text(
            json.dumps(ex, indent=2), encoding="utf-8")
    for pos in np.where(sel_pred.values != y_test.values)[0]:
        idx = int(X_test.index[pos])
        (ex_dir / f"misclassified_{idx}.json").write_text(json.dumps({
            "dataset_index": idx,
            "true_cultivar": CLASS_NAMES[y_test.values[pos]],
            "predicted_cultivar": CLASS_NAMES[sel_pred.values[pos]],
            "predicted_probabilities": {c: round(float(p), 4)
                                        for c, p in zip(CLASS_NAMES, sel_proba[pos])},
            "features": {f: float(X.loc[idx, f]) for f in FEATURE_NAMES},
        }, indent=2), encoding="utf-8")

    reloaded = joblib.load(MODEL_PATH)
    assert np.array_equal(reloaded.predict(X_test), selected.predict(X_test))
    print(f"Saved {MODEL_PATH.relative_to(ROOT)} and "
          f"{METADATA_PATH.relative_to(ROOT)}; reload check passed.")

    summary = {"eda": eda_summary,
               "selected_model": selected_name,
               "best_knn_k_scaled": best_knn["k"],
               "best_knn_k_unscaled": best_knn_unscaled["k"],
               "test_results": test_df.to_dict(orient="records")}
    (MET / "summary.json").write_text(json.dumps(summary, indent=2, default=float),
                                      encoding="utf-8")
    print("\nDone. Figures in outputs/figures, metrics in outputs/metrics.")


if __name__ == "__main__":
    main()
