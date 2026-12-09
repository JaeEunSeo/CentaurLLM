#!/usr/bin/env python3
"""Per-layer views of extracted activations (one split, descriptive only).

Inputs are assembled activations, one file per layer: <dir>/layer_<L>_<tag>.pt plus
<dir>/layer_<L>_<tag>_metadata.csv (scripts/assemble_activations.py output).

Writes to --output-dir:
  norms.png         residual L2 norm per layer
  pca_<contrast>.png  2-D PCA per layer, points colored by the contrast's two groups
  separability.png  per layer, held-out linear-probe AUC and CAA-direction effect size
  layer_metrics.json / layer_metrics.csv / README.md

Contrasts (Wilson Horizon Task):
  horizon            horizon 6 vs 1 (all rows)
  directed           chose the more informative arm vs not (Unequal Information rows)
  random_proxy       chose the lower observed-mean arm vs not (Equal Information rows)

Held-out scores use participant-grouped folds, so no participant is in both the fold
that defines a direction and the fold that scores it. Run it on Feature Discovery only:
Feature Validation is reserved for choosing steering strengths.
"""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

# Reference palette (dataviz skill, light mode). Two groups use slots 1-2, which pass
# all-pairs CVD checks; three contrast lines use slots 1-3.
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CONTRASTS = {
    "horizon": ("Horizon 6 vs 1", "horizon 6", "horizon 1"),
    "directed": ("Chose more informative arm (unequal info)", "chose informative", "chose other"),
    "random_proxy": ("Chose lower observed-mean arm (equal info)", "chose lower mean", "chose higher mean"),
}


def labels_for(meta, contrast):
    """Return (row mask, binary label) for a contrast; label 1 is the first group."""
    def col(k): return np.array([m.get(k, "") or "" for m in meta])
    choice = col("target_human_choice")
    if contrast == "horizon":
        h = col("horizon"); mask = np.isin(h, ["1", "6"]); return mask, (h == "6").astype(int)
    if contrast == "directed":
        info = col("more_informative_arm"); mask = (col("information_condition") == "Unequal Information") & (info != "")
        return mask, (choice == info).astype(int)
    if contrast == "random_proxy":
        low = col("lower_observed_mean_arm"); mask = (col("information_condition") == "Equal Information") & (low != "")
        return mask, (choice == low).astype(int)
    raise ValueError(contrast)


def heldout_scores(x, y, groups, folds, seed):
    """Participant-grouped CV: probe AUC, and Cohen's d of held-out projections on the
    train-fold mean-difference (CAA) direction."""
    k = min(folds, len(np.unique(groups)))
    probe = np.full(len(y), np.nan); proj = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=k).split(x, y, groups):
        if len(np.unique(y[tr])) < 2: continue
        sc = StandardScaler().fit(x[tr])
        clf = LogisticRegression(C=0.05, max_iter=2000, random_state=seed).fit(sc.transform(x[tr]), y[tr])
        probe[te] = clf.decision_function(sc.transform(x[te]))
        d = x[tr][y[tr] == 1].mean(0) - x[tr][y[tr] == 0].mean(0)
        proj[te] = x[te] @ (d / (np.linalg.norm(d) + 1e-12))
    ok = ~np.isnan(probe)
    auc = float(roc_auc_score(y[ok], probe[ok])) if len(np.unique(y[ok])) == 2 else float("nan")
    a, b = proj[ok][y[ok] == 1], proj[ok][y[ok] == 0]
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / max(len(a) + len(b) - 2, 1))
    return auc, float((a.mean() - b.mean()) / (pooled + 1e-12)), int(k)


def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8); ax.grid(color=GRID, linewidth=0.6); ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--tag", required=True, help="file tag, e.g. discovery -> layer_<L>_discovery.pt")
    p.add_argument("--layers", required=True)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--folds", type=int, default=5); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-points", type=int, default=3000, help="points drawn per PCA panel")
    a = p.parse_args()
    layers = [int(v) for v in a.layers.split(",")]
    a.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    data, rows = {}, []
    for L in layers:
        x = torch.load(a.input_dir / f"layer_{L}_{a.tag}.pt", map_location="cpu", weights_only=True).float().numpy()
        with (a.input_dir / f"layer_{L}_{a.tag}_metadata.csv").open(newline="", encoding="utf-8") as f: meta = list(csv.DictReader(f))
        if len(x) != len(meta): raise ValueError(f"layer {L}: {len(x)} rows vs {len(meta)} metadata rows")
        splits = {m.get("split") for m in meta}
        if splits & {"Final Steering Evaluation", "Feature Validation"}:
            raise ValueError(f"Refusing to analyze {sorted(splits)}: use Feature Discovery only")
        groups = np.array([m["participant_group_id"] for m in meta]); norms = np.linalg.norm(x, axis=1)
        xc = x - x.mean(0); _, s, vt = np.linalg.svd(xc[rng.choice(len(x), min(len(x), 4000), replace=False)], full_matrices=False)
        pcs = xc @ vt[:2].T; ev = (s[:2] ** 2 / (s ** 2).sum()).tolist()
        data[L] = dict(norms=norms, pcs=pcs, ev=ev, meta=meta)
        for c in CONTRASTS:
            t0 = time.time(); mask, y = labels_for(meta, c)
            auc, d, k = heldout_scores(x[mask], y[mask], groups[mask], a.folds, a.seed)
            rows.append(dict(layer=L, contrast=c, rows=int(mask.sum()), group1_rows=int(y[mask].sum()),
                             participant_groups=int(len(np.unique(groups[mask]))), folds=k,
                             probe_auc=round(auc, 4), caa_direction_cohens_d=round(d, 4)))
            print(f"[viz] layer {L:>2} {c:<12} n={mask.sum():>5} AUC={auc:.3f} d={d:.3f} ({time.time()-t0:.0f}s)", flush=True)
        print(f"[viz] layer {L:>2} norm median={np.median(norms):.1f} PC1/PC2 var={ev[0]:.3f}/{ev[1]:.3f}", flush=True)

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT})
    # 1. Norms per layer.
    fig, ax = plt.subplots(figsize=(max(6.5, 1.1 * len(layers) + 2), 3.8))
    bp = ax.boxplot([data[L]["norms"] for L in layers], tick_labels=[str(L) for L in layers], showfliers=False,
                    patch_artist=True, widths=0.5, medianprops=dict(color=TEXT, linewidth=1.5),
                    whiskerprops=dict(color=TEXT2), capprops=dict(color=TEXT2))
    for b in bp["boxes"]: b.set(facecolor=SERIES[0], alpha=0.35, edgecolor=SERIES[0])
    style(ax); ax.set_xlabel("layer"); ax.set_ylabel("residual L2 norm")
    ax.set_title(f"Residual norm at the opening delimiter\n{a.tag}, n={len(data[layers[0]]['norms'])}, outliers hidden", loc="left")
    fig.tight_layout(); fig.savefig(a.output_dir / "norms.png", dpi=150); plt.close(fig)

    # 2. PCA per layer, one figure per contrast.
    for c, (title, g1, g0) in CONTRASTS.items():
        fig, axes = plt.subplots(1, len(layers), figsize=(2.6 * len(layers), 3.0), squeeze=False)
        for ax, L in zip(axes[0], layers):
            mask, y = labels_for(data[L]["meta"], c); ix = np.flatnonzero(mask)
            ix = rng.choice(ix, min(len(ix), a.max_points), replace=False); pcs = data[L]["pcs"]
            for lab, color in ((0, SERIES[1]), (1, SERIES[0])):
                s = ix[y[ix] == lab]
                ax.scatter(pcs[s, 0], pcs[s, 1], s=4, c=color, alpha=0.45, linewidths=0, rasterized=True)
            style(ax); ax.set_xticks([]); ax.set_yticks([])
            ev = data[L]["ev"]; ax.set_title(f"layer {L}", loc="left", fontsize=9)
            ax.set_xlabel(f"PC1 ({ev[0]:.0%})", fontsize=8); ax.set_ylabel(f"PC2 ({ev[1]:.0%})", fontsize=8)
        handles = [plt.Line2D([], [], marker="o", ls="", color=SERIES[0], label=g1),
                   plt.Line2D([], [], marker="o", ls="", color=SERIES[1], label=g0)]
        fig.legend(handles=handles, loc="upper right", frameon=False, ncol=2)
        fig.suptitle(f"PCA of activations by layer: {title}", x=0.01, ha="left", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(a.output_dir / f"pca_{c}.png", dpi=150); plt.close(fig)

    # 3. Separability per layer: two panels, one metric each (no dual axis).
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, ylab, ref in ((axes[0], "probe_auc", "held-out probe AUC", 0.5),
                               (axes[1], "caa_direction_cohens_d", "held-out Cohen's d on CAA direction", 0.0)):
        ends = []
        for (c, (title, _, _)), color in zip(CONTRASTS.items(), SERIES):
            ys = [r[key] for L in layers for r in rows if r["layer"] == L and r["contrast"] == c]
            ax.plot(layers, ys, color=color, linewidth=2, marker="o", markersize=5, label=c); ends.append([ys[-1], c])
        ax.axhline(ref, color=TEXT2, linewidth=0.8, linestyle="--"); style(ax)
        lo, hi = ax.get_ylim(); gap = 0.07 * (hi - lo); ends.sort()   # push end labels apart
        for i in range(1, len(ends)): ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for y, c in ends: ax.annotate(c, (layers[-1], y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT2)
        ax.set_xticks(layers); ax.set_xlabel("layer"); ax.set_ylabel(ylab); ax.set_xlim(layers[0] - 0.5, layers[-1] + 3)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"How well each layer separates the contrasts ({a.tag}, participant-grouped {a.folds}-fold CV)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(a.output_dir / "separability.png", dpi=150); plt.close(fig)

    (a.output_dir / "layer_metrics.json").write_text(json.dumps({"tag": a.tag, "layers": layers, "folds": a.folds, "seed": a.seed,
        "pca_explained_variance": {L: data[L]["ev"] for L in layers},
        "norm_median": {L: float(np.median(data[L]["norms"])) for L in layers}, "contrasts": rows}, indent=2) + "\n")
    with (a.output_dir / "layer_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lines = [f"# Activation views: {a.tag}", "", "| layer | contrast | rows | probe AUC | CAA-direction d |", "|---|---|---|---|---|"]
    lines += [f"| {r['layer']} | {r['contrast']} | {r['rows']} | {r['probe_auc']} | {r['caa_direction_cohens_d']} |" for r in rows]
    lines += ["", "Figures: norms.png, pca_horizon.png, pca_directed.png, pca_random_proxy.png, separability.png",
              "Descriptive only. AUC/d are participant-grouped held-out scores; they do not choose the SAE layer."]
    (a.output_dir / "README.md").write_text("\n".join(lines) + "\n")
    print(f"[viz] wrote {a.output_dir}", flush=True)


if __name__ == "__main__":
    main()
