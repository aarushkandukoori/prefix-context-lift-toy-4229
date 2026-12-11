"""Prefix-length diagnostic for a cumulative context-lift score.

Toy illustration on synthetic data. Inspired by Jiang et al., Training-Free
Prompt Selection for Efficient Reinforcement Learning With Partial Rollouts
(arXiv:2610.24229). This script does not reproduce or test that paper. It
only shows what this toy setup does.

For each synthetic prompt, a greedy rollout comes from the toy policy in
toy_lm.py. The prompt score is the sum of per-token log-likelihood ratios
between the question-conditioned and question-removed toy contexts. For every
prefix length we measure:
  * median share of the full-rollout score kept by the prefix
  * Spearman rank agreement with the full-rollout score
  * overlap of the prefix top-k with the full-rollout top-k
and plot them against the fraction of generated tokens actually used.
This is repeated for three toy settings of how long the question signal lasts.

All computation uses the Python standard library only, so results.json is the
same on any Python 3 install. The figure uses matplotlib when it is installed
and otherwise falls back to the standard-library PNG writer in png_plot.py.
Run from the repo root:
    python3 src/run_demo.py
"""

import itertools
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toy_lm import make_null_logits, make_prompt_bias, greedy_rollouts  # noqa: E402

SEED = 0
N_PROMPTS = 400
VOCAB = 64
BUDGET = 256
TOPK = 80          # top 20 percent of prompts
TARGET = 0.9       # share of full score a prefix should keep


def tau_short(rng, n):
    """Question signal fades fast (decay constant 4 to 12 tokens)."""
    return [rng.uniform(4.0, 12.0) for _ in range(n)]


def tau_mixed(rng, n):
    """Wide spread of decay constants (log-normal around 15 tokens)."""
    return [min(200.0, max(2.0, math.exp(rng.gauss(math.log(15.0), 0.9))))
            for _ in range(n)]


def tau_long(rng, n):
    """Question signal lasts long (decay constant 30 to 90 tokens)."""
    return [rng.uniform(30.0, 90.0) for _ in range(n)]


SETTINGS = [
    ("short", "short memory (tau 4 to 12)", tau_short, "-"),
    ("mixed", "mixed memory (log-normal tau)", tau_mixed, "--"),
    ("long", "long memory (tau 30 to 90)", tau_long, ":"),
]


def ranks(x):
    """Ranks 0..n-1 of a list (stable for ties)."""
    order = sorted(range(len(x)), key=x.__getitem__)
    r = [0] * len(x)
    for pos, i in enumerate(order):
        r[i] = pos
    return r


def top_k(x, k):
    """Indices of the k largest values (stable for ties)."""
    return sorted(range(len(x)), key=lambda i: -x[i])[:k]


def median(v):
    s = sorted(v)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


def spearman_from_ranks(ra, rb):
    """Spearman rho for two rank permutations of 0..n-1."""
    n = len(ra)
    d2 = sum((a - b) * (a - b) for a, b in zip(ra, rb))
    return 1.0 - 6.0 * d2 / (n * (n * n - 1))


def prefix_metrics(lifts, lengths, k):
    """Per-prefix-length metrics for the cumulative lift score."""
    n = len(lifts)
    budget = len(lifts[0])
    S = [list(itertools.accumulate(row)) for row in lifts]  # prefix scores
    full = [row[-1] for row in S]  # lift is zero after a rollout ends
    total = sum(lengths)
    tok_frac = [sum(min(t, L) for L in lengths) / total
                for t in range(1, budget + 1)]
    ok = [i for i in range(n) if full[i] > 1e-6]
    if not ok:
        raise RuntimeError("no prompt has a positive full-rollout score")
    in_full = set(top_k(full, k))
    full_rank = ranks(full)
    retention, overlap, rho = [], [], []
    for j in range(budget):
        col = [row[j] for row in S]
        retention.append(median([col[i] / full[i] for i in ok]))
        overlap.append(len(in_full.intersection(top_k(col, k))) / k)
        rho.append(spearman_from_ranks(ranks(col), full_rank))
    return {"tok_frac": tok_frac, "retention": retention,
            "overlap": overlap, "rho": rho}


SUPTITLE = ["Synthetic toy data: cumulative context-lift score vs prefix length",
            "(circles mark the first prefix keeping 90% of the score)"]


def _plot_matplotlib(plt, curves, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.5), dpi=120)
    for c in curves:
        m, j = c["m"], c["j90"]
        for ax, key in ((axes[0], "retention"), (axes[1], "overlap")):
            ax.plot(m["tok_frac"], m[key], color="black",
                    linestyle=c["ls"], label=c["label"])
            ax.plot(m["tok_frac"][j], m[key][j], marker="o",
                    color="black", fillstyle="none")
    axes[0].axhline(TARGET, color="gray", linewidth=0.8, linestyle="-.")
    axes[0].set_xlabel("fraction of generated tokens used")
    axes[0].set_ylabel("median share of full-rollout score")
    axes[0].set_title("Score kept by prefix", fontsize=9)
    axes[1].set_xlabel("fraction of generated tokens used")
    axes[1].set_ylabel("top-%d overlap with full rollout" % TOPK)
    axes[1].set_title("Selection agreement", fontsize=9)
    axes[1].legend(fontsize=7, loc="lower right")
    for ax in axes:
        ax.set_xlim(0.0, 1.0)
        ax.grid(alpha=0.3)
    fig.suptitle("\n".join(SUPTITLE), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _ticks_02(lo, hi):
    klo = math.floor(lo / 0.2 + 1e-9)
    khi = math.ceil(hi / 0.2 - 1e-9)
    return (klo * 0.2, khi * 0.2), [k * 0.2 for k in range(klo, khi + 1)]


def _plot_fallback(curves, path):
    from png_plot import render
    pats = {"-": None, "--": (8, 5), ":": (2, 4)}
    allret = [v for c in curves for v in c["m"]["retention"]]
    lo = min(0.0, max(-1.0, min(allret)))
    hi = max(1.0, min(2.0, max(allret)))
    ret_lim, ret_ticks = _ticks_02(lo, hi)
    ovl_lim, ovl_ticks = _ticks_02(0.0, 1.0)
    xlim, xticks = _ticks_02(0.0, 1.0)

    def series(key):
        out = []
        for c in curves:
            m, j = c["m"], c["j90"]
            out.append({"x": m["tok_frac"], "y": m[key],
                        "pattern": pats[c["ls"]], "label": c["label"],
                        "marker": (m["tok_frac"][j], m[key][j])})
        return out

    panels = [
        {"title": "Score kept by prefix",
         "xlabel": "fraction of generated tokens used",
         "ylabel": "median share of full-rollout score",
         "xlim": xlim, "xticks": xticks, "ylim": ret_lim, "yticks": ret_ticks,
         "hline": TARGET, "series": series("retention"), "legend": False},
        {"title": "Selection agreement",
         "xlabel": "fraction of generated tokens used",
         "ylabel": "top-%d overlap with full rollout" % TOPK,
         "xlim": xlim, "xticks": xticks, "ylim": ovl_lim, "yticks": ovl_ticks,
         "hline": None, "series": series("overlap"), "legend": True},
    ]
    render(path, panels, SUPTITLE)


def save_figure(curves, path):
    """Plot with matplotlib if available, else with the built-in PNG writer."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # matplotlib (or its numpy dependency) missing
        plt = None
    if plt is not None:
        _plot_matplotlib(plt, curves, path)
        return "matplotlib"
    _plot_fallback(curves, path)
    return "built-in PNG writer (matplotlib not installed)"


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)

    rng = random.Random(SEED)
    null_logits, stop_rows = make_null_logits(rng, vocab=VOCAB)
    W, s0 = make_prompt_bias(rng, N_PROMPTS, VOCAB)

    results = {"n_prompts": N_PROMPTS, "budget": BUDGET, "topk": TOPK}
    curves = []

    print("Toy illustration on synthetic data (seed %d)" % SEED)
    print("%d prompts, vocab %d, budget %d tokens, %d stop tokens"
          % (N_PROMPTS, VOCAB, BUDGET, len(stop_rows)))
    print("")

    for i, (key, label, tau_fn, ls) in enumerate(SETTINGS):
        tau = tau_fn(random.Random(SEED + 100 + i), N_PROMPTS)
        lifts, lengths, term = greedy_rollouts(null_logits, W, s0, tau, BUDGET)
        m = prefix_metrics(lifts, lengths, TOPK)
        # the last prefix always keeps 100%, so this always finds an index
        j90 = next(j for j, r in enumerate(m["retention"]) if r >= TARGET)
        nonterm = 1.0 - sum(term) / len(term)

        results[key + "_nonterm"] = round(nonterm, 3)
        results[key + "_tok90"] = round(m["tok_frac"][j90], 3)
        results[key + "_ovl90"] = round(m["overlap"][j90], 3)

        print("[%s]" % label)
        print("  non-terminating rollouts: %.1f%%  mean length: %.1f tokens"
              % (100 * nonterm, sum(lengths) / len(lengths)))
        print("  first prefix keeping %.0f%% of score (median): %d tokens"
              % (100 * TARGET, j90 + 1))
        print("  at that prefix: %.1f%% of generated tokens, top-%d overlap %.2f, "
              "Spearman %.3f" % (100 * m["tok_frac"][j90], TOPK,
                                 m["overlap"][j90], m["rho"][j90]))
        curves.append({"label": label, "ls": ls, "m": m, "j90": j90})

    renderer = save_figure(curves, os.path.join(out_dir, "figure.png"))

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("")
    print("Figure drawn with: %s" % renderer)
    print("Wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
