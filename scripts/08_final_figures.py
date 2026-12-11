"""Figures for the final report, all on the full 2,017-question test split. Writes to final-report/figures/.

  fig_tau.pdf         pseudo-label accuracy vs. fraction kept: base (validation, train) and the
                      round-1 model relabeling train (second round)
  fig_finetune.pdf    test accuracy: base, filtered and unfiltered (3 seeds each), round 2, oracle
  fig_sweep.pdf       test accuracy vs. the threshold tau used to build the training set
  fig_letter.pdf      test accuracy by gold answer letter: base, filtered tau=0.9, oracle
  fig_confidence.pdf  confidence on wrongly answered test questions, before and after fine-tuning
"""
import json, os, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCORES = os.path.join(ROOT, "results", "scores")
OUT = os.path.join(ROOT, "final-report", "figures")
TAUS = [0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, INK, MUTED = "#8a8985", "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42,
})


def load(name):
    with open(os.path.join(SCORES, name)) as f:
        return [json.loads(line) for line in f]


def acc(name):
    rows = load(f"{name}_testfull.jsonl")
    assert len(rows) == 2017, name
    return 100 * sum(r["ok"] for r in rows) / len(rows)


def tau_curve(rows):
    pts = []
    for t in TAUS:
        kept = [r for r in rows if r["conf"] >= t]
        pts.append((len(kept) / len(rows), sum(r["ok"] for r in kept) / len(kept)))
    return pts


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


def fig_tau():
    fig, ax = plt.subplots(figsize=(3.25, 2.4))
    series = [("base_val.jsonl", BLUE, "o", "-", "Base, validation"),
              ("base_train.jsonl", ORANGE, "s", "-", "Base, train"),
              ("r1_filtered_tau0.9_train.jsonl", ORANGE, "s", "--", "Round-1 model, train")]
    notes = []
    for name, color, marker, ls, label in series:
        pts = tau_curve(load(name))
        xs, ys = zip(*pts)
        ax.plot(xs, [100 * y for y in ys], color=color, lw=2, ls=ls, marker=marker, ms=4,
                markeredgecolor="white", markeredgewidth=0.8, label=label)
        if name == "base_val.jsonl":
            for t, (x, y) in zip(TAUS, pts):
                if t in (0, 0.5, 0.9, 0.99):
                    ax.annotate(f"$\\tau$={t:g}", (x, 100 * y), textcoords="offset points",
                                xytext=(0, -11), ha="center", fontsize=6, color=MUTED)
        else:
            x, y = pts[TAUS.index(0.9)]
            ax.scatter([x], [100 * y], s=40, facecolors="none", edgecolors=INK, linewidths=1, zorder=4)
            notes.append(f"{label.split(',')[0]}: {100*x:.0f}% kept, {100*y:.1f}% right")
    ax.text(0.98, 0.04, "Circled, $\\tau$=0.9 on train\n" + "\n".join(notes), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6, color=INK)
    ax.set_xlabel("Fraction of questions kept")
    ax.set_ylabel("Pseudo-label accuracy (%)")
    ax.set_xlim(1.03, 0.4)
    ax.set_ylim(55, 88)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_tau.pdf")


def fig_finetune():
    base = acc("base")
    groups = [("Base", [base], GRAY),
              ("Filtered\n$\\tau$=0.9", [acc(n) for n in ["filtered_tau0.9", "filtered_tau0.9_s1", "filtered_tau0.9_s2"]], BLUE),
              ("No filter\n$\\tau$=0", [acc(n) for n in ["tau0", "tau0_s1", "tau0_s2"]], BLUE),
              ("Round 2\n$\\tau$=0.9", [acc("round2_filtered_tau0.9")], ORANGE),
              ("Oracle\n(gold labels)", [acc("oracle_tau0.9")], AQUA)]
    fig, ax = plt.subplots(figsize=(3.25, 2.2))
    for x, (label, vals, color) in enumerate(groups):
        m = statistics.mean(vals)
        ax.bar(x, m, width=0.6, color=color, edgecolor="white", linewidth=2)
        if len(vals) > 1:
            ax.scatter([x] * len(vals), vals, s=10, color=INK, zorder=3, linewidths=0)
            txt = f"{m:.1f} ± {statistics.stdev(vals):.1f}"
            top = max(vals)
        else:
            txt, top = f"{m:.1f}", m
        ax.text(x, top + 0.8, txt, ha="center", va="bottom", fontsize=6.5, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.axhline(base, color=MUTED, lw=1, ls="--", zorder=0)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(50, 84)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_finetune.pdf")


def fig_sweep():
    base = acc("base")
    sweep = [(0, "tau0"), (0.5, "filtered_tau0.5"), (0.7, "filtered_tau0.7"),
             (0.9, "filtered_tau0.9"), (0.95, "filtered_tau0.95")]
    pos = list(range(len(sweep)))
    ys = [acc(n) for _, n in sweep]
    fig, ax = plt.subplots(figsize=(3.25, 2.1))
    ax.axhline(base, color=MUTED, lw=1, ls="--", zorder=0)
    ax.text(pos[-1] + 0.15, base, f"base\n{base:.1f}", fontsize=6, color=MUTED, va="center")
    ax.plot(pos, ys, color=BLUE, lw=2, marker="o", ms=4, markeredgecolor="white",
            markeredgewidth=0.8, label="Seed 0")
    for (t, stem), x in [((0, "tau0"), 0), ((0.9, "filtered_tau0.9"), 3)]:
        extra = [acc(f"{stem}_s{s}") for s in (1, 2)]
        ax.scatter([x] * 2, extra, s=14, color=BLUE, facecolors="white", linewidths=1.2, zorder=3,
                   label="Seeds 1, 2" if x == 0 else None)
    for (t, n), x, y in zip(sweep, pos, ys):
        if t == 0.95:
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(-8, -2),
                        ha="right", va="center", fontsize=6, color=INK)
    ax.set_xlabel("Confidence threshold $\\tau$ for the training set")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xticks(pos, [f"{t:g}" for t, _ in sweep])
    ax.set_xlim(-0.3, len(sweep) - 0.3)
    ax.set_ylim(62, 67.5)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="lower left")
    save(fig, "fig_sweep.pdf")


def fig_letter():
    letters = "ABCD"
    runs = [("Base", "base", GRAY), ("Filtered $\\tau$=0.9", "filtered_tau0.9", BLUE),
            ("Oracle", "oracle_tau0.9", AQUA)]
    gold = [r["gold"] for r in load("base_testfull.jsonl")]
    counts = {L: gold.count(L) for L in letters}
    fig, ax = plt.subplots(figsize=(3.25, 2.2))
    w = 0.26
    for k, (label, name, color) in enumerate(runs):
        rows = load(f"{name}_testfull.jsonl")
        vals = [100 * sum(r["ok"] for r in rows if r["gold"] == L) / counts[L] for L in letters]
        xs = [i + (k - 1) * w for i in range(len(letters))]
        ax.bar(xs, vals, width=w, color=color, edgecolor="white", linewidth=1, label=label)
    ax.set_xticks(range(len(letters)), [f"{L}\n(n={counts[L]})" for L in letters])
    ax.set_xlabel("Correct answer")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12))
    save(fig, "fig_letter.pdf")


def fig_confidence():
    fig, ax = plt.subplots(figsize=(3.25, 2.2))
    for name, color, ls, label in [("base", GRAY, "-", "Base"),
                                   ("filtered_tau0.9", BLUE, "-", "Filtered $\\tau$=0.9"),
                                   ("tau0", BLUE, "--", "No filter $\\tau$=0"),
                                   ("round2_filtered_tau0.9", ORANGE, "-", "Round 2"),
                                   ("oracle_tau0.9", AQUA, "-", "Oracle")]:
        wrong = sorted(r["conf"] for r in load(f"{name}_testfull.jsonl") if not r["ok"])
        n = len(wrong)
        ys = [100 * (i + 1) / n for i in range(n)]
        ax.step(wrong, ys, where="post", color=color, lw=2, ls=ls, label=f"{label} (n={n})")
    ax.set_xlabel("Confidence $c(x)$ on wrong answers")
    ax.set_ylabel("Cumulative % of errors")
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_confidence.pdf")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_tau()
    fig_finetune()
    fig_sweep()
    fig_letter()
    fig_confidence()
    print("wrote", sorted(os.listdir(OUT)))
