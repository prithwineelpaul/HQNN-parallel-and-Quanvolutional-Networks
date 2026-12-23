"""Redraw Figures 2-6 of the paper from the CSV files in data/.

    python scripts/make_figures.py            # all five figures
    python scripts/make_figures.py exp3       # one figure: exp1, exp2, noise, design or exp3

The PNG files are written to paper/, next to the LaTeX source, under the names the paper includes.
Figure 1 (the circuit diagrams, paper/fig_circuits.png) is drawn from the circuit definitions in the
notebook of the code repository (https://github.com/prithwineelpaul/HQNN-parallel) and is not redrawn here.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import COL, MK, WIDTH, apply, panel_letter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "paper"


def fig_exp1():
    """Figure 2: Experiment 1, HQNN-Parallel and its circuit variants against the size-matched CNN on MNIST.

    (a) Test accuracy after epoch 10 for each seed (points) and its mean over three seeds (bar); the dashed and dotted
    lines are the best-epoch accuracies Senokosov et al. report. (b) Test accuracy after each epoch for PAR and the CNN;
    thin lines are seeds, thick lines their mean.
    """
    apply()
    e1 = pd.read_csv(DATA / "paper_exp1_runs.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.7), gridspec_kw=dict(width_ratios=[1.4, 1]))
    order1 = ["C0", "C1", "C2", "C3", "C4", "PAR", "PAR-NN", "CNN"]
    d10 = e1[e1.epoch == 10]
    for i, m in enumerate(order1):
        y = d10[d10.model == m].sort_values("seed").test_acc.values * 100
        a.scatter(i + np.array([-0.14, 0.0, 0.14]), y, s=18, color=COL[m], marker=MK[m], edgecolor="black", linewidth=0.4, zorder=3)
        a.hlines(y.mean(), i - 0.28, i + 0.28, color="black", linewidth=1.3, zorder=4)
    h1 = a.axhline(99.21, ls="--", lw=0.8, color="#555555", zorder=1, label="Senokosov et al., HQNN-Parallel (99.21%)")
    h2 = a.axhline(98.71, ls=":", lw=1.0, color="#555555", zorder=1, label="Senokosov et al., 372,234-param CNN (98.71%)")
    a.legend(handles=[h1, h2], loc="lower left", bbox_to_anchor=(0.0, 0.15), handlelength=2.2)
    a.text(7.45, 98.62, "3 seeds per model; bar = mean", fontsize=7, ha="right", va="bottom", color="#555555")
    a.set_xticks(range(len(order1)), order1)
    a.set_xlim(-0.6, 7.6)
    a.set_ylim(98.6, 99.4)
    a.set_ylabel("Test accuracy, epoch 10 (%)")
    a.set_title("A size-matched CNN equals every hybrid")
    panel_letter(a, "a")
    mn = 100 * e1[e1.model.isin(["PAR", "CNN"])].test_acc.min()
    for m in ["PAR", "CNN"]:
        d = e1[e1.model == m]
        for _, ds in d.groupby("seed"):
            b.plot(ds.epoch, ds.test_acc * 100, color=COL[m], lw=0.6, alpha=0.5, zorder=2)
        mu = d.groupby("epoch").test_acc.mean() * 100
        b.plot(mu.index, mu.values, color=COL[m], lw=1.6, marker=MK[m], ms=4, mec="black", mew=0.4, zorder=3,
               label="HQNN-Parallel (PAR)" if m == "PAR" else "Size-matched CNN")
    b.axhline(99.21, ls="--", lw=0.8, color="#555555", zorder=1)
    b.set_xlim(0.6, 10.4)
    b.set_ylim(np.floor(mn * 10) / 10 - 0.05, 99.4)
    b.set_xticks(range(1, 11))
    b.set_xlabel("Epoch")
    b.set_ylabel("Test accuracy (%)")
    b.legend(loc="lower right", handlelength=1.6)
    b.set_title("Epoch swings exceed the gap")
    panel_letter(b, "b")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "fig1_exp1_parallel.png")
    plt.close(fig)


def fig_exp2():
    """Figure 3: Experiment 2, the quanvolution kernels against the linear kernels CNN1 and CNN4 (ten seeds).

    (a) Accuracy on the original 100 test images after epoch 20, with the means Senokosov et al. report (diamonds).
    (b) Accuracy on all 10,000 test images after epoch 100. Points are seeds, bars their means.
    """
    apply()
    e2 = pd.read_csv(DATA / "paper_exp2_runs.csv")
    main = e2[e2.seed < 100]  # seeds 100-102 are the learning-rate check
    base = lambda m: m.replace("-4q", "")  # noqa: E731
    order2 = ["CNN4", "C0-4q", "QNV-F7", "C4-4q", "C2-4q", "C3-4q", "C1-4q", "QNV", "CNN1"]
    lab2 = [base(m) for m in order2]
    off = np.linspace(-0.3, 0.3, 10)
    paper = {"QNV": 67, "QNV-F7": 67, "CNN4": 66, "CNN1": 53}
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.8))
    for ax, ep, col in [(a, 20, "test100_acc"), (b, 100, "full_acc")]:
        for i, m in enumerate(order2):
            y = main[(main.model == m) & (main.epoch == ep)].sort_values("seed")[col].values * 100
            k = base(m) if base(m) in COL else m
            ax.scatter(i + off, y, s=10, color=COL[k], marker=MK[k], edgecolor="black", linewidth=0.3, alpha=0.85, zorder=3)
            ax.hlines(y.mean(), i - 0.36, i + 0.36, color="black", linewidth=1.3, zorder=4)
        ax.set_xticks(range(len(order2)), lab2, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(order2) - 0.4)
    for i, m in enumerate(order2):
        if m in paper:
            a.scatter(i, paper[m], s=34, marker="D", facecolor="white", edgecolor="black", linewidth=1.0, zorder=5)
    a.legend(handles=[Line2D([], [], marker="D", ls="", mfc="white", mec="black", label="Senokosov et al., epoch 20")],
             loc="upper right", handletextpad=0.3)
    a.set_ylim(48, 84)
    b.set_ylim(54, 77)
    a.set_ylabel("Accuracy, 100 test images (%)")
    b.set_ylabel("Accuracy, full test set (%)")
    a.set_title("Paper's protocol: CNN4 leads every kernel")
    b.set_title("Full test set: no kernel reaches CNN4")
    a.text(8.4, 48.8, "epoch 20; 10 seeds", fontsize=7, ha="right", va="bottom", color="#555555")
    b.text(8.4, 54.5, "epoch 100; 10 seeds", fontsize=7, ha="right", va="bottom", color="#555555")
    panel_letter(a, "a")
    panel_letter(b, "b")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "fig2_exp2_quanv.png")
    plt.close(fig)


def fig_noise():
    """Figure 4: noise-to-signal ratio (NSR) of the circuits on random inputs.

    (a) Depolarizing noise only, probability p2 on each CNOT. (b) Noise models built from the median calibration of IBM
    FakeSherbrooke and FakeTorino (filled markers, PennyLane), and the circuits transpiled to each fake backend and run
    in Qiskit Aer with its noise model (open markers).
    """
    apply()
    nz = pd.read_csv(DATA / "paper_noise_metrics.csv")
    aer = pd.read_csv(DATA / "paper_noise_aer.csv")
    circs = ["C0", "C1", "C2", "C3", "C4", "PAR", "QNV"]
    p2 = [0.001, 0.003, 0.01, 0.03]
    pl = nz[nz.metric == "NSR"].pivot(index="circuit", columns="noise", values="value")
    order3 = ["C0", "QNV", "C3", "C4", "C2", "C1", "PAR"]
    sets = [("Sherbrooke-like model", pl["Sherbrooke-like"], "o", True), ("Torino-like model", pl["Torino-like"], "s", True),
            ("FakeSherbrooke, Aer", aer[aer.backend == "Sherbrooke"].set_index("circuit").NSR, "o", False),
            ("FakeTorino, Aer", aer[aer.backend == "Torino"].set_index("circuit").NSR, "s", False)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), gridspec_kw=dict(width_ratios=[1, 1.2]))
    for c in circs:
        a.plot(p2, [pl.loc[c, f"depolarizing p2={p:g}"] for p in p2], color=COL[c], marker=MK[c], ms=4, mec="black", mew=0.4, lw=1.1)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("CNOT depolarizing probability $p_2$")
    a.set_ylabel("Noise-to-signal ratio")
    a.set_title("Noise scales with CNOT error")
    a.margins(0.06)
    for j, (_, ser, mk, filled) in enumerate(sets):
        xo = np.arange(len(order3)) + (-0.27 + 0.18 * j)
        for i, c in enumerate(order3):
            b.scatter(xo[i], ser[c], s=22, marker=mk, color=COL[c] if filled else "white",
                      edgecolor=COL[c] if not filled else "black", linewidth=1.0 if not filled else 0.4, zorder=3)
    b.set_yscale("log")
    b.set_ylim(0.006, 0.7)
    b.set_xticks(range(len(order3)), order3)
    b.set_xlim(-0.6, len(order3) - 0.4)
    b.set_ylabel("Noise-to-signal ratio")
    b.set_title("Calibrated IBM noise: C0 least, PAR most")
    b.legend(handles=[Line2D([], [], marker=mk, ls="", mfc="#4D4D4D" if f else "white", mec="black" if f else "#4D4D4D", mew=0.8, label=n)
                      for n, _, mk, f in sets], loc="upper left", handletextpad=0.2, labelspacing=0.3)
    panel_letter(a, "a")
    panel_letter(b, "b")
    fig.legend(handles=[Line2D([], [], color=COL[c], marker=MK[c], mec="black", mew=0.4, ms=4, lw=1.1, label=c) for c in circs],
               loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.5)
    fig.savefig(OUT / "fig3_noise.png")
    plt.close(fig)


def fig_design():
    """Figure 5: what the design of a kernel changes.

    (a) Experiment 2 full-test accuracy after epoch 100 (ten seeds, bars are means) against the number of pixels each
    output multiplies; lines, the linear kernels CNN4 and CNN1. (b) Sherbrooke-like NSR on 200 random draws against the
    CNOTs in an output's light cone, for 20 four-qubit kernels and 16 five-qubit circuits; grey line, least squares.
    """
    apply()
    r = pd.read_csv(DATA / "paper_exp2_runs.csv")
    r = r[(r.seed < 100) & (r.epoch == 100)]
    e2s = pd.read_csv(DATA / "paper_exp2_summary.csv", index_col=0)
    dk = pd.read_csv(DATA / "design_kernels.csv").set_index("kernel")
    four = dk[dk.nsr_sherbrooke.notna()][["layers", "pixels_per_output", "cnots_in_lightcone", "nsr_sherbrooke"]]
    four = pd.concat([four.drop(index="QNV-F7"), four.loc[["QNV-F7"]]])  # the order the figure was drawn in
    p5 = pd.read_csv(DATA / "design_hqnn_parallel_reupload.csv")
    sl, ml = four[four.layers == 1], four[four.layers > 1]
    p5o, pm = p5[p5.circuit != "PAR"], p5.set_index("circuit").loc["PAR"]
    fit = stats.linregress(np.r_[four.cnots_in_lightcone, p5.mean_cnots_in_lightcone], np.r_[four.nsr_sherbrooke, p5.nsr_sherbrooke])
    print(f"Figure 5b: {len(four) + len(p5)} circuits, r = {fit.rvalue:.3f}, slope = {fit.slope:.4f}")
    xs = np.linspace(0, 14, 50)
    off = np.linspace(-0.07, 0.07, 10)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.1, 2.8))
    for k in ["C0-4q", "C4-4q", "C2-4q", "C3-4q", "C1-4q", "QNV", "QNV-F7"]:
        bk = k.replace("-4q", "")
        px = four.loc[k, "pixels_per_output"]
        y = r[r.model == k].sort_values("seed").full_acc.values * 100
        a.scatter(px + off, y, s=10, color=COL[bk], marker=MK[bk], edgecolor="black", linewidth=0.3, alpha=0.85, zorder=3)
        a.hlines(y.mean(), px - 0.1, px + 0.1, color="black", lw=1.3, zorder=4)
        dx, dy, ha = {"C0": (0.14, 0, "left"), "QNV": (-0.14, 0, "right"), "QNV-F7": (0.14, 0, "left")}.get(bk, (0, y.max() - y.mean() + 0.5, "center"))
        a.text(px + dx, y.mean() + dy, bk, fontsize=7, ha=ha, va="bottom" if dy else "center")
    for m, ls, above in [("CNN4", "--", True), ("CNN1", ":", False)]:
        v = 100 * e2s.loc[m, "full_ep100_mean"]
        a.axhline(v, ls=ls, lw=0.9, color=COL[m], zorder=1)
        a.text(0.72, v + (0.35 if above else -0.35), f"{m} (linear kernel)", fontsize=7, color="#555555", va="bottom" if above else "top")
    a.text(4.0, 56.3, "epoch 100; 10 seeds; bar = mean", fontsize=7, color="#555555", ha="right", va="bottom")
    a.set_xlim(0.6, 4.05)
    a.set_ylim(56, 76.5)
    a.set_xticks([1, 2, 3, 4])
    a.set_xlabel("Pixels multiplied per output")
    a.set_ylabel("Accuracy, full test set (%)")
    a.set_title("Fewer pixels, higher accuracy")
    panel_letter(a, "a")
    b.scatter(sl.cnots_in_lightcone, sl.nsr_sherbrooke, s=18, marker="o", color="#4D4D4D", edgecolor="black", linewidth=0.3, zorder=3)
    b.scatter(ml.cnots_in_lightcone, ml.nsr_sherbrooke, s=22, marker="^", color="#4D4D4D", edgecolor="black", linewidth=0.3, zorder=3)
    b.scatter(p5o.mean_cnots_in_lightcone, p5o.nsr_sherbrooke, s=20, marker="o", facecolor="white", edgecolor=COL["C2"], linewidth=1.0, zorder=4)
    b.scatter(pm.mean_cnots_in_lightcone, pm.nsr_sherbrooke, s=40, marker=MK["PAR"], color=COL["PAR"], edgecolor="black", linewidth=0.4, zorder=5)
    b.plot(xs, fit.intercept + fit.slope * xs, color="#9A9A9A", lw=0.9, zorder=1)
    b.set_xlim(-0.6, 14.8)
    b.set_ylim(0, 0.32)
    b.set_xlabel("CNOTs in an output's light cone")
    b.set_ylabel("Noise-to-signal ratio")
    b.set_title("Noise tracks the CNOTs reaching each output")
    b.legend(handles=[Line2D([], [], marker="o", ls="", mfc="#4D4D4D", mec="black", mew=0.3, label="4-qubit, 1 layer"),
                      Line2D([], [], marker="^", ls="", mfc="#4D4D4D", mec="black", mew=0.3, label="4-qubit, 2–3 layers"),
                      Line2D([], [], marker="o", ls="", mfc="white", mec=COL["C2"], mew=1.0, label="5-qubit, 1–3 layers"),
                      Line2D([], [], marker=MK["PAR"], ls="", mfc=COL["PAR"], mec="black", mew=0.4, ms=6, label="PAR")],
             loc="upper left", handletextpad=0.2, labelspacing=0.3, borderaxespad=0.2)
    panel_letter(b, "b")
    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT / "fig4_design_choices.png")
    plt.close(fig)


# Experiment 3: the order of the kernels in Figure 6a, their names in the paper and the family that sets their colour.
ORDER3 = [("Experiment 2 kernels", ["C0-4q", "C1-4q", "C2-4q", "C3-4q", "C4-4q", "QNV", "QNV-F7"]),
          ("Entangling\npattern", ["chain-4q", "all2all-4q"]), ("Readout\nbasis", ["C1-4q-Xro", "C1-4q-Zro"]),
          ("Encoding\nand block", ["C1-4q-RX", "C1-4q-Rot"]),
          ("Depth and re-uploading", ["C1-4q-L2", "C1-4q-L2RU", "C1-4q-L3RU", "C0-4q-L2RU", "C0-4q-L3RU", "QNV-L2RU", "QNV-L3RU"])]
NAME = {"chain-4q": "Chain-4q", "all2all-4q": "All-4q", "C1-4q-Xro": "C1-4q-X", "C1-4q-Zro": "C1-4q-Z"}


def family(k):
    if k == "QNV-F7":
        return "QNV-F7"
    for prefix, fam in [("QNV", "QNV"), ("C0", "C0"), ("C2", "C2"), ("C3", "C3"), ("C4", "C4"), ("CNN", "CNN")]:
        if k.startswith(prefix):
            return fam
    return "C1"


def fig_exp3():
    """Figure 6: Experiment 3, every kernel trained at its tuned setting, full test set after epoch 100.

    (a) Accuracy of each kernel, grouped by the design factor it changes; points are seeds (five per kernel), black bars
    their means, open circles the Experiment 2 means (ten seeds, untuned settings), lines the tuned CNN4 and CNN1.
    (b, c) Mean accuracy (+- SD over seeds) against the pixels multiplied per output and the output RMS on 200 real
    training patches (trained weights of seed 0); rho, Spearman rank correlation across the 20 quantum kernels.
    """
    apply()
    runs = pd.read_csv(DATA / "paper_exp3_runs.csv")
    sm = pd.read_csv(DATA / "paper_exp3_summary.csv").set_index("kernel")
    co = pd.read_csv(DATA / "paper_exp3_correlations.csv").set_index("metric")
    lab = lambda k: NAME.get(k, k)  # noqa: E731
    pfmt = lambda p: f"{p:.2f}" if p >= 0.1 else f"{p:.3f}"  # noqa: E731
    pos, x, spans = {}, 0.0, []
    for gname, ks in ORDER3:
        x0 = x
        for k in ks:
            pos[k] = x
            x += 1
        spans.append((gname, x0, x - 1))
        x += 0.7
    xmax = x - 0.7
    mid = (pos["chain-4q"] + pos["C1-4q-Rot"]) / 2
    qk = [k for _, ks in ORDER3 for k in ks]
    xy = lambda k, col: (sm.loc[k, col], sm.loc[k, "full_acc_ep100_mean"])  # noqa: E731
    lead = dict(arrowstyle="-", lw=0.5, color="#333333", shrinkA=1, shrinkB=2.5)

    fig = plt.figure(figsize=(6.95, 5.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.75, wspace=0.28)
    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, 0])
    c = fig.add_subplot(gs[1, 1])
    for k, xx in pos.items():
        f = family(k)
        v = runs[runs.kernel == k].sort_values("seed").full_acc_ep100.values * 100
        a.scatter(xx + np.linspace(-0.18, 0.18, len(v)), v, s=11, marker=MK[f], color=COL[f], edgecolor="black", linewidth=0.3, alpha=0.9, zorder=3)
        a.hlines(v.mean(), xx - 0.3, xx + 0.3, color="black", lw=1.4, zorder=4)
        e2v = sm.loc[k, "exp2_full_acc_ep100_mean"]
        if np.isfinite(e2v):
            a.scatter(xx + 0.36, e2v, s=16, marker="o", facecolor="white", edgecolor="#555555", linewidth=0.9, zorder=5)
    for m, ls in [("CNN4", (0, (4, 2))), ("CNN1", (0, (1, 1.5)))]:
        yv = sm.loc[m, "full_acc_ep100_mean"]
        a.hlines(yv, -0.7, xmax + 0.35, linestyles=[ls], lw=0.9, color=COL[m], zorder=1)
        a.text(xmax + 0.5, yv, m, fontsize=7, color="#555555", va="center", ha="left")
    for gname, x0, x1 in spans:
        a.text((x0 + x1) / 2, 1.02, gname, transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color="#333333")
    for (_, _, x1), (_, x0n, _) in zip(spans[:-1], spans[1:]):
        a.axvline((x1 + x0n) / 2, color="#DDDDDD", lw=0.7, zorder=0)
    a.set_xticks(list(pos.values()))
    a.set_xticklabels([lab(k) for k in pos], rotation=55, ha="right", rotation_mode="anchor")
    a.set_xlim(-0.7, xmax + 1.6)
    a.set_ylim(56, 80)
    a.set_ylabel("Accuracy, full test set (%)")
    a.legend(handles=[Line2D([], [], marker="s", ls="", mfc="#BBBBBB", mec="black", mew=0.3, ms=4, label="seed (tuned)"),
                      Line2D([], [], color="black", lw=1.4, label="mean (tuned, 5 seeds)"),
                      Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", mew=0.9, ms=4.5, label="Experiment 2 mean (10 seeds)")],
             loc="upper center", bbox_to_anchor=((mid + 0.7) / (xmax + 2.3), 1.0), ncol=1, handletextpad=0.3, labelspacing=0.25, fontsize=7,
             borderaxespad=0.1, frameon=True, framealpha=1.0, facecolor="white", edgecolor="none")
    panel_letter(a, "a", dx=-0.07, dy=1.08)
    for ax, col, xl in [(b, "pixels_per_output", "Pixels multiplied per output"), (c, "rms_real", "Output RMS on real patches")]:
        for k in qk:
            f = family(k)
            ax.errorbar(sm.loc[k, col], sm.loc[k, "full_acc_ep100_mean"], yerr=sm.loc[k, "full_acc_ep100_sd"], fmt=MK[f], ms=4.2, mfc=COL[f],
                        mec="black", mew=0.3, ecolor=COL[f] if f != "QNV-F7" else "#8C7AB0", elinewidth=0.8, capsize=0, zorder=3)
        ax.axhline(sm.loc["CNN4", "full_acc_ep100_mean"], ls=(0, (4, 2)), lw=0.9, color=COL["CNN4"], zorder=1)
        ax.set_xlabel(xl)
        ax.set_ylim(56, 77)
        rr = co.loc[col]
        ax.text(0.98, 0.03, f"Spearman ρ = {rr.spearman_rho:+.2f}, p = {pfmt(rr.p)}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#333333")
    b.set_ylabel("Accuracy, full test set (%)")
    c.set_yticklabels([])
    b.set_xlim(0.7, 4.3)
    b.set_xticks([1, 2, 3, 4])
    c.set_xlim(0.1, 0.7)
    b.set_title("Pixel count predicts little across designs")
    c.set_title("Larger outputs, slightly higher accuracy")
    b.text(1.1, 74.9, "C0-4q", fontsize=7, ha="left", va="center")
    b.annotate("C1-4q-L2", xy=xy("C1-4q-L2", "pixels_per_output"), xytext=(3.55, 70.6), fontsize=7, ha="right", va="center", arrowprops=lead)
    b.annotate("C1-4q-X", xy=xy("C1-4q-Xro", "pixels_per_output"), xytext=(1.8, 63.4), fontsize=7, ha="right", va="center", arrowprops=lead)
    b.text(1.92, sm.loc["QNV-F7", "full_acc_ep100_mean"] + 0.2, "QNV-F7", fontsize=7, ha="right", va="center")
    b.text(2.58, sm.loc["QNV", "full_acc_ep100_mean"], "QNV", fontsize=7, ha="left", va="center")
    b.annotate("C1-4q", xy=xy("C1-4q", "pixels_per_output"), xytext=(4.0, 59.2), fontsize=7, ha="center", va="center", arrowprops=lead)
    b.text(4.25, sm.loc["CNN4", "full_acc_ep100_mean"] + 0.4, "CNN4", fontsize=7, color="#555555", ha="right", va="bottom")
    c.text(sm.loc["C0-4q", "rms_real"] - 0.014, sm.loc["C0-4q", "full_acc_ep100_mean"], "C0-4q", fontsize=7, ha="right", va="center")
    c.annotate("C1-4q-L2", xy=xy("C1-4q-L2", "rms_real"), xytext=(0.43, 70.2), fontsize=7, ha="right", va="center", arrowprops=lead)
    c.text(sm.loc["C1-4q-Xro", "rms_real"] + 0.012, sm.loc["C1-4q-Xro", "full_acc_ep100_mean"] - 1.7, "C1-4q-X", fontsize=7, ha="left", va="center")
    c.text(sm.loc["QNV-F7", "rms_real"], sm.loc["QNV-F7", "full_acc_ep100_mean"] + 2.0, "QNV-F7", fontsize=7, ha="center", va="center")
    c.text(sm.loc["QNV", "rms_real"] - 0.014, sm.loc["QNV", "full_acc_ep100_mean"] - 1.3, "QNV", fontsize=7, ha="right", va="center")
    c.annotate("C1-4q", xy=xy("C1-4q", "rms_real"), xytext=(0.2, 58.6), fontsize=7, ha="center", va="center", arrowprops=lead)
    fam_handles = [Line2D([], [], marker=MK[f], ls="", mfc=COL[f], mec="black", mew=0.3, ms=4.5, label=n)
                   for f, n in [("C0", "C0-4q family"), ("C1", "C1-4q family"), ("QNV", "QNV family"), ("QNV-F7", "QNV-F7"),
                                ("C2", "C2-4q"), ("C3", "C3-4q"), ("C4", "C4-4q")]]
    fig.legend(handles=fam_handles, loc="upper center", bbox_to_anchor=(0.5, 0.025), ncol=7, handletextpad=0.2, columnspacing=1.0, fontsize=7)
    panel_letter(b, "b", dx=-0.24, dy=1.06)
    panel_letter(c, "c", dx=-0.06, dy=1.06)
    fig.savefig(OUT / "fig5_exp3_tuned.png")
    plt.close(fig)


FIGURES = {"exp1": fig_exp1, "exp2": fig_exp2, "noise": fig_noise, "design": fig_design, "exp3": fig_exp3}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(FIGURES):
        FIGURES[name]()
        print("drew", name)
