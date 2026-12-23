"""Rebuild the paper's data tables (paper/tab_*.tex) from the CSV files in data/.

    python scripts/make_tables.py            # write the ten tables into paper/
    python scripts/make_tables.py --check    # compare with the tables in paper/ and write nothing

paper/tab_circuits.tex, which describes the circuits (encoding, gates, CNOT pattern, readout), is written by hand
and is not rebuilt here.
"""
import difflib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT, RAW = ROOT / "data", ROOT / "paper", ROOT / "raw" / "hqcnn_results"
NAME = {"chain-4q": "Chain-4q", "all2all-4q": "All-4q", "C1-4q-Xro": "C1-4q-X", "C1-4q-Zro": "C1-4q-Z"}
CIRCUITS = ["C0", "C1", "C2", "C3", "C4", "PAR", "QNV"]


def csv(name, **kw):
    return pd.read_csv(DATA / name, **kw)


def signed(x, d):
    """Number with its sign; the minus typeset for text mode."""
    x = round(float(x), 12) + 0.0  # no "-0.00"
    return f"{x:+.{d}f}".replace("-", "$-$")


def num(x, d):
    return f"{x:.{d}f}".replace("-", "$-$")


def pm(m, s, d):
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def sci(p):
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def p_fmt(p):
    """p-values: two decimals down to 0.01, a power of ten below."""
    return f"{p:.2f}" if p >= 0.01 else sci(p)


def p_tost(p):
    """TOST p-values: two decimals down to 0.1, three down to 0.001, a power of ten below."""
    return f"{p:.2f}" if p >= 0.1 else f"{p:.3f}" if p >= 0.001 else sci(p)


def group_row(title, ncol):
    return f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\"


def tabular(spec, header, rows, env="tabular"):
    return "\n".join([f"\\begin{{{env}}}{spec}", "\\toprule", *header, "\\midrule", *rows, "\\bottomrule", f"\\end{{{env}}}"]) + "\n"


def tab_exp1():
    """Table 3: Experiment 1, HQNN-Parallel and its circuit variants against the size-matched CNN on MNIST."""
    s = csv("paper_exp1_summary.csv").set_index("model")
    t = csv("paper_exp1_tests.csv")
    t = t.set_index(t.comparison.str.replace(" - CNN", "", regex=False))
    # Seconds per epoch from the run's own summary; paper_exp1_runs.csv rounds each epoch's time to whole seconds.
    sec = pd.read_csv(RAW / "exp1_summary.csv").set_index("model").sec_per_epoch
    rows = []
    for m in ["C0", "C1", "C2", "C3", "C4", "PAR", "PAR-NN", "CNN"]:
        r = s.loc[m]
        if m == "CNN":
            d = p = "--"
        else:
            pv = t.loc[m, "p_holm"]
            d, p = signed(t.loc[m, "diff_pp"], 3), f"{pv:.2f}" if pv >= 0.01 else f"{pv:.4f}"
        rows.append(f"{m} & {int(r.params):,} & {pm(100 * r.acc_ep10_mean, 100 * r.acc_ep10_sd, 2)} & "
                    f"{pm(100 * r.acc_best_mean, 100 * r.acc_best_sd, 2)} & {r.best_epochs.replace(',', ', ')} & "
                    f"{r.loss_ep10_mean:.4f} & {d} & {p} & {sec[m]:.1f} \\\\")
    header = ["Model & Params & \\makecell{Test acc., epoch 10\\\\(\\%, mean $\\pm$ SD)} & \\makecell{Best-epoch acc.\\\\(\\%, mean $\\pm$ SD)} & "
              "\\makecell{Best\\\\epochs} & \\makecell{Test loss\\\\(epoch 10)} & \\makecell{$\\Delta$ vs CNN\\\\(pp)} & \\makecell{$p$\\\\(Holm)} & "
              "\\makecell{s per\\\\epoch} \\\\"]
    return tabular("{@{}lrccccrrr@{}}", header, rows)


def tab_exp1_extra():
    """Table 4: Experiment 1 on Medical MNIST and CIFAR-10."""
    s, t = csv("paper_extra_summary.csv"), csv("paper_extra_tests.csv")
    rows = []
    for i, (ds, title, d) in enumerate([("medmnist", "Medical MNIST, 20 epochs", 3), ("cifar10", "CIFAR-10, 50 epochs", 2)]):
        if i:
            rows.append("\\addlinespace")
        rows.append(group_row(title, 8))
        for m in ["PAR", "C0", "CNN"]:
            r = s[(s.dataset == ds) & (s.model == m)].iloc[0]
            paper = "--" if pd.isna(r.paper_pct) else f"{r.paper_pct:.2f}"
            if m == "CNN":
                dd = p = "--"
            else:
                tt = t[(t.dataset == ds) & (t.comparison == f"{m} - CNN")].iloc[0]
                dd, p = signed(tt.diff_pp, d), p_fmt(tt.p_welch_holm)
            rows.append(f"{m} & {int(r.params):,} & {pm(100 * r.mean_test_acc, 100 * r.sd, 2)} & {100 * r.mean_best_epoch_acc:.2f} & "
                        f"{paper} & {dd} & {p} & {r.sec_per_epoch:.1f} \\\\")
    header = ["Model & Params & \\makecell{Test acc., last epoch\\\\(\\%, mean $\\pm$ SD)} & \\makecell{Best-epoch acc.\\\\(\\%, mean)} & "
              "\\makecell{Senokosov\\\\et al.\\ (\\%)} & \\makecell{$\\Delta$ vs CNN\\\\(pp)} & \\makecell{$p$\\\\(Holm)} & \\makecell{s per\\\\epoch} \\\\"]
    return tabular("{@{}lrcccrrr@{}}", header, rows)


def tab_exp2():
    """Table 5: Experiment 2, the quanvolution kernels against the linear kernels CNN1 and CNN4."""
    s = csv("paper_exp2_summary.csv", index_col=0)
    lr = csv("paper_exp2_lrcheck.csv")
    val = lr[lr.chosen].set_index("model")["mean"]
    # Trainable parameters of the kernel, and of the whole model: the kernel plus the linear head
    # (650 parameters after four output channels, 170 after one), as counted in the notebook.
    kernel = {"CNN4": 16, "CNN1": 4, "QNV": 4, "QNV-F7": 4}
    total = {"CNN4": 666, "CNN1": 174, "QNV": 654, "QNV-F7": 654}
    paper = {"CNN4": "66 $\\pm$ 2", "QNV": "67 $\\pm$ 1", "QNV-F7": "67 $\\pm$ 1", "CNN1": "53 $\\pm$ 2"}  # as reported by Senokosov et al.
    rows = []
    for m in s.sort_values("full_ep100_mean", ascending=False).index:
        r = s.loc[m]
        rows.append(f"{m} & {kernel.get(m, 8)} & {total.get(m, 658)} & {r.lr:g} & {100 * val[m]:.1f} & "
                    f"{pm(100 * r.test100_ep20_mean, 100 * r.test100_ep20_sd, 1)} & {pm(100 * r.full_ep20_mean, 100 * r.full_ep20_sd, 1)} & "
                    f"{pm(100 * r.full_ep100_mean, 100 * r.full_ep100_sd, 1)} & {paper.get(m, '--')} \\\\")
    header = ["Model & \\makecell{Kernel\\\\params} & \\makecell{Total\\\\params} & LR & \\makecell{Val.\\ acc.\\\\at LR (\\%)} & "
              "\\makecell{Epoch 20,\\\\100 test (\\%)} & \\makecell{Epoch 20,\\\\full test (\\%)} & \\makecell{Epoch 100,\\\\full test (\\%)} & "
              "\\makecell{Senokosov et al.,\\\\epoch 20 (\\%)} \\\\"]
    return tabular("{@{}lrrcccccc@{}}", header, rows)


def tab_exp2_tests():
    """Table 6: Experiment 2, Welch tests on the full test set after epoch 100."""
    rows = [f"{r.comparison.replace(' - ', ' $-$ ')} & {signed(r.diff_pp, 2)} & {num(r.welch_t, 2)} & {p_fmt(r.p_holm)} \\\\"
            for r in csv("paper_exp2_tests.csv").itertuples()]
    header = ["Comparison (full test set, epoch 100) & $\\Delta$ (pp) & Welch $t$ & $p$ (Holm) \\\\"]
    return tabular("{@{}lrrc@{}}", header, rows)


def tab_noise():
    """Table 8: noise-to-signal ratio of the circuits on random inputs."""
    nz = csv("paper_noise_metrics.csv")
    nsr = nz[nz.metric == "NSR"].pivot(index="circuit", columns="noise", values="value")
    st = csv("paper_noise_structure.csv").set_index("circuit")
    aer = csv("paper_noise_aer.csv")
    sh, to = aer[aer.backend == "Sherbrooke"].set_index("circuit"), aer[aer.backend == "Torino"].set_index("circuit")
    rows = [f"{c} & {st.loc[c, 'cnots']} & {st.loc[c, 'cnot_depth_min']} & {nsr.loc[c, 'Sherbrooke-like']:.4f} & {nsr.loc[c, 'Torino-like']:.4f} & "
            f"{sh.loc[c, 'native_2q']} & {sh.loc[c, 'NSR']:.4f} & {to.loc[c, 'native_2q']} & {to.loc[c, 'NSR']:.4f} \\\\" for c in noise_order()]
    rows += ["\\addlinespace", group_row("As drawn by Senokosov et al.", 9)]
    dr = csv("paper_noise_drawn_circuits.csv").set_index("circuit")
    for c in ["QNV-F7", "PAR-NN"]:
        r = dr.loc[c]
        rows.append(f"{c} & {int(r.cnots)} & {int(r.cnot_depth_min)} & {r.nsr_sherbrooke_like:.4f} & {r.nsr_torino_like:.4f} & "
                    f"{int(r.sherbrooke_2q)} & {r.sherbrooke_aer_nsr:.4f} & {int(r.torino_2q)} & {r.torino_aer_nsr:.4f} \\\\")
    header = [" & & & \\multicolumn{2}{c}{PennyLane model} & \\multicolumn{4}{c}{Transpiled, Qiskit Aer} \\\\",
              "\\cmidrule(lr){4-5}\\cmidrule(lr){6-9}",
              " & & & & & \\multicolumn{2}{c}{FakeSherbrooke} & \\multicolumn{2}{c}{FakeTorino} \\\\",
              "\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
              "Circuit & CNOTs & \\makecell{Min.\\ CNOT\\\\depth} & \\makecell{Sherbrooke-\\\\like} & \\makecell{Torino-\\\\like} & "
              "\\makecell{2q\\\\gates} & NSR & \\makecell{2q\\\\gates} & NSR \\\\"]
    return tabular("{@{}lcccccccc@{}}", header, rows)


def noise_order():
    """The circuits from least to most noise under the Sherbrooke-like model."""
    nz = csv("paper_noise_metrics.csv")
    s = nz[(nz.metric == "NSR") & (nz.noise == "Sherbrooke-like")].set_index("circuit").value
    return list(s.loc[CIRCUITS].sort_values().index)


def tab_shots():
    """Table 9: shots needed for a 10% noise-to-signal ratio from shot noise alone."""
    s = csv("paper_noise_shots.csv")

    def row(c, run):
        i = s[(s.circuit == c) & (s.noise == "ideal") & (s.run == run)].iloc[0]
        n = s[(s.circuit == c) & (s.noise == "Sherbrooke-like") & (s.run == run)].iloc[0]
        return f"{c} & {i.signal_rms_ideal:.3f} & {int(i.shots_for_10pct):,} & {int(n.shots_for_10pct):,} & {n['NSR@1024']:.3f} \\\\"

    # run 1: the noise analysis of the paper's circuits; run 2: its repeat, which added the circuits as drawn
    rows = [row(c, 1) for c in noise_order()] + ["\\addlinespace", group_row("As drawn by Senokosov et al.", 5)] + [row(c, 2) for c in ["QNV-F7", "PAR-NN"]]
    header = ["Circuit & \\makecell{Signal RMS\\\\(ideal)} & \\makecell{Shots for 10\\%\\\\(noise-free)} & \\makecell{Shots for 10\\%\\\\(Sherbrooke-like)} & "
              "\\makecell{NSR at 1024 shots\\\\(Sherbrooke-like)} \\\\"]
    return tabular("{@{}lcccc@{}}", header, rows)


def tab_noise_acc():
    """Table 10: change in test accuracy when the trained classifiers run their quantum layers with noise."""
    a = csv("paper_noise_trained_acc.csv")

    def acc(model, c, noise, shots="exact"):
        return a[(a.model == model) & (a.circuit == c) & (a.noise == noise) & (a.shots == shots)].acc.iloc[0]

    rows = []
    for j, (model, circs) in enumerate([("HQNN-Parallel", ["C0", "C1", "C2", "C3", "C4", "PAR", "PAR-NN"]),
                                        ("HQNN-Quanv", ["QNV", "QNV-F7", "C0-4q", "C1-4q", "C2-4q", "C3-4q", "C4-4q"])]):
        if j:
            rows.append("\\midrule")
        for i, c in enumerate(circs):
            base = acc(model, c, "noise-free")
            noisy = [acc(model, c, "depolarizing p2=0.03"), acc(model, c, "Sherbrooke-like"), acc(model, c, "Sherbrooke-like", "1024"),
                     acc(model, c, "Torino-like")]
            rows.append(f"{model if i == 0 else ''} & {c} & {100 * base:.2f} & " + " & ".join(signed(100 * (v - base), 2) for v in noisy) + " \\\\")
    header = ["Model & Circuit & \\makecell{Noise-free\\\\acc.\\ (\\%)} & \\makecell{$p_2{=}0.03$\\\\exact} & \\makecell{Sherbrooke-like\\\\exact} & "
              "\\makecell{Sherbrooke-like\\\\1024 shots} & \\makecell{Torino-like\\\\exact} \\\\"]
    return tabular("{@{}llccccc@{}}", header, rows)


def tab_design():
    """Table 11: the four-qubit kernels and what each design choice changes in the circuit (random inputs)."""
    rows = []
    for i, (g, grp) in enumerate(csv("design_kernels.csv").groupby("group", sort=False)):
        if i:
            rows.append("\\addlinespace")
        rows.append(group_row(g, 10))
        for r in grp.itertuples():
            freq = "--" if pd.isna(r.max_freq) else f"{int(r.max_freq)}"
            rms = "0" if r.signal_rms == 0 else f"{r.signal_rms:.2f}"
            nsr = "--" if pd.isna(r.nsr_sherbrooke) else f"{r.nsr_sherbrooke:.3f}"
            shots = "--" if pd.isna(r.shots_for_10pct) else f"{int(r.shots_for_10pct):,}"
            rows.append(f"{r.name_in_paper} & {r.change} & {r.params} & {r.dead_params} & {r.cnots} & {r.pixels_per_output:.2f} & "
                        f"{freq} & {rms} & {nsr} & {shots} \\\\")
    header = ["Kernel & Design & Params & Dead & CNOTs & \\makecell{Pixels/\\\\output} & Freq. & RMS & NSR & Shots \\\\"]
    return tabular("{\\textwidth}{@{}l Y r r r r r r r r@{}}", header, rows, env="tabularx")


ORDER3 = [("Experiment 2 kernels", ["C0-4q", "C1-4q", "C2-4q", "C3-4q", "C4-4q", "QNV", "QNV-F7"]), ("Entangling pattern", ["chain-4q", "all2all-4q"]),
          ("Readout basis", ["C1-4q-Xro", "C1-4q-Zro"]), ("Encoding and block", ["C1-4q-RX", "C1-4q-Rot"]),
          ("Depth and re-uploading", ["C1-4q-L2", "C1-4q-L2RU", "C1-4q-L3RU", "C0-4q-L2RU", "C0-4q-L3RU", "QNV-L2RU", "QNV-L3RU"]),
          ("Classical kernels", ["CNN4", "CNN1"])]


def tab_exp3():
    """Table 12: Experiment 3, every kernel trained at its tuned setting, full test set after epoch 100 (five seeds)."""
    sm = csv("paper_exp3_summary.csv").set_index("kernel")
    t = csv("paper_exp3_tests.csv")
    t = t[t.pre_specified]  # the post hoc tests are reported in the text
    vs_cnn4 = {r.comparison.split(" - ")[0]: r for r in t[t.family == "vs CNN4"].itertuples()}
    vs_base = {r.comparison.split(" - ")[0]: r for r in t[t.family == "vs base"].itertuples()}
    rows = []
    for i, (g, ks) in enumerate(ORDER3):
        if i:
            rows.append("\\addlinespace")
        rows.append(group_row(g, 10))
        for k in ks:
            r = sm.loc[k]
            a = "-- & -- & --"
            if k in vs_cnn4:
                c = vs_cnn4[k]
                a = f"{signed(c.diff_pp, 2)} & [{signed(c.ci90_lo_pp, 2)}, {signed(c.ci90_hi_pp, 2)}] & {p_fmt(c.p_welch_holm)}"
            b = "-- & -- & --"
            if k in vs_base:
                c = vs_base[k]
                base = c.comparison.split(" - ")[1]
                b = f"{NAME.get(base, base)} & {signed(c.diff_pp, 2)} & {p_fmt(c.p_welch_holm)}"
            rows.append(f"{NAME.get(k, k)} & {r.lr:.2g} & {r.scale_over_pi:.2f} & {pm(r.full_acc_ep100_mean, r.full_acc_ep100_sd, 1)} & {a} & {b} \\\\")
    header = [" & & & & \\multicolumn{3}{c}{Against tuned CNN4} & \\multicolumn{3}{c}{Against the kernel it changes} \\\\",
              "\\cmidrule(lr){5-7}\\cmidrule(l){8-10}",
              "Kernel & LR & $s/\\pi$ & Acc.\\ (\\%) & $\\Delta$ (pp) & 90\\% CI (pp) & $p$ (Holm) & Base & $\\Delta$ (pp) & $p$ (Holm) \\\\"]
    return tabular("{@{}lccc rcc lrc@{}}", header, rows)


def tab_equiv():
    """Table 7: equivalence tests (two one-sided tests, Holm-corrected) at the margins delta."""
    e = csv("paper_equivalence.csv", dtype={"experiment": str})
    blocks = [("1", "Experiment 1: MNIST, test accuracy after epoch 10, three seeds per model", 3),
              ("1 (Medical MNIST)", "Experiment 1: Medical MNIST, test accuracy after epoch 20, three seeds per model", 3),
              ("1 (CIFAR-10)", "Experiment 1: CIFAR-10, test accuracy after epoch 50, three seeds per model", 2),
              ("2", "Experiment 2: full test set after epoch 100, ten seeds per model", 2)]  # Experiment 3 is in Table 12
    rows = []
    for i, (exp, title, d) in enumerate(blocks):
        if i:
            rows.append("\\addlinespace")
        rows.append(group_row(title, 7))
        for r in e[e.experiment == exp].itertuples():
            f = lambda x: f"${x:+.{d}f}$"  # noqa: E731
            rows.append(f"{r.comparison.replace(' - ', ' $-$ ')} & {f(r.diff_pp)} & [{f(r.ci90_lo)}, {f(r.ci90_hi)}] & {r.bound:.{d}f} & "
                        f"{r.margin:g} & {p_tost(r.p_tost_holm)} & {r.verdict} \\\\")
    header = ["Comparison & $\\Delta$ (pp) & 90\\% CI (pp) & Bound (pp) & $\\delta$ (pp) & $p_{\\mathrm{TOST}}$ & Verdict \\\\"]
    return tabular("{@{}lrcrrrl@{}}", header, rows)


TABLES = {"tab_exp1": tab_exp1, "tab_equiv": tab_equiv, "tab_exp1_extra": tab_exp1_extra, "tab_exp2": tab_exp2, "tab_exp2_tests": tab_exp2_tests,
          "tab_noise": tab_noise, "tab_shots": tab_shots, "tab_noise_acc": tab_noise_acc, "tab_design": tab_design, "tab_exp3": tab_exp3}

if __name__ == "__main__":
    check = "--check" in sys.argv
    differ = 0
    for name, make in TABLES.items():
        text, path = make(), OUT / f"{name}.tex"
        if not check:
            path.write_text(text)
            print("wrote", path.name)
        elif path.read_text() == text:
            print("same", path.name)
        else:
            differ += 1
            print("DIFFERS", path.name)
            sys.stdout.writelines(difflib.unified_diff(path.read_text().splitlines(True), text.splitlines(True), "paper", "rebuilt"))
    sys.exit(1 if differ else 0)
