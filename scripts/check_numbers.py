"""Check the numbers quoted in the text of the paper against the data in data/ (and the run records in raw/).

    python scripts/check_numbers.py          # one line per check; exit status 1 if any check fails

Each check computes a number, or a phrase with its numbers, from the data, formats it as the paper typesets it, and
looks for it in paper/hqnn_reproduction_paper.tex. A check fails when the phrase is missing, which also happens when
the wording around a number is edited; read the phrase it prints before concluding that a number is wrong.
The tables are checked by make_tables.py --check and the figures redrawn by make_figures.py.
"""
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA, RAW = ROOT / "data", ROOT / "raw" / "hqcnn_results"
TEX = (ROOT / "paper" / "hqnn_reproduction_paper.tex").read_text(encoding="utf-8")
RESULTS = []


def csv(name, **kw):
    return pd.read_csv(DATA / name, **kw)


def check(label, phrase, ok=True):
    """Pass if the phrase is in the text (and the condition ok, where the phrase cannot carry the number itself)."""
    RESULTS.append((label, phrase, bool(ok) and phrase in TEX))


def sci(p, digits=1):
    """A power of ten as the paper typesets it: 1.2\\times10^{-3}, or 6\\times10^{-5} with digits=0."""
    m, e = f"{p:.{digits}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def p23(p):
    return f"{p:.2f}" if p >= 0.1 else f"{p:.3f}"


def fpx(v):
    """Pixels per output: one decimal for whole and half values (3.0, 2.5), else as many as needed (3.25)."""
    return f"{v:.1f}" if float(v * 2).is_integer() else f"{v:g}"


def spearman_exact(x, y):
    """Spearman's rho and its exact two-sided p-value over all permutations (small n)."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    r0 = np.corrcoef(rx, ry)[0, 1]
    rs = [np.corrcoef(rx, ry[list(q)])[0, 1] for q in permutations(range(len(rx)))]
    return r0, np.mean(np.abs(rs) >= abs(r0) - 1e-12)


def experiments_1_2_and_noise():
    """Sections 4.1, 4.3 and 4.4."""
    s1, t1 = csv("paper_exp1_summary.csv", index_col=0), csv("paper_exp1_tests.csv").set_index("comparison")
    s2, t2 = csv("paper_exp2_summary.csv", index_col=0), csv("paper_exp2_tests.csv").set_index("comparison")
    nz, aer, acc = csv("paper_noise_metrics.csv"), csv("paper_noise_aer.csv"), csv("paper_noise_trained_acc.csv")
    sh, st = csv("paper_noise_shots.csv"), csv("paper_noise_structure.csv").set_index("circuit")
    drawn = pd.read_csv(RAW / "noise" / "noise_circuit_errors.csv")  # the repeat run, which added the circuits as drawn
    P = lambda x, d=2: f"{100 * x:.{d}f}"  # noqa: E731
    pm = lambda m, s, d: f"{100 * m:.{d}f}\\pm{100 * s:.{d}f}"  # noqa: E731
    M = lambda metric, noise: nz[(nz.metric == metric) & (nz.noise == noise)].set_index("circuit").value  # noqa: E731
    # Experiment 1
    for m, col in [("PAR", "ep10"), ("PAR", "best"), ("CNN", "ep10"), ("CNN", "best"), ("C0", "ep10")]:
        check(f"Exp 1 {m}, {col}", pm(s1.loc[m, f"acc_{col}_mean"], s1.loc[m, f"acc_{col}_sd"], 2))
    cc = s1.loc[["C0", "C1", "C2", "C3", "C4"], "acc_ep10_mean"]
    check("Exp 1 C0-C4 range", f"{P(cc.min())}--{P(cc.max())}")
    check("Exp 1 range of all models", f"{P(s1.acc_ep10_mean.min())}--{P(s1.acc_ep10_mean.max())}")
    cc = s1.loc[["C1", "C2", "C3", "C4"], "acc_ep10_mean"]
    check("Exp 1 C1-C4 range", f"({P(cc.min())}--{P(cc.max())}\\%)")
    check("Exp 1 PAR - CNN", f"${t1.loc['PAR - CNN', 'diff_pp']:+.3f}$")
    dd = t1.loc[[f"C{i} - CNN" for i in range(5)], "diff_pp"]
    check("Exp 1 C0-C4 - CNN range", f"${dd.min():.3f}$ to ${dd.max():.3f}$")
    check("Exp 1 C4 - CNN, Holm p", f"$p={t1.loc['C4 - CNN', 'p_holm']:.4f}$")
    # Experiment 2
    for m, col in [("QNV", "test100_ep20"), ("CNN4", "test100_ep20"), ("CNN1", "test100_ep20"), ("CNN4", "full_ep100"), ("QNV", "full_ep100"),
                   ("CNN1", "full_ep100"), ("C0-4q", "full_ep100"), ("QNV", "train_ep20"), ("CNN4", "train_ep20"), ("CNN1", "train_ep20")]:
        check(f"Exp 2 {m}, {col}", pm(s2.loc[m, col + "_mean"], s2.loc[m, col + "_sd"], 1))
    check("Exp 2 CNN4 lead, 100 test images", f"leads by {100 * (s2.loc['CNN4', 'test100_ep20_mean'] - s2.loc['QNV', 'test100_ep20_mean']):.1f}")
    check("Exp 2 QNV - CNN4", f"${t2.loc['QNV - CNN4', 'diff_pp']:.2f}$")
    check("Exp 2 QNV - CNN1", f"${t2.loc['QNV - CNN1', 'diff_pp']:+.2f}$")
    check("Exp 2 C0-4q - QNV", f"{t2.loc['C0-4q - QNV', 'diff_pp']:.2f}\\,pp above QNV")
    check("Exp 2 C0-4q - CNN4", f"{-t2.loc['C0-4q - CNN4', 'diff_pp']:.2f}\\,pp below CNN4")
    e = t2.loc[[f"C0-4q - C{i}-4q" for i in range(1, 5)], "diff_pp"]
    check("Exp 2 entangling cost", f"{e.min():.2f}--{e.max():.2f}")
    check("Exp 2 entangling cost, rounded", f"{e.min():.1f}--{e.max():.1f}")
    check("Exp 2 CNN4 on 100 and 10,000 images", f"{P(s2.loc['CNN4', 'test100_ep100_mean'], 1)}\\% against {P(s2.loc['CNN4', 'full_ep100_mean'], 1)}\\%")
    check("Exp 2 QNV - CNN1, Holm p", f"$p={t2.loc['QNV - CNN1', 'p_holm']:.2f}$")
    # Noise
    sl, tl, ro = M("NSR", "Sherbrooke-like"), M("NSR", "Torino-like"), M("NSR", "Sherbrooke: relaxation only")
    check("NSR range, Sherbrooke-like", f"{sl.min():.3f} ({sl.idxmin()}) to {sl.max():.3f} ({sl.idxmax()})")
    check("NSR range, Torino-like", f"{tl.min():.3f} to {tl.max():.3f}")
    check("NSR range, relaxation only", f"{ro.min():.4f} ({ro.idxmin()}) to {ro.max():.3f} ({ro.idxmax()})")
    asd = M("NSR", "Sherbrooke-like, CNOTs as drawn")
    for c in ["C2", "C3", "C4"]:
        check(f"NSR of {c} with its CNOTs as drawn", f"{asd[c]:.4f} to {sl[c]:.4f} ({c})")
    A = aer.set_index(["backend", "circuit"]).NSR
    check("NSR on FakeSherbrooke", f"{A['Sherbrooke', 'C0']:.3f} (C0) and {A['Sherbrooke', 'QNV']:.3f} (QNV) to {A['Sherbrooke', 'PAR']:.3f} (PAR)")
    check("NSR range on FakeTorino", f"{A['Torino'].min():.3f} to {A['Torino'].max():.3f}")
    cal, five = pd.DataFrame({"a": sl, "b": tl, "c": A["Sherbrooke"], "d": A["Torino"]}), ["C1", "C2", "C3", "C4"]
    r = [cal.loc["PAR", k] / cal.loc[five, k] for k in cal]
    check("NSR of PAR over C1-C4", f"{min(x.min() for x in r):.1f}--{max(x.max() for x in r):.1f}")
    ret, unc = M("retention", "Sherbrooke-like"), M("uncorrectable_NSR", "Sherbrooke-like")
    dw = drawn[drawn.noise == "Sherbrooke-like"].set_index("circuit")
    check("retention and uncorrectable NSR",
          f"from {dw.loc['PAR-NN', 'retention']:.2f} (PAR-NN) and {ret['PAR']:.2f} (PAR) to {ret.max():.2f} ({ret.idxmax()}), while the uncorrectable "
          f"NSR was {unc['PAR']:.3f} for PAR, {dw.loc['PAR-NN', 'uncorrectable_NSR']:.3f} for PAR-NN and at most "
          f"{max(unc.drop('PAR').max(), dw.loc['QNV-F7', 'uncorrectable_NSR']):.3f} for the other circuits",
          ok=ret.idxmin() == "PAR" and dw.loc["PAR-NN", "retention"] < ret.min())
    S = sh[sh.run == 1].set_index(["noise", "circuit"])
    n0 = S.loc["ideal"].shots_for_10pct
    check("shots for 10%, noise-free", f"{int(n0['C0'])} (C0) and {int(n0['QNV'])} (QNV) to {int(n0.max()):,} ({n0.idxmax()})")
    check("shots for 10%, Sherbrooke-like", f"{int(S.loc['Sherbrooke-like'].shots_for_10pct.min())} to {int(S.loc['Sherbrooke-like'].shots_for_10pct.max()):,}")
    rms = S.loc["ideal"].signal_rms_ideal
    check("signal RMS of C0 and QNV", f"RMS of {rms['C0']:.2f} and {rms['QNV']:.2f}")
    check("signal RMS of C1-C4", f"{rms[five].min():.2f}--{rms[five].max():.2f}")
    ratio = n0[five] / n0["C0"]
    check("shots of C1-C4 over C0", f"{int(ratio.min())} to {int(ratio.max())} times")
    acc["k"] = acc.noise + "|" + acc.shots.astype(str)
    pv = acc.pivot_table(index=["model", "circuit"], columns="k", values="acc")
    d1024 = 100 * (pv["Sherbrooke-like|1024"] - pv["noise-free|exact"])
    q = -d1024["HQNN-Quanv"]
    check("trained classifiers at 1,024 shots",
          f"the HQNN-Parallel models changed by at most {d1024['HQNN-Parallel'].abs().max():.2f}\\,pp, but the low-signal kernels lost {q['C1-4q']:.2f}\\,pp "
          f"(C1-4q) and {q['C2-4q']:.2f}\\,pp (C2-4q), against {q['QNV']:.2f}\\,pp for QNV, {q['QNV-F7']:.2f}\\,pp for QNV-F7 and {q['C0-4q']:.2f}\\,pp for C0-4q")
    dex = pd.DataFrame({c: 100 * (pv[c] - pv["noise-free|exact"]) for c in pv.columns if c.endswith("|exact") and c != "noise-free|exact"})
    dq = dex.loc["HQNN-Quanv"]
    check("trained classifiers, exact noisy values",
          f"changed by at most {dex.loc['HQNN-Parallel'].abs().max().max():.2f}\\,pp for HQNN-Parallel and at most {dq.abs().max().max():.1f}\\,pp for "
          f"HQNN-Quanv, where losses were at most {-dq.drop('QNV-F7').min().min():.2f}\\,pp except for QNV-F7, which lost "
          f"{-dq.loc['QNV-F7', 'Sherbrooke-like|exact']:.2f}\\,pp under the Sherbrooke-like model and {-dq.loc['QNV-F7', 'depolarizing p2=0.03|exact']:.2f}\\,pp at $p_2=0.03$")
    rat = pd.DataFrame({p: M("NSR", f"depolarizing p2={p:g}") / p for p in (0.001, 0.003, 0.01, 0.03)})
    rr = lambda cs: f"{rat.loc[cs].min().min():.1f}--{rat.loc[cs].max().max():.1f}"  # noqa: E731
    check("NSR per unit p2, C3 and C4", f"{rr(['C3', 'C4'])} for C3 and C4")
    check("NSR per unit p2, C1 and C2", f"{rr(['C1', 'C2'])} for C1 and C2")
    check("NSR per unit p2, PAR", f"{rr(['PAR'])} for PAR")
    lc = st.mean_cnots_in_lightcone
    check("light cone, C3 and C4", f"{lc[['C3', 'C4']].min():.1f}--{lc[['C3', 'C4']].max():.1f} for C3 and C4")
    check("light cone, C2 and C1", f"{lc[['C2', 'C1']].min():.1f}--{lc[['C2', 'C1']].max():.1f} for C2 and C1")


def design_analysis():
    """Section 4.5, and the comparison with Kashif et al. (2025)."""
    D = csv("design_kernels.csv").set_index("kernel")
    e2 = csv("paper_exp2_summary.csv", index_col=0)
    p5 = csv("design_hqnn_parallel_reupload.csv").set_index("circuit")
    pf, mc = csv("design_product_forms.csv").set_index("kernel"), csv("design_factor_rule_check.csv").set_index("kernel")
    K = csv("kashif2025_derived.csv", index_col=0)["value"]
    f1, f2, f3 = (lambda v: f"{v:.1f}"), (lambda v: f"{v:.2f}"), (lambda v: f"{v:.3f}")
    a2 = lambda k: f1(100 * e2.loc[k, "full_ep100_mean"])  # noqa: E731
    px, nsr, shots, rms = D.pixels_per_output, D.nsr_sherbrooke, D.shots_for_10pct, D.signal_rms
    check("C0-4q at one pixel", f"{a2('C0-4q')}\\% at one pixel")
    check("C4, C2, C3, C1 accuracies", f"then {a2('C4-4q')}\\%, {a2('C2-4q')}\\%, {a2('C3-4q')}\\% and {a2('C1-4q')}\\%")
    check("C4, C2, C3, C1 pixels", f"at {fpx(px['C4-4q'])}, {fpx(px['C2-4q'])}, {fpx(px['C3-4q'])} and {fpx(px['C1-4q'])} pixels")
    check("QNV pixels and accuracy", f"at {fpx(px['QNV'])} pixels and {a2('QNV')}\\%")
    check("X readout pixels", f"multiplies {fpx(px['C1-4q-Xro'])} pixels")
    check("chain and all-to-all pixels", f"{fpx(px['chain-4q'])} with a chain or all-to-all", ok=px["chain-4q"] == px["all2all-4q"])
    c14 = px[["C1-4q", "C2-4q", "C3-4q", "C4-4q"]]
    check("C1-C4 pixel range", f"{fpx(c14.min())} to {fpx(c14.max())} on average")
    check("C3 - C1, Exp 2", f"differed by only {f1(100 * (e2.loc['C3-4q', 'full_ep100_mean'] - e2.loc['C1-4q', 'full_ep100_mean']))}\\,pp")
    C5 = ["C0-4q", "C1-4q", "C2-4q", "C3-4q", "C4-4q"]
    rho, pex = spearman_exact(px[C5], e2.loc[C5, "full_ep100_mean"])
    check("Spearman, pixels, Exp 2", f"Spearman $\\rho={rho:.0f}$, exact $p={pex:.3f}$")
    r_rms, r_nsr, r_sh = (stats.spearmanr(D.loc[C5, c], e2.loc[C5, "full_ep100_mean"]).statistic for c in ["signal_rms", "nsr_sherbrooke", "shots_for_10pct"])
    check("Spearman, RMS, NSR and shots, Exp 2",
          f"same order as accuracy ($\\rho={r_rms:.0f}$) and the noise and shot cost rose in nearly the same order ($|\\rho|={abs(r_nsr):.1f}$)",
          ok=round(abs(r_nsr), 1) == round(abs(r_sh), 1))
    runs = csv("paper_exp2_runs.csv")
    r = runs.merge(e2[["lr"]].rename(columns={"lr": "lr_chosen"}), left_on="model", right_index=True)
    r = r[(r.epoch == 100) & r.seed.between(0, 9) & np.isclose(r.lr, r.lr_chosen) & r.full_acc.notna() & r.model.isin(C5[1:])]
    fit = stats.linregress(px[r.model].values, 100 * r.full_acc.values)
    check("slope per pixel, Exp 2", f"${f1(-fit.slope)}\\pm{f1(fit.stderr)}$\\,pp per additional pixel (least squares on {len(r)} seed-level accuracies, "
                                    f"$p={sci(fit.pvalue, 0)}$)")
    check("RMS of C0-4q and C1-4q", f"falls from {f2(rms['C0-4q'])} in C0-4q to {f2(rms['C1-4q'])} in C1-4q")
    dev = (1 - rms[mc.index] / mc.expected_rms).abs().max()
    check("factor rule", f"within {100 * dev:.1f}\\% of this rule")
    check("shots of C0-4q and C1-4q", f"rise from {int(shots['C0-4q'])} to {int(shots['C1-4q']):,}")
    check("shots of QNV and C1-4q-Z", f"{int(shots['QNV'])} for QNV and {int(shots['C1-4q-Zro'])} for C1-4q with $Z$ readout")
    check("dead parameters of C1-4q-Z", "the four $R_Z$ angles have no effect", ok=D.dead_params["C1-4q-Zro"] == 4)
    check("product forms", "to within $10^{-15}$", ok=pf.max_deviation.max() < 1e-15)
    check("single-layer circuits", f"For all {len(pf)} single-layer circuits (the {pf.index.isin(D.index).sum()} single-layer kernels")
    variants = ~D.group.isin(["Experiment 2 kernels", "As drawn by Senokosov et al."])
    check("number of variants", f"{variants.sum()} variants of the four-qubit kernels")
    ru = D[D.reupload]
    check("frequencies with re-uploading", "from 1 to $L$", ok=(ru.layers == ru.max_freq).all() and D.max_freq["C1-4q-L2"] == 1)
    check("NSR of C0-4q with re-uploading", f"NSR {f3(nsr['C0-4q'])} to {f3(nsr['C0-4q-L3RU'])}")
    check("shots of C0-4q with re-uploading", f"fewer shots needed ({int(shots['C0-4q'])} to {int(shots['C0-4q-L3RU'])})")
    lc = D.cnots_in_lightcone
    check("light cone of C1-4q with layers", f"{lc['C1-4q']:g}, {lc['C1-4q-L2RU']:g} and {lc['C1-4q-L3RU']:g} CNOTs")
    check("NSR of C1-4q with layers", f"NSR rose from {f3(nsr['C1-4q'])} to {f3(nsr['C1-4q-L2RU'])} and {f3(nsr['C1-4q-L3RU'])}")
    check("retention of C1-4q with layers", f"retention falling from {f2(D.retention['C1-4q'])} to {f2(D.retention['C1-4q-L3RU'])}")
    check("depth against re-uploading, NSR", f"(NSR {f3(nsr['C1-4q-L2'])} against {f3(nsr['C1-4q-L2RU'])})")
    check("RMS and shots of C1-4q with two layers",
          f"rose from {f2(rms['C1-4q'])} to {f2(rms['C1-4q-L2RU'])}, and the shots needed fell from {int(shots['C1-4q']):,} to {int(shots['C1-4q-L2RU']):,}")
    check("pixels of multi-layer C1-4q", "depend on all four pixels", ok=(px[["C1-4q-L2RU", "C1-4q-L3RU"]] == 4).all())
    on = D[rms > 0]
    xx, yy = np.r_[on.cnots_in_lightcone, p5.mean_cnots_in_lightcone], np.r_[on.nsr_sherbrooke, p5.nsr_sherbrooke]
    fit = stats.linregress(xx, yy)
    check("NSR against light cone, fit", f"Pearson $r={f2(fit.rvalue)}$, {f3(fit.slope)} per CNOT")
    check("NSR against light cone, circuits", f"all {len(on)} four-qubit kernels with non-zero output and the {len(p5)} five-qubit circuits")
    check("NSR against light cone, abstract", f"Across {len(xx)} circuits, the noise grew linearly")
    check("NSR against light cone, caption", f"fit to all {len(xx)} circuits ($r={f2(fit.rvalue)}$)")
    l3 = p5.loc[["C1-L3RU", "C2-L3RU", "C3-L3RU", "C4-L3RU"], "nsr_sherbrooke"]
    check("five-qubit circuits with three layers",
          f"NSRs of {f2(l3.min())} to {f2(l3.max())} against PAR's {f2(p5.loc['PAR', 'nsr_sherbrooke'])}, while the re-uploading C0 stays at {f3(p5.loc['C0-L3RU', 'nsr_sherbrooke'])}")
    # Kashif et al. (2025): values that their reported formulas and counts give (data/kashif2025_derived.csv)
    ratio = sorted([K["sel_over_cls_flops10_abstract"], K["sel_over_cls_flops10_text"]])
    check("Kashif, ratio at 10 features", f"{f1(ratio[0])}--{f1(ratio[1])} times the classical FLOPs")
    check("Kashif, table row", f"from {f1(ratio[0])}--{f1(ratio[1])}$\\times$ the classical FLOPs at 10 features")
    for n in (10, 110):
        lo, hi = sorted(round(K[f"cls_flops{n}_{w}"], -1) for w in ("text", "abstract"))
        check(f"Kashif, FLOPs at {n} features", f"{int(K[f'sel_flops{n}']):,} against about {int(lo):,}--{int(hi):,}")
    check("Kashif, growth rate", f"{f1(100 * K['sel_rate_check'])}\\% for the hybrid")
    check("state-vector FLOPs", f"takes {int(K['sv_forward_product'])} to {int(K['sv_forward_direct'])} real FLOPs")


def extra_datasets_and_experiment_3():
    """Sections 3.6, 4.2 and 4.6, and the abstract."""
    S, T = csv("paper_exp3_summary.csv").set_index("kernel"), csv("paper_exp3_tests.csv")
    C, R3 = csv("paper_exp3_correlations.csv").set_index("metric"), csv("paper_exp3_runs.csv")
    ES, EE, ET, ER = csv("paper_extra_summary.csv"), csv("paper_extra_equivalence.csv"), csv("paper_extra_tests.csv"), csv("paper_extra_runs.csv")
    s2, D = csv("paper_exp2_summary.csv", index_col=0), csv("design_kernels.csv").set_index("kernel")
    tr = lambda c: T[T.comparison == c].iloc[0]  # noqa: E731
    es = lambda ds, m: ES[(ES.dataset == ds) & (ES.model == m)].iloc[0]  # noqa: E731
    e_ = lambda ds, c: EE[(EE.dataset == ds) & (EE.comparison == c)].iloc[0]  # noqa: E731
    et = lambda ds, c: ET[(ET.dataset == ds) & (ET.comparison == c)].iloc[0]  # noqa: E731
    acc = lambda ds, m: f"${100 * es(ds, m).mean_test_acc:.2f}\\pm{100 * es(ds, m).sd:.2f}\\%$"  # noqa: E731
    # Medical MNIST and CIFAR-10
    for ds in ["medmnist", "cifar10"]:
        for m in ["PAR", "C0", "CNN"]:
            check(f"{ds} {m}, accuracy", acc(ds, m))
            check(f"{ds} {m}, parameters", f"{int(es(ds, m).params):,}")
    check("abstract, CIFAR-10", f"${100 * es('cifar10', 'PAR').mean_test_acc:.1f}$ against ${100 * es('cifar10', 'CNN').mean_test_acc:.1f}\\%$")
    err = ER[ER.dataset == "medmnist"].assign(e=lambda d: (1 - d.test_acc) * 11791).groupby("model").e.mean()
    check("Medical MNIST errors", f"{err['PAR']:.1f}, {err['C0']:.1f} and {err['CNN']:.1f} of the 11,791")
    check("Medical MNIST PAR - CNN",
          f"{e_('medmnist', 'PAR - CNN').diff_pp:.3f}\\,pp, was not significant (Holm $p={et('medmnist', 'PAR - CNN').p_welch_holm:.2f}$)")
    check("Medical MNIST bound", f"equivalent within {EE[EE.dataset == 'medmnist'].equiv_bound_pp.max():.2f}\\,pp")
    gap = sorted(es("cifar10", m).paper_pct - 100 * es("cifar10", m).mean_test_acc for m in ["PAR", "CNN"])
    check("CIFAR-10 below the reported accuracies", f"{gap[0]:.1f}--{gap[1]:.1f}\\,pp below")
    check("CIFAR-10 PAR - CNN", f"{e_('cifar10', 'PAR - CNN').diff_pp:.2f}\\,pp (Holm $p={et('cifar10', 'PAR - CNN').p_welch_holm:.2f}$)")
    check("CIFAR-10 bounds", f"reached {e_('cifar10', 'PAR - CNN').equiv_bound_pp:.2f}\\,pp for PAR against the CNN and {e_('cifar10', 'C0 - CNN').equiv_bound_pp:.2f}\\,pp")
    check("C0 - PAR on both datasets", f"a difference of {e_('medmnist', 'C0 - PAR').diff_pp:.3f}\\,pp on Medical MNIST, equivalent within "
                                       f"{e_('medmnist', 'C0 - PAR').equiv_bound_pp:.3f}\\,pp, and {e_('cifar10', 'C0 - PAR').diff_pp:.2f}\\,pp")
    rt = [es(d, "C0").sec_per_epoch / es(d, "PAR").sec_per_epoch for d in ["medmnist", "cifar10"]]
    check("time of C0 over PAR", f"in {100 * min(rt):.0f}--{100 * max(rt):.0f}\\% of its time")
    # Experiment 3: tuning
    for k, s in [("C0-4q", "0.65"), ("QNV", "0.63"), ("QNV-F7", "0.84")]:
        check(f"encoding scale of {k}", f"{s}\\pi", ok=f"{S.loc[k, 'scale_over_pi']:.2f}" == s)
    check("learning rate of QNV", f"learning rate of {S.loc['QNV', 'lr']:.2f}, {S.loc['QNV', 'lr'] / 0.01:.0f} times")
    check("learning rate of CNN4", f"({S.loc['CNN4', 'lr']:.4f} against 0.01")
    g = lambda k: S.loc[k, "full_acc_ep100_mean"] - S.loc[k, "exp2_full_acc_ep100_mean"]  # noqa: E731
    check("tuning gain, QNV", f"raised QNV by {g('QNV'):.1f}\\,pp, to ${S.loc['QNV', 'full_acc_ep100_mean']:.1f}\\pm{S.loc['QNV', 'full_acc_ep100_sd']:.1f}\\%$")
    check("tuning gain, C0-4q", f"C0-4q by {g('C0-4q'):.1f}\\,pp, to ${S.loc['C0-4q', 'full_acc_ep100_mean']:.1f}\\pm{S.loc['C0-4q', 'full_acc_ep100_sd']:.1f}\\%$")
    check("tuning gain, others", "within 0.7\\,pp", ok=max(abs(g(k)) for k in ["QNV-F7", "CNN4", "CNN1", "C1-4q", "C2-4q", "C3-4q", "C4-4q"]) < 0.7)
    q = R3[R3.kernel == "QNV"].full_acc_ep100 * 100
    check("QNV seeds", f"from {q.min():.1f} to {q.max():.1f}\\%")
    for k in ["QNV", "QNV-F7", "CNN4"]:
        check(f"paper's protocol, {k}", f"${S.loc[k, 'test100_acc_ep20_mean']:.1f}\\pm{S.loc[k, 'test100_acc_ep20_sd']:.1f}\\%$")
    check("QNV training accuracy", f"from {100 * s2.loc['QNV', 'train_ep20_mean']:.1f} to {S.loc['QNV', 'train_acc_ep20_mean']:.1f}\\%")
    # Experiment 3: against CNN4 and the base kernels
    r = tr("C0-4q - CNN4")
    check("C0-4q - CNN4", f"was {r.diff_pp:.2f}\\,pp more accurate (90\\% CI ${r.ci90_lo_pp:+.2f}$ to ${r.ci90_hi_pp:+.2f}$\\,pp; Holm $p={r.p_welch_holm:.2f}$)")
    check("C0-4q - CNN4, TOST", f"Holm $p={sci(r.p_tost_holm, 0)}$")
    r = tr("C0-4q-L2RU - CNN4")
    check("C0-4q-L2RU - CNN4", f"{r.diff_pp:.2f}\\,pp more accurate (Holm $p={r.p_welch_holm:.2f}$; 90\\% CI ${r.ci90_lo_pp:.2f}$ to ${r.ci90_hi_pp:+.2f}$")
    r = tr("C1-4q-L2 - CNN4")
    check("C1-4q-L2 - CNN4", f"trailed CNN4 by {-r.diff_pp:.2f}\\,pp ($p={r.p_welch_holm:.2f}$)")
    r = tr("C0-4q-L3RU - CNN4")
    check("C0-4q-L3RU - CNN4", f"C0-4q-L3RU by {-r.diff_pp:.2f}\\,pp ($p={r.p_welch_holm:.2f}$)")
    oth = T[(T.family == "vs CNN4") & ~T.comparison.str.split(" - ").str[0].isin(["C0-4q", "C0-4q-L2RU", "C1-4q-L2", "C0-4q-L3RU", "CNN1"])]
    check("the other kernels - CNN4", f"The other {len(oth)} kernels")
    check("the other kernels - CNN4, range", f"{-oth.diff_pp.max():.1f}--{-oth.diff_pp.min():.1f}\\,pp less accurate than CNN4 (Holm $p\\le{oth.p_welch_holm.max():.2f}$)")
    r = tr("QNV - CNN1")
    check("QNV - CNN1 (post hoc)", f"by {r.diff_pp:.1f}\\,pp (90\\% CI {r.ci90_lo_pp:.1f} to {r.ci90_hi_pp:.1f}\\,pp; post hoc $p={r.p_welch:.2f}$)")
    r = tr("QNV-F7 - QNV")
    check("QNV-F7 - QNV", f"shrank to {r.diff_pp:.1f}\\,pp (Holm $p={r.p_welch_holm:.2f}$)")
    ent = T[T.comparison.isin(["C1-4q - C0-4q", "C2-4q - C0-4q", "C3-4q - C0-4q", "C4-4q - C0-4q"])]
    check("cost of entangling C0-4q", f"cost {-ent.diff_pp.max():.1f}--{-ent.diff_pp.min():.1f}\\,pp (C1-4q to C4-4q; Holm $p\\le{sci(ent.p_welch_holm.max())}$)")
    ch = T[T.comparison.isin(["chain-4q - C1-4q", "all2all-4q - C1-4q"])]
    check("chain and all-to-all - C1-4q", f"within {ch.diff_pp.abs().max():.2f}\\,pp of C1-4q, with 90\\% confidence intervals within "
                                          f"$\\pm{max(ch.ci90_lo_pp.abs().max(), ch.ci90_hi_pp.abs().max()):.2f}$")
    c2 = T[T.comparison.isin(["chain-4q - C2-4q", "all2all-4q - C2-4q"])]
    check("chain and all-to-all - C2-4q", f"{-c2.diff_pp.mean():.1f}\\,pp below C2-4q")
    check("chain and all-to-all - C2-4q, p", f"post hoc $p\\ge{c2.p_welch.min():.2f}$")
    r = tr("C1-4q-Xro - C1-4q")
    check("X readout", f"raised accuracy by {r.diff_pp:.1f}\\,pp (Holm $p={r.p_welch_holm:.2f}$)")
    for c, label in [("C1-4q-L2RU - C1-4q", "two re-uploading layers"), ("C1-4q-L3RU - C1-4q", "three re-uploading layers"), ("C1-4q-L2 - C1-4q", "two layers, one encoding")]:
        check(f"C1-4q with {label}", f"{tr(c).diff_pp:.1f}\\,pp")
    C5 = ["C0-4q", "C1-4q", "C2-4q", "C3-4q", "C4-4q"]
    px = D.pixels_per_output
    rho, pex = spearman_exact(px[C5], S.loc[C5, "full_acc_ep100_mean"])
    ent_runs = R3[R3.kernel.isin(C5[1:])]
    fit = stats.linregress(px[ent_runs.kernel].values, 100 * ent_runs.full_acc_ep100.values)
    check("tuned accuracy against pixels",
          f"from {S.loc['C0-4q', 'full_acc_ep100_mean']:.1f}\\% at one pixel (C0-4q) to {S.loc['C1-4q', 'full_acc_ep100_mean']:.1f}\\% at {fpx(px['C1-4q'])} "
          f"(C1-4q; $\\rho={rho:.0f}$, exact $p={pex:.3f}$), by ${-fit.slope:.1f}\\pm{fit.stderr:.1f}$\\,pp per pixel among the four entangled ones "
          f"(least squares, $p={fit.pvalue:.3f}$)")
    r = tr("C1-4q-Zro - QNV")
    check("C1-4q-Z against QNV", f"(${S.loc['C1-4q-Zro', 'full_acc_ep100_mean']:.1f}\\pm{S.loc['C1-4q-Zro', 'full_acc_ep100_sd']:.1f}\\%$), {-r.diff_pp:.1f}\\,pp "
                                 f"below the tuned QNV (90\\% CI ${r.ci90_lo_pp:.1f}$ to ${r.ci90_hi_pp:.2f}$\\,pp; post hoc $p={r.p_welch:.2f}$)")
    rx, rot = tr("C1-4q-RX - C1-4q"), tr("C1-4q-Rot - C1-4q")
    check("encoding gate and block", f"uncorrected $p={rx.p_welch:.3f}$ and {rot.p_welch:.3f}, Holm $p={rx.p_welch_holm:.2f}$ and {rot.p_welch_holm:.2f}")
    a = lambda k: f"${S.loc[k, 'full_acc_ep100_mean']:.1f}\\pm{S.loc[k, 'full_acc_ep100_sd']:.1f}\\%$"  # noqa: E731
    check("depth against re-uploading", f"({a('C1-4q-L2')}) beat the same two layers with re-uploading ({a('C1-4q-L2RU')}) and three re-uploading layers ({a('C1-4q-L3RU')}")
    ru = T[T.comparison.isin(["C0-4q-L2RU - C0-4q", "C0-4q-L3RU - C0-4q", "QNV-L2RU - QNV", "QNV-L3RU - QNV"])]
    check("re-uploading C0-4q and QNV", f"by ${ru.diff_pp.min():.1f}$ to ${ru.diff_pp.max():+.1f}$\\,pp")
    # Methods: standard errors of an accuracy at the size of each test set, at illustrative accuracies of 99.95% and 81.4%
    se = lambda p, n: 100 * np.sqrt(p * (1 - p) / n)  # noqa: E731
    check("standard error, Medical MNIST", f"{se(0.9995, 11791):.3f}\\,pp at 99.95\\%")
    check("standard error, CIFAR-10", f"{se(0.814, 10000):.2f}\\,pp at 81.4\\%")
    for m in ["rms_real", "shots_10pct_real", "pixels_per_output"]:
        check(f"Spearman, {m}", f"$\\rho={C.loc[m, 'spearman_rho']:.2f}$, $p={p23(C.loc[m, 'p'])}$")
    check("Spearman, Holm", f"all corrected $p\\ge{C.p_holm.dropna().min():.2f}$")


if __name__ == "__main__":
    sections = [("Experiments 1 and 2, noise analysis", experiments_1_2_and_noise), ("Design analysis", design_analysis),
                ("Medical MNIST, CIFAR-10 and Experiment 3", extra_datasets_and_experiment_3)]
    failed = 0
    for title, run in sections:
        start = len(RESULTS)
        run()
        print(f"\n{title}")
        for label, phrase, ok in RESULTS[start:]:
            print(("  ok    " if ok else "  FAIL  ") + label + ("" if ok else f"\n        looked for: {phrase}"))
            failed += not ok
    print(f"\n{len(RESULTS)} checks, {failed} failed")
    sys.exit(1 if failed else 0)
