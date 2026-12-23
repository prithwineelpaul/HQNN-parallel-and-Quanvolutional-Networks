# Data

The data behind the tables, figures and numbers of the paper, one CSV file per result. The files for Experiments 1–3 were derived from the run records in `../raw/hqcnn_results/`; the noise files come from the notebook's noise analysis (section 10 of the notebook), which was run twice on the laptop: these files hold the first run, and the second run (in `../raw/hqcnn_results/noise/`) for the circuits as drawn by Senokosov et al.

Conventions: accuracies are fractions between 0 and 1 unless a column says `pct` or the file says otherwise; differences (`diff_pp`, confidence limits, bounds, margins) are in percentage points; `sd` is the standard deviation across seeds. Kernel names are the notebook's: `chain-4q`, `all2all-4q`, `C1-4q-Xro`, `C1-4q-Zro` and `RYonly-ring-Y` appear in the paper as Chain-4q, All-4q, C1-4q-X, C1-4q-Z and C1-4q-RY. Comparisons are written `A - B` (A minus B). Holm's correction is applied within the families of the paper's Section 3.7.

## Experiment 1: HQNN-Parallel and the size-matched CNN on MNIST (Section 4.1, Table 3, Figure 2)

| File | Contents |
|---|---|
| `paper_exp1_runs.csv` | One row per model, seed and epoch (8 models × 3 seeds × 10 epochs), from `raw/hqcnn_results/exp1/mnist_*.json`. `params` trainable parameters; `train_loss`, `train_acc`; `test_loss`, `test_acc` on all 10,000 test images; `sec_epoch` seconds for the epoch, rounded to whole seconds. |
| `paper_exp1_summary.csv` | Per model over the three seeds: `acc_ep10_mean`/`sd` test accuracy after epoch 10; `acc_best_mean`/`sd` the best epoch's test accuracy; `best_epochs` the best epoch of each seed; `loss_ep10_mean`; `train_acc_ep10_mean`; `sec_per_epoch_mean` from the rounded epoch times (Table 3 gives the unrounded times of `raw/hqcnn_results/exp1_summary.csv`). |
| `paper_exp1_tests.csv` | Welch tests of each model against the CNN on test accuracy after epoch 10: `diff_pp`, `welch_t`, `p_raw`, `p_holm` (seven comparisons). |

## Experiment 1 on Medical MNIST and CIFAR-10 (Section 4.2, Tables 4 and 7)

| File | Contents |
|---|---|
| `paper_extra_runs.csv` | One row per `dataset` (`medmnist`, `cifar10`), model and seed, from `raw/hqcnn_results/exp1/{medmnist,cifar10}_*.json`: `test_acc` and `test_loss` after the last epoch (20 for Medical MNIST on 11,791 test images, 50 for CIFAR-10 on 10,000), `best_test_acc` of the best epoch, `train_acc`, `sec_per_epoch`. |
| `paper_extra_summary.csv` | Per dataset and model over three seeds: `mean_test_acc`, `sd`, `ci95_half` (half-width of the 95% t interval), `mean_best_epoch_acc`, `mean_test_loss`, `mean_train_acc`, `sec_per_epoch`, `paper_pct` (the accuracy Senokosov et al. report, in %). |
| `paper_extra_tests.csv` | Welch tests of PAR and C0 against the CNN: `diff_pp`, `p_welch`, `p_welch_holm` (two comparisons per dataset). |
| `paper_extra_equivalence.csv` | TOST at a margin of 0.5 pp for PAR and C0 against the CNN and C0 against PAR: `diff_pp`, `ci90_lo_pp`, `ci90_hi_pp` (90% confidence interval), `equiv_bound_pp` (the smallest margin at which TOST declares equivalence), `p_welch`, `p_tost` and their Holm-corrected values. |

## Experiment 2: the quanvolution kernels against CNN1 and CNN4 (Section 4.3, Tables 5–7, Figure 3)

| File | Contents |
|---|---|
| `paper_exp2_runs.csv` | One row per model, learning rate `lr`, seed and reported epoch (20, 40, 60, 80, 100), from `raw/hqcnn_results/exp2/` and `exp2_lr/`. Seeds 0–9 are the main runs at each model's chosen learning rate; seeds 100–102 the learning-rate check at 0.003, 0.01 and 0.03. `train_loss`, `train_acc` on the 500 training images; `test100_loss`, `test100_acc` on the 100 test images of the original protocol; `val_acc` on 1,000 validation images (learning-rate check, epoch 100); `full_acc` on all 10,000 test images (main runs, epochs 20 and 100); `sec`. |
| `paper_exp2_lrcheck.csv` | Validation accuracy after epoch 100 for each model and learning rate over seeds 100–102: `mean`, `std`, `count`; `chosen` marks the rate used for the main runs. |
| `paper_exp2_summary.csv` | Per model (first column) at its chosen `lr` over seeds 0–9: mean, SD and number of runs of the training, 100-image and full test accuracies after epochs 20 and 100. |
| `paper_exp2_tests.csv` | Welch tests on full-test accuracy after epoch 100: `diff_pp`, `welch_t`, `p_raw`, `p_holm` (eleven comparisons). |

## Equivalence tests (Tables 7 and 12)

| File | Contents |
|---|---|
| `paper_equivalence.csv` | Every TOST equivalence test of the paper. `experiment` (`1` MNIST, `1 (Medical MNIST)`, `1 (CIFAR-10)`, `2`, `3`); `comparison`; `diff_pp`; `ci90_lo`, `ci90_hi`; `bound` (equivalence bound); `margin` (δ, pp); `p_tost`; `p_welch`; `df` (Welch–Satterthwaite); `n_a`, `n_b` (seeds); `p_tost_holm`, `p_welch_holm`; `verdict`: equivalent if `p_tost_holm` < 0.05, different if `p_welch_holm` < 0.05, otherwise inconclusive; `metric` (blank for MNIST Experiments 1 and 2: test accuracy after epoch 10 and full-test accuracy after epoch 100). |

## Experiment 3: the kernels trained at tuned settings (Sections 3.6 and 4.6, Table 12, Figure 6)

| File | Contents |
|---|---|
| `paper_exp3_tuning.csv` | One row per tuning run (seed 100, 100 epochs), from `raw/hqcnn_results/exp3/phase1*`: `kernel`, `lr`, `scale` (encoding scale s, radians), `scale_over_pi`, `val_acc` on 1,000 validation images after epoch 100; `edge_extension` marks the five runs that extended the learning-rate grid where the best rate had been at its edge. |
| `paper_exp3_runs.csv` | One row per kernel and seed (five seeds at the tuned setting), from `raw/hqcnn_results/exp3/phase2*`: `lr`, `scale`, `seconds`, `full_acc_ep100`/`ep20` (10,000 test images), `test100_acc_ep100`/`ep20` (100 test images), `train_acc_ep100`/`ep20`. |
| `paper_exp3_summary.csv` | One row per kernel. `group` (design factor), `base` (the kernel it changes), the tuned `lr` and `scale_over_pi`, `val_acc_tuned`, `settings_tried`, `n_seeds`, `kernel_params`. Accuracies over seeds **in %**: `full_acc_ep100_mean`/`sd`, `full_acc_ep20_mean`/`sd`, `test100_acc_ep20_mean`/`sd`, `train_acc_ep20_mean`, `train_acc_ep100_mean`. Circuit metrics on random inputs and weights: `rms_random`, `NSR_random` (Sherbrooke-like), `shots_10pct_random_noisefree`, `pixels_per_output`, `lightcone_cnots`, `max_freq`, `circuit_params`, `dead_params`; and on 200 real training patches with the trained seed-0 weights: `rms_real`, `NSR_real`, `shots_10pct_real_noisy`, `zero_pixels` (share of zero pixels in those patches). `exp2_full_acc_ep100_mean`/`sd`: the same kernel in Experiment 2 (untuned, ten seeds, %). |
| `paper_exp3_tests.csv` | Welch tests and TOST (2-pp margin): `family` (`vs CNN4` and `vs base` are the pre-specified families; `post hoc`), `comparison`, `diff_pp`, `ci90_lo_pp`, `ci90_hi_pp`, `equiv_bound_pp`, `p_welch`, `p_tost`, `p_welch_holm`, `p_tost_holm` (Holm within each pre-specified family), `pre_specified`. |
| `paper_exp3_correlations.csv` | Spearman correlation across the 20 quantum kernels between full-test accuracy after epoch 100 and a circuit metric: `metric`, `spearman_rho`, `p`, `n_kernels`, `p_holm` (the six pre-specified real-patch metrics, corrected together), `inputs` (which inputs the metric was measured on; the three metrics on random inputs are post hoc). |

## Noise analysis (Section 4.4, Tables 8–10, Figure 4)

| File | Contents |
|---|---|
| `paper_noise_structure.csv` | Per circuit (C0–C4, PAR, QNV): `qubits`, `cnots`, `cnot_depth_drawn`, `cnot_depth_min`, `long_range_cnots_on_line`, `inputs_per_output` and `cnots_in_lightcone` (per output), `mean_cnots_in_lightcone`. |
| `paper_noise_metrics.csv` | Long format, exact expectation values on random inputs and weights: `metric` (`NSR`, `retention`, `uncorrectable_NSR`, `state_fidelity`) for each `circuit` and `noise` model (depolarizing with CNOT error `p2` = 0.001, 0.003, 0.01, 0.03; `Sherbrooke: relaxation only`; `Sherbrooke-like`; `Torino-like`; `Sherbrooke-like, CNOTs as drawn`), and its `value`. |
| `paper_noise_aer.csv` | Circuits transpiled to IBM FakeSherbrooke and FakeTorino and simulated in Qiskit Aer with each backend's noise model: `backend`, `circuit`, `logical_cnots`, `native_2q` (two-qubit gates after transpilation), `depth_2q`, `duration_us`, `ESP` (estimated success probability), `NSR`, `retention`, `uncorrectable_NSR`. |
| `paper_noise_shots.csv` | Shot noise per circuit, `noise` (`ideal`, `Sherbrooke-like`) and `run` (1: first run; 2: second run, for the circuits as drawn): `signal_rms_ideal`, `signal_rms_noisy`, `shots_for_10pct` (shots per output for shot noise to reach 10% of the signal RMS), `NSR_exact`, and the NSR at 256 to 16,384 shots. |
| `paper_noise_trained_acc.csv` | Test accuracy on 2,000 test images of the seed-0 models of Experiments 1 (`HQNN-Parallel`) and 2 (`HQNN-Quanv`) with their quantum layers simulated with noise: `model`, `circuit`, `noise`, `shots` (`exact` or `1024`), `acc`. The PAR-NN and QNV-F7 rows come from the second run. |
| `paper_noise_drawn_circuits.csv` | The circuits as drawn and their counterparts (PAR, PAR-NN, QNV, QNV-F7), from the second run: `cnots`, `cnot_depth_min`, `nsr_sherbrooke_like`, `nsr_torino_like`, two-qubit gates and NSR after transpilation (`sherbrooke_2q`, `sherbrooke_aer_nsr`, `torino_2q`, `torino_aer_nsr`), `shots_10pct_ideal`, `rms_100` (signal RMS on 100 draws). The `*_cloud` columns repeat the Aer simulation on another machine; they differ from the laptop's by at most 0.0032. |

## Design analysis (Section 4.5, Table 11, Figure 5)

| File | Contents |
|---|---|
| `design_kernels.csv` | The 21 four-qubit kernels (the six Experiment 2 kernels, QNV-F7 and 14 variants that change one design choice or add layers), on random inputs and weights: `kernel`, `name_in_paper`, `group`, `change` (the design as typeset in Table 11), `params`, `dead_params` (parameters with no effect on the outputs), `cnots`, `layers`, `reupload`, `pixels_per_output` (mean number of pixels multiplied in an output), `cnots_in_lightcone`, `max_freq` (largest Fourier frequency in an encoding angle), `signal_rms`, `nsr_sherbrooke` (200 draws), `retention`, `shots_for_10pct` (noise-free, 100 draws); `rms_draws` the draws behind `signal_rms`: 5,000, or 100 for QNV-F7, whose row comes from the noise analysis of the circuits as drawn. |
| `design_hqnn_parallel_reupload.csv` | The same metrics for the 16 five-qubit circuits (C0–C4 with one to three re-uploading layers, and PAR): `circuit`, `layers`, `reupload`, `params`, `dead_params`, `cnots`, `max_freq_per_input`, `mean_inputs_per_output`, `mean_cnots_in_lightcone`, `signal_rms_random`, `nsr_sherbrooke`, `retention`, `uncorrectable_nsr`, `shots_for_10pct`. |
| `design_product_forms.csv` | The 18 single-layer circuits, whose outputs are products of single-qubit factors: `readout_strings` (the Pauli string that each output's readout becomes after the CNOTs; a trailing minus marks a sign), `factors_per_output` (= pixels per output), `max_deviation` (largest difference from state-vector simulation on 50 random draws). |
| `design_factor_rule_check.csv` | The output RMS that the product form predicts (`expected_rms`) against the RMS measured on 200 random draws (`measured_200`), their `ratio`, and the 1st and 99th percentiles (`p01`, `p99`) and two-sided p-value (`two_sided_p`) of that ratio over 2,000 simulated sets of 200 draws. |
| `kashif2025_derived.csv` | Values derived from Kashif et al., DAC 2025 ([doi:10.1109/DAC63849.2025.11132906](https://doi.org/10.1109/DAC63849.2025.11132906)), used in Sections 2 and 5: `quantity`, `value`. FLOP and parameter counts of their hybrid models with strongly (`sel`) and basic (`bel`) entangling layers and of the classical model (`cls`) at 10 and 110 features, the classical counts recomputed from their formula as printed in the text and in the abstract, the ratios and growth rates built from them, the quantum-layer FLOPs they report (`sel_ql_flops_reported`) and the real FLOPs of a state-vector forward pass counted directly and with the product form (`sv_forward_direct`, `sv_forward_product`). |
