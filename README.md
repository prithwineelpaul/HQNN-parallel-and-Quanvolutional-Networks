# HQNN-parallel-paper

Source, data and run records of the paper

> **Do hybrid quantum layers help image classification? A size-matched, multi-seed reproduction of HQNN-Parallel and quanvolutional networks, with circuit-level noise analysis**
> Prithwineel Paul, Department of Computer Science and Engineering, Institute of Engineering and Management (IEM), University of Engineering and Management (UEM), Kolkata, India. *In preparation.*

The paper re-examines the two hybrid image classifiers of Senokosov et al., "Quantum machine learning for image classification", *Machine Learning: Science and Technology* 5, 015040 (2024), [doi:10.1088/2632-2153/ad2aef](https://doi.org/10.1088/2632-2153/ad2aef): HQNN-Parallel against a classical network of the same size on MNIST, Medical MNIST and CIFAR-10, and the quanvolutional HQNN-Quanv against the linear kernels CNN1 and CNN4, over several seeds and with tuned learning rates, together with a circuit-level noise analysis and a tuned ablation of 20 kernel designs.

The notebook that ran every experiment is in the code repository [prithwineelpaul/HQNN-parallel](https://github.com/prithwineelpaul/HQNN-parallel). This repository holds the rest: the paper itself, the data behind each table, figure and number in it, the records of every training run, and scripts that rebuild the tables and figures from the data and check the numbers quoted in the text.

## Contents

```
paper/     the LaTeX source (hqnn_reproduction_paper.tex, hqnn_reproduction_refs.bib), the built PDF,
           the figures (PNG) and the tables (tab_*.tex) that the source includes
data/      the data behind the tables, figures and numbers of the paper, as CSV files (see data/README.md)
scripts/   make_figures.py, make_tables.py and check_numbers.py, which rebuild and check the paper from data/
raw/       the records of the laptop run that produced the results: one JSON file per training run with its
           settings and full history, the trained weights, and the notebook's own summary tables (see raw/README.md)
```

## Build the paper

```bash
cd paper
latexmk -pdf hqnn_reproduction_paper.tex
```

or, without latexmk, `pdflatex`, `bibtex`, `pdflatex`, `pdflatex` on `hqnn_reproduction_paper`. Only standard TeX Live packages are needed (natbib with `unsrtnat`, booktabs, makecell, tabularx, hyperref, microtype, lmodern).

## Rebuild the figures and tables, and check the numbers

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/make_figures.py          # Figures 2-6, written to paper/
python scripts/make_tables.py           # Tables 3-12 except Table 2, written to paper/
python scripts/make_tables.py --check   # compare the tables in paper/ with the data, write nothing
python scripts/check_numbers.py         # 153 numbers quoted in the text, checked against data/
```

With the versions in `requirements.txt` (Python 3.13), `make_figures.py` redraws the five figures byte for byte and `make_tables.py` rewrites the ten tables byte for byte. Other versions give the same tables and checks but may draw figures that differ slightly in their pixels. `check_numbers.py` looks for each number, typeset as in the paper and with the words around it, in the LaTeX source; a failure after the wording has been edited does not mean that a number is wrong, so read the phrase it prints.

Figure 1 (`paper/fig_circuits.png`, the circuit diagrams) and Table 2 (`paper/tab_circuits.tex`, the circuit definitions) describe the circuits rather than results: the figure was drawn from the circuit definitions in the notebook and the table was written by hand. Tables 1 and 13, which compare the study with the literature and with the original report, are part of the LaTeX source.

| In the paper | File in `paper/` | Data in `data/` | Rebuilt by |
|---|---|---|---|
| Figure 2 | `fig1_exp1_parallel.png` | `paper_exp1_runs.csv` | `make_figures.py exp1` |
| Figure 3 | `fig2_exp2_quanv.png` | `paper_exp2_runs.csv` | `make_figures.py exp2` |
| Figure 4 | `fig3_noise.png` | `paper_noise_metrics.csv`, `paper_noise_aer.csv` | `make_figures.py noise` |
| Figure 5 | `fig4_design_choices.png` | `paper_exp2_runs.csv`, `paper_exp2_summary.csv`, `design_kernels.csv`, `design_hqnn_parallel_reupload.csv` | `make_figures.py design` |
| Figure 6 | `fig5_exp3_tuned.png` | `paper_exp3_runs.csv`, `paper_exp3_summary.csv`, `paper_exp3_correlations.csv` | `make_figures.py exp3` |
| Table 3 | `tab_exp1.tex` | `paper_exp1_summary.csv`, `paper_exp1_tests.csv`; seconds per epoch from `raw/hqcnn_results/exp1_summary.csv` | `make_tables.py` |
| Table 4 | `tab_exp1_extra.tex` | `paper_extra_summary.csv`, `paper_extra_tests.csv` | `make_tables.py` |
| Table 5 | `tab_exp2.tex` | `paper_exp2_summary.csv`, `paper_exp2_lrcheck.csv` | `make_tables.py` |
| Table 6 | `tab_exp2_tests.tex` | `paper_exp2_tests.csv` | `make_tables.py` |
| Table 7 | `tab_equiv.tex` | `paper_equivalence.csv` | `make_tables.py` |
| Table 8 | `tab_noise.tex` | `paper_noise_metrics.csv`, `paper_noise_structure.csv`, `paper_noise_aer.csv`, `paper_noise_drawn_circuits.csv` | `make_tables.py` |
| Table 9 | `tab_shots.tex` | `paper_noise_shots.csv` | `make_tables.py` |
| Table 10 | `tab_noise_acc.tex` | `paper_noise_trained_acc.csv` | `make_tables.py` |
| Table 11 | `tab_design.tex` | `design_kernels.csv` | `make_tables.py` |
| Table 12 | `tab_exp3.tex` | `paper_exp3_summary.csv`, `paper_exp3_tests.csv` | `make_tables.py` |

## How the results were produced

Every experiment ran in one pass of the notebook (version 2.1) of [HQNN-parallel](https://github.com/prithwineelpaul/HQNN-parallel) on a laptop with an NVIDIA GeForce RTX 5060 Laptop GPU: Python 3.11, PyTorch 2.12 (CUDA 12.8), PennyLane 0.45, 4.9 hours, finished on 23 December 2026 (`raw/hqcnn_results/run_info.json`). The files in `data/` were derived from those run records; `data/README.md` says which records each file comes from. The noise analysis was run twice on the laptop, the second time with the circuits as drawn by Senokosov et al. and their trained models included; `data/` holds the first run's values and the second run's values for the circuits as drawn, and `raw/hqcnn_results/noise/` the second run (the paper's Section 3.4 compares the two).

## Licences

The text of the paper, its figures and tables, the data in `data/` and the run records in `raw/` are licensed under the Creative Commons Attribution 4.0 International licence ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), see `LICENSE`). The scripts in `scripts/` and the code file `raw/hqcnn_results/exp3/worker.py` are licensed under the MIT licence (see `LICENSE-MIT`).

## Citing

Please cite the paper; `CITATION.cff` has the details (GitHub shows them as "Cite this repository"). The code is cited separately through the [HQNN-parallel](https://github.com/prithwineelpaul/HQNN-parallel) repository.
