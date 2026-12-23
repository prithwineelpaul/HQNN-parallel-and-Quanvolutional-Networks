# Run records

`hqcnn_results/` is the results folder that the notebook `hqcnn-circuits-local.ipynb` (version 2.1, in [HQNN-parallel](https://github.com/prithwineelpaul/HQNN-parallel)) wrote in the run behind the paper: one pass on a laptop with an NVIDIA GeForce RTX 5060 Laptop GPU, 4.9 hours, finished on 23 December 2026. `run_info.json` gives the platform (Python 3.11, PyTorch 2.12 with CUDA 12.8, PennyLane 0.45, which parts ran on the GPU) and every setting of the run (seeds, epochs, learning-rate grids, datasets, equivalence margins). Two things were left out: the 14 × 14 copy of MNIST that Experiment 3 trains on (`exp3/data_14x14.pt`; MNIST is downloaded by the notebook) and the empty folders its workers use to claim jobs.

| Path | Contents |
|---|---|
| `exp1/` | Experiment 1 on MNIST (`mnist_*`, 8 models × 3 seeds) and on Medical MNIST and CIFAR-10 (`medmnist_*`, `cifar10_*`, 3 models × 3 seeds): for each run a JSON file with the settings (`cfg`, `lr`, `batch`, `epochs`), the number of parameters, the device and the full per-epoch `history`, and the trained weights (`.pt`). |
| `exp2/` | Experiment 2, the main runs (9 models × 10 seeds at each model's chosen learning rate): JSON file and weights per run. |
| `exp2_lr/` | Experiment 2, the learning-rate check (9 models × 3 learning rates × seeds 100–102): JSON files. |
| `exp3/` | Experiment 3. `phase1_*`: the tuning runs (`phase1_edge1_*`: the runs that extended the learning-rate grid), `phase2_*`: the five-seed runs at the tuned settings; each has its job list (`*_jobs.json`) and one JSON line per finished run in the file of the worker that ran it (`*_w<n>.jsonl`). `worker.py` is the worker script the notebook starts, `worker_<n>.log` its logs, `weights/` the weights of the 110 runs of phase 2. |
| `noise/` | The second run of the noise analysis (the circuits as drawn included): circuit errors under each noise model, Qiskit Aer on the fake IBM backends, shot noise, the trained classifiers with noisy quantum layers, a ranking of the circuits, and two figures. |
| `*.csv`, `*.png` | The notebook's own summary tables and quick-look figures for each experiment (`exp1_*`, `exp2_*`, `exp3_*`), the equivalence tests (`equivalence_tests.csv`) and its audit of every circuit configuration (`audit.csv`: parameters, CNOTs, parameters without effect, output spread and Jacobian rank). |

The tables in `../data/` were derived from these records; `../data/README.md` says which records each comes from.

The weights are PyTorch state dicts. Load them with `torch.load(path, map_location="cpu", weights_only=True)`, which reads tensors only and runs no code from the file.
