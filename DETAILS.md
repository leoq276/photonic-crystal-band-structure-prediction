# DEN–Rayleigh–Ritz: TM demonstration

This code example accompanies the draft **“Band Structure Prediction of Photonic Crystals via Deep Eigenspace Networks.”** It contains one TM checkpoint, its 200-column POD basis, the required finite-element matrices, a forward prediction example, a training workflow, and one complete `gap_j5` inverse-design workflow. It is **not** a full reproduction package for every table, baseline, TE experiment, or raw dataset in the paper.

The repository is prepared for author review. Do not publish it until the authors confirm that the code, checkpoint, POD basis, and FEM matrices may be redistributed. The MIT license covers the source code only; the binary assets have no separate reuse license yet. Confirm asset rights, licensing, and the final citation before release.

## Quick start

Use Python 3.9+ and install a suitable PyTorch build for your CPU or CUDA system, then `pip install -r requirements.txt`. Run commands from this folder:

```bash
python examples/forward_tm.py --fem --device cpu
python examples/inverse_gap_j5.py --verify-reference --device cpu
python examples/inverse_gap_j5.py --device cuda
```

The first command writes `outputs/forward/bands.png` and `metrics.json`. Without `--fem`, it only runs DEN inference. The second rechecks the saved `gap_j5` design. The third runs the **full** original random screening (population 100, up to 30 generations, early stop 12), selects six Hamming-diverse candidates, performs up to 600 Adam refinement iterations per candidate, and verifies all six by FEM. It writes `result.mat`, `best_bands.png`, and `summary.json`. Full search is computationally expensive; CUDA is recommended. Outputs are ignored by Git.

The forward example defaults to the best saved `gap_j5` design. To provide your own vector, use `--vector-file design.json` containing a JSON list of exactly 36 finite numbers in `[0,1]`, or edit `reference_vector()` in `examples/forward_tm.py`. The model uses `epsilon = 1 + 7.9 * vector`. Continuous values are accepted for prediction. The inverse screening starts with binary designs and gradient refinement produces continuous designs.

## Training protocol

`train_tm.py` defaults to `../data/ev10-rand_uniform.mat`, which contains 1,000 distinct materials and 10 k-points per material. In the filename `ev10-rand10k_uniform.mat`, `10k` means 10,000 materials, each with one k-point; that is the dataset associated with the bundled inverse-design checkpoint, not the default training dataset. Training with this script produces a new checkpoint and does not recreate or overwrite the bundled one.

The training settings remain those in the source workflow: random seed 42 for model initialization, 200 POD columns, output subspace dimension 20, four spectral layers, widths/ranks/bandwidth in `config.yaml`, Adam learning rate 0.01 with weight decay `1e-6`, StepLR every 10 epochs with factor 0.7, batch size 32, and 101 epochs. The checkpoint is saved every 10 epochs and at the final epoch. Training and test subspace losses are written to `history.json` after every epoch, so progress remains available if a job is interrupted. Post-training eigenpair metrics are written to `test_metrics.json`. The console prints the paper-style Table 2 summary only: per-band eigenvalue MAE (`x10^-4`), eigenfunction RelL1 (`x10^-2`), residual norm (`x10^-2`), one test-mean chordal inclusion distance `d_ch` (`x10^-2`), and an Average row. The `d_ch` value is a whole-subspace metric, not a per-band score, so it is shown once. In contrast, `test_metrics.csv` contains all raw evaluation metrics in long form: eigenvalue MAE/R2/MAPE, eigenfunction max absolute error/cosine similarity/relative L1, residual norm and denominator, subspace loss/`d_pr`/`d_ch`, and evaluation timings. CSV values are unscaled; the console table applies the Table 2 display scales. Undefined/non-finite values are blank in CSV and `null` in JSON. Each JSON includes a status and dataset dimensions. As in the notebook, the one-time training-index shuffle occurs before setting seed 42; split membership is fixed, while sample order may vary between fresh runs.

```bash
python train_tm.py --device cuda
```

The raw training file is deliberately not distributed. The loader prints material count, k-points per material, mesh nodes, modes, and total material-k samples; it does not require a fixed number of materials or k-points. The arrays must still be compatible with the configured network and FEM assets (the supplied basis has 1,089 mesh rows and the model is configured for 10 output modes). By default the first 20% of materials (up to 200) form the test set; remaining materials form the training set. Use `--test-designs N` to set the number of initial test materials explicitly. For the default dataset this gives 200 test materials and 800 training materials, each with 10 k-points.

The supplied POD basis was generated from the uniform dataset. Its training-material pool overlaps the current gradient-training pool by design; the first 200 test materials are separate. Test loss is computed each epoch, and manuscript hyperparameter comparisons used test performance, so those reported results are test-informed rather than an untouched holdout estimate.

`assets/smoke_training.mat` contains **four synthetic examples**, not paper training or test records. It checks only data loading and a gradient update:

```bash
python tests/smoke_training.py
```

This smoke test cannot reproduce the published model or its accuracy. The full training command requires the original dataset.

## Interpretation and provenance

- `assets/gap_j5_reference.mat` is the saved June 20 `gap_j5` random-search result. The currently available checkpoint was modified July 9. Re-evaluation with it gives the same FEM objective but slightly different DEN values; `--verify-reference` reports the **current-checkpoint** numbers, while the MAT file preserves the historical result. Do not claim bit-for-bit recovery of the original inverse run from this checkpoint.
- The demonstration provides a representative forward prediction and FEM comparison, **not** an exact reproduction of the draft's Table 2. The draft's Table 2 data protocol differs from this one-model demonstration; the manuscript numbers and descriptions are being aligned separately by the authors. No experiment parameter in this code has been changed to force that alignment.
- The manuscript states that candidate hyperparameters were compared using test performance. Although the available design audit found no test-design overlap with the model-training/POD pools, this selection makes that reported test performance **test-informed**, not an untouched holdout estimate. These are distinct issues.
- TE experiments, baseline networks, the complete raw datasets, and the paper's speed benchmark are outside this repository's scope.

All bundled assets are listed with SHA-256 digests in `ASSET_SHA256.txt`. The source files derive from the author's `PhC/PC` implementation; the portable wrappers replace hard-coded device transfers and cast mesh indices to a PyTorch-supported integer type, without changing the model architecture or experiment settings. Before publication, confirm the copyright holder name in `LICENSE`, add final paper citation details, review third-party dependencies, and obtain coauthor approval for the bundled binary assets.

## Historical verification of the server examples

The asset digests were matched against the server originals. On Windows with PyTorch 2.1.1, a complete CUDA `gap_j5` run finished with 25 screening generations and six FEM-verified refined candidates. Its screened seeds matched the saved June run exactly; refinement changed modestly with the current checkpoint. The best current candidate had `J_DEN = 0.29241`, `J_FEM = 0.29053`, mean band MAE `0.00233`, and gap IoU loss `0.00833`. After the code cleanup, a one-epoch CPU training/FEM check, CPU forward/FEM prediction, saved-design FEM recheck, short inverse refinement, and random-screening pipeline check passed. The forward/FEM and saved-design metrics matched their pre-cleanup values exactly. The full inverse search was not repeated after cleanup. These are **current-checkpoint demonstration outputs**, not replacements for paper table values. A full run on the raw `ev10-rand_uniform.mat` dataset is not included in the verified results for this release; running `train_tm.py` produces its own checkpoint and JSON reports.

## Cached solver verification

This package starts from the server's `PhC/tm_den_showcase_with_inverse_design` source and retains the local demo and shared forward service from the public repository at commit `f0e9706`.

The current release checks the packaged assets and compares the cached Cholesky solver with the uncached QR solver on the shipped checkpoint. The comparison covers a full wave-vector sweep, a reordered subset with repeated indices, a single query, eigenvector periodicity, and gradients with respect to the material design. These checks and the two-iteration inverse smoke test use the bundled 1,089-node mesh. They do not repeat the paper benchmarks, training, or the full inverse-design search.
