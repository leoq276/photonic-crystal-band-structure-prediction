# DEN–Rayleigh–Ritz TM examples

Small, runnable examples for TM band prediction, training, FEM checking, and one `gap_j5` inverse-design search. Install Python 3.9+, a CPU or CUDA build of PyTorch, then:

```bash
pip install -r requirements.txt
python band_prediction_cli/run_prediction.py --device cpu
python examples/inverse_gap_j5.py --verify-reference --device cpu
```

Training defaults to `../data/ev10-rand_uniform.mat` (1,000 materials with 10 k-points each). The raw dataset is not included. The training command writes `outputs/training/history.json` during each epoch, `test_metrics.json` and `test_metrics.csv` after FEM evaluation, and a new checkpoint. The console prints the four Table 2 metrics; the CSV preserves all evaluation metrics and timings. Use `--data PATH` for another dataset; the script prints its material count, k-points per material, mesh nodes, and modes.

Forward prediction accepts a 36-value design vector in `[0,1]` via `--vector-file`. Use `--fem` for reference bands and accuracy metrics. The band-prediction CLI saves the plot and opens a window when an interactive Matplotlib backend is available. Use `--no-show` on a server. `examples/forward_tm.py` saves the plot by default and accepts `--show` to open it. Install `requirements-demo.txt` and run `python -m demo` for the local browser demo.

`--verify-reference` checks the saved inverse-design example without launching a search. For the full search, run `python examples/inverse_gap_j5.py --device cuda`. To train a new model with the raw dataset, run `python train_tm.py --device cuda`.

### Inference and inverse-design solvers

The bundled checkpoint and 1,089-node mesh work on CPU and CUDA. The solver shares material features across wave vectors and evaluates the Bloch mixing matrix once per distinct wave vector in a sweep. Inverse design also reuses mixing matrices across optimizer steps for the fixed checkpoint and wave-vector path. It recomputes the material features at each step and differentiates through them.

Both solver entry points use periodic projection followed by Cholesky orthogonalization by default. The original QR path is available with `--basis-method qr --no-cache` for the CLI, or by setting `basis_method: qr` and `cache_sweeps: false` in `config.yaml` for all solvers. The training loss retains its QR decomposition.

Run `python tests/verify_assets.py` to verify the bundled files and `python tests/test_solver_paths.py` to compare forward bands and inverse-design gradients against the QR and uncached paths with the bundled weights.

See [DETAILS.md](DETAILS.md) for data layout, split policy, training settings, outputs, verification notes, and asset provenance. The bundled binary assets are prepared for author review; confirm redistribution rights before publishing this repository.
