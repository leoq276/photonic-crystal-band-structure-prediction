# DEN–Rayleigh–Ritz TM examples

Small, runnable examples for TM band prediction, training, FEM checking, and one `gap_j5` inverse-design search. Install Python 3.9+, a CPU or CUDA build of PyTorch, then:

```bash
pip install -r requirements.txt
pip install -r requirements-demo.txt
python band_prediction_cli/run_prediction.py --device cpu
python examples/inverse_gap_j5.py --verify-reference --device cpu
```

Training defaults to `../data/ev10-rand_uniform.mat` (1,000 materials with 10 k-points each). The raw dataset is not included. The training command writes `outputs/training/history.json` during each epoch, `test_metrics.json` and `test_metrics.csv` after FEM evaluation, and a new checkpoint. The console prints the four Table 2 metrics; the CSV preserves all evaluation metrics and timings. Use `--data PATH` for another dataset; the script prints its material count, k-points per material, mesh nodes, and modes.

The band-prediction launcher opens the interactive demo at `http://127.0.0.1:8000`. Paint the editable triangle or adjust a cell with the slider to update the material and its predicted bands. Select a pair in the right panel to highlight its two bands as you edit. Choose **Auto** to follow the largest signed gap along the sampled path. The interface also supports undo and redo, design import and export, and optional FEM verification. Use `--port` to change the port or `--no-browser` to start the local server without opening a browser. Press Ctrl+C to stop it.

For a one-shot prediction, run `python band_prediction_cli/run_prediction.py --batch --device cpu` or `python examples/forward_tm.py --device cpu`. Pass `--vector-file` with 36 normalized values in `[0,1]`, `--fem` for reference bands and accuracy metrics, or `--show` to open the saved plot.

`--verify-reference` checks the saved inverse-design example without launching a search. For the full search, run `python examples/inverse_gap_j5.py --device cuda`. To train a new model with the raw dataset, run `python train_tm.py --device cuda`.

### Inference and inverse-design solvers

The bundled checkpoint and 1,089-node mesh work on CPU and CUDA. The solver shares material features across wave vectors and evaluates the Bloch mixing matrix once per distinct wave vector in a sweep. Inverse design also reuses mixing matrices across optimizer steps for the fixed checkpoint and wave-vector path. It recomputes the material features at each step and differentiates through them.

Both solver entry points use periodic projection followed by Cholesky orthogonalization by default. The original QR path is available with `--basis-method qr --no-cache` for the CLI, or by setting `basis_method: qr` and `cache_sweeps: false` in `config.yaml` for all solvers. The training loss retains its QR decomposition.

Run `python tests/verify_assets.py` to verify the bundled files and `python tests/test_solver_paths.py` to compare forward bands and inverse-design gradients against the QR and uncached paths with the bundled weights.

See [DETAILS.md](DETAILS.md) for data layout, split policy, training settings, outputs, verification notes, and asset provenance. The bundled binary assets are prepared for author review; confirm redistribution rights before publishing this repository.
