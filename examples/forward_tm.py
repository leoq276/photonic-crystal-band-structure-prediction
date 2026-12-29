"""Predict TM bands for one normalized 36-value design; optionally check by FEM."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

import numpy as np
import scipy.io as sio
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from den_inverse import iou_single
from tm_service import fem_bands, load_solver, predict_bands


def reference_vector() -> np.ndarray:
    """Return the paper's gap_j5 best vector, normalized from epsilon to density."""
    data = sio.loadmat(ROOT / "assets/gap_j5_reference.mat", simplify_cells=True)
    eps = np.asarray(
        data["C_refine"][int(data["best_idx"])]["best_vec"], dtype=np.float64
    )
    return np.clip((eps - 1.0) / 7.9, 0.0, 1.0)


def read_vector(path: Path | None) -> np.ndarray:
    if path is None:
        return reference_vector()
    raw = path.read_text(encoding="utf-8")
    values = (
        json.loads(raw)
        if path.suffix.lower() == ".json"
        else np.fromstring(raw.replace(",", " "), sep=" ")
    )
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if (
        vector.size != 36
        or not np.isfinite(vector).all()
        or np.any((vector < 0) | (vector > 1))
    ):
        raise ValueError("Design must be exactly 36 finite values in [0, 1].")
    return vector


def main(*, show_default: bool = False) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vector-file",
        type=Path,
        help="JSON or whitespace/comma-separated 36 values; default is paper gap_j5",
    )
    parser.add_argument(
        "--fem",
        action="store_true",
        help="compute reference bands and accuracy metrics",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--basis-method", choices=("cholesky", "qr"))
    parser.add_argument("--no-cache", action="store_true", help="evaluate DEN without sweep caching")
    parser.add_argument(
        "--show", action=argparse.BooleanOptionalAction, default=show_default,
        help="open the band plot after saving it. Use --no-show for headless runs",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/forward")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import plot_band_with_material

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(1)
    vector = read_vector(args.vector_file)
    eps = 1.0 + 7.9 * vector
    solver = load_solver(args.device)
    if args.basis_method is not None:
        solver.basis_method = args.basis_method
    if args.no_cache:
        solver.cache_sweeps = False
    den, prediction_seconds = predict_bands(vector, solver)
    metrics = {
        "design_dim": 36, "prediction_seconds": prediction_seconds,
        "basis_method": solver.basis_method, "cache_sweeps": solver.cache_sweeps,
    }
    fem = None
    if args.fem:
        started = time.perf_counter()
        fem = fem_bands(eps, solver)
        error = den - fem
        metrics.update(
            {
                "fem_seconds": time.perf_counter() - started,
                "mae": float(np.abs(error).mean()),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "per_band_mae": np.abs(error).mean(axis=0).tolist(),
            }
        )
        metrics.update(
            {"gap_j5_" + k: v for k, v in iou_single(fem, den, "gap", 5).items()}
        )
    material = vector[solver.interp.uc_idx.cpu().numpy()].reshape(
        solver.n_grid, solver.n_grid
    )
    if fem is None:
        gap = (float(den[:, 4].max()), float(den[:, 5].min()))
        fig, _ = plot_band_with_material(den, uc16=material, gap=gap)
    else:
        gap = (float(fem[:, 4].max()), float(fem[:, 5].min()))
        fig, _ = plot_band_with_material(fem, den, material, gap=gap)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "bands.png"
    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    print(f"Band plot saved to {figure_path.resolve()}", file=sys.stderr)
    if args.show:
        if fig.canvas.required_interactive_framework is None:
            print("No interactive Matplotlib backend is available. Open the saved PNG.", file=sys.stderr)
        else:
            plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
