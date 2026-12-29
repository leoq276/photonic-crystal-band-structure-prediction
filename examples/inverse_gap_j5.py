"""Run the paper's complete random-screen / gradient-refine / FEM gap_j5 case."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from den_inverse import (
    BandSolver,
    iou_single,
    make_refine,
    make_screen_eval,
    make_verify,
    wedge_dim,
)
from hybrid_opt import make_objective, run_hybrid
from plots import plot_band_with_material
from tm_core import read_yaml

SEED = 0
SCREEN_KW = dict(
    pop_size=100,
    max_gen=30,
    early_stop_k=12,
    snapshot_every=5,
    n_elite_snap=5,
    archive_capacity=100,
    dedup_radius=10,
    save_bands=True,
    seed=SEED,
    verbose=False,
)
N_CANDIDATES = 6
MIN_HAMMING = 20
REFINE_ITERS = 600
REFINE_LR = 0.1


def load_solver(device: str) -> BandSolver:
    cfg = read_yaml(ROOT / "config.yaml")
    for key in ("basis_path", "matrices_path", "utilities_path", "weight_path"):
        cfg[key] = str(ROOT / "assets" / Path(cfg[key]).name)
    return BandSolver(cfg, batch_size=1, device=device)


def verify_reference(solver: BandSolver) -> dict:
    data = sio.loadmat(ROOT / "assets/gap_j5_reference.mat", simplify_cells=True)
    index = int(data["best_idx"])
    epsilon = np.asarray(data["C_refine"][index]["best_vec"], dtype=np.float64)
    obj = make_objective("gap", band_idx=5, omega=0.5)
    result = make_verify(solver, obj)(epsilon)
    iou = iou_single(result["E_fem"], result["E_den"], "gap", 5)
    saved = data["D_verify"][index]
    history = {
        "obj_den": float(saved["obj_den"]),
        "obj_fem": float(saved["obj_fem"]),
        "mae": float(np.mean(saved["per_band_mae"])),
        "iou_loss": float(data["iou_loss"][index]),
    }
    return {
        "design": epsilon,
        "verify": result,
        "iou": iou,
        "reference_index": index,
        "historical": history,
    }


def run_search(solver: BandSolver):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if solver.device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    objective = make_objective("gap", band_idx=5, omega=0.5)
    result = run_hybrid(
        make_screen_eval(solver, objective),
        make_refine(solver, objective, n_iters=REFINE_ITERS, lr=REFINE_LR),
        make_verify(solver, objective),
        wedge_dim(solver),
        n_candidates=N_CANDIDATES,
        min_hamming=MIN_HAMMING,
        screen_kwargs=dict(SCREEN_KW),
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--verify-reference",
        action="store_true",
        help="verify the saved design without searching",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/inverse_gap_j5"
    )
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(1)
    solver = load_solver(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.verify_reference:
        checked = verify_reference(solver)
        epsilon, verified, iou = checked["design"], checked["verify"], checked["iou"]
        summary = {
            "mode": "verify_reference",
            "best_idx": checked["reference_index"],
            "historical_saved_metrics": checked["historical"],
        }
    else:
        result = run_search(solver)
        details = [iou_single(v["E_fem"], v["E_den"], "gap", 5) for v in result.verify]
        mat = result.to_matdict()
        for key in ("iou", "iou_loss", "band"):
            mat["iou_band" if key == "band" else key] = np.asarray(
                [d[key] for d in details]
            )
        for key in ("gap_true", "gap_pred"):
            mat[key] = np.asarray([d[key] for d in details])
        mat.update(obj_kind="gap", band_idx=5, omega=0.5)
        sio.savemat(args.output_dir / "result.mat", mat)
        index = result.best_idx
        epsilon = np.asarray(result.refine_logs[index]["best_vec"], dtype=np.float64)
        verified = result.verify[index]
        iou = iou_single(verified["E_fem"], verified["E_den"], "gap", 5)
        summary = {
            "mode": "full_search",
            "best_idx": int(index),
            "generations": len(result.screen_log.best),
            "candidates": len(result.refine_logs),
        }
    den, fem = verified["E_den"], verified["E_fem"]
    material = ((epsilon - 1.0) / 7.9)[solver.uc_idx.long().cpu().numpy()].reshape(
        solver.n_grid, solver.n_grid
    )
    gap = (float(fem[:, 4].max()), float(fem[:, 5].min()))
    fig, _ = plot_band_with_material(fem, den, material, gap=gap)
    fig.savefig(args.output_dir / "best_bands.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    summary.update(
        {
            "obj_den": float(verified["obj_den"]),
            "obj_fem": float(verified["obj_fem"]),
            "mae": float(np.mean(verified["per_band_mae"])),
            "iou_loss": float(iou["iou_loss"]),
            "normalized_design": np.clip((epsilon - 1.0) / 7.9, 0, 1).tolist(),
        }
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "normalized_design"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
