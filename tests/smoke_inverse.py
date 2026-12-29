"""Two-iteration gradient-refinement check; not a paper result."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from inverse_gap_j5 import load_solver
from den_inverse import make_refine
from hybrid_opt import make_objective


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    solver = load_solver(device)
    objective = make_objective("gap", band_idx=5, omega=0.5)
    refined = make_refine(solver, objective, n_iters=2, lr=0.1)(np.zeros(36, dtype=np.int8))
    assert np.isfinite(refined["Jmax"])
    assert len(refined["J_traj"]) == 2
    print(f"Inverse gradient smoke passed on {device}: Jmax={refined['Jmax']:.6f}")


if __name__ == "__main__":
    main()
