"""Compare cached Cholesky and uncached QR with the shipped checkpoint."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from inverse_gap_j5 import load_solver as load_inverse
from tm_service import example_vector, load_solver, permittivity


def check_forward(device):
    solver = load_solver(device)
    design = torch.as_tensor(permittivity(example_vector()), dtype=torch.float32, device=device)
    assert solver.p.shape == (1089, 2)
    largest = 0.0
    with torch.inference_mode():
        for indices in (None, [14, 0, 5, 14, 29], [14]):
            solver.basis_method, solver.cache_sweeps = "qr", False
            reference, _ = solver.solve(design, k_indices=indices)
            solver.basis_method, solver.cache_sweeps = "cholesky", True
            with patch("torch.linalg.qr", side_effect=AssertionError("unexpected QR fallback")):
                actual, vectors = solver.solve(design, k_indices=indices, return_vecs=True)
            torch.testing.assert_close(actual, reference, atol=1e-4, rtol=0)
            assert vectors.shape == (len(actual), 1089, solver.Neig)
            torch.testing.assert_close(solver.P @ vectors, vectors, atol=5e-5, rtol=1e-5)
            largest = max(largest, float((actual-reference).abs().max()))
    print(f"{device}: largest forward frequency difference {largest:.3g}")


def check_inverse(device):
    solver = load_inverse(device)
    design = torch.linspace(1.4, 8.2, 36, device=device, requires_grad=True)
    cached = solver.bloch_cache
    assert cached is not None
    optimized, _ = solver.solve(design)
    grad, = torch.autograd.grad(optimized[:, 4:6].mean(), design)
    solver.bloch_cache = None
    solver.basis_method = "qr"
    reference, _ = solver.solve(design)
    grad_reference, = torch.autograd.grad(reference[:, 4:6].mean(), design)
    torch.testing.assert_close(optimized, reference, atol=1e-4, rtol=0)
    torch.testing.assert_close(grad, grad_reference, atol=2e-5, rtol=5e-3)
    print(f"{device}: largest inverse gradient difference {float((grad-grad_reference).abs().max()):.3g}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        check_forward(device)
        check_inverse(device)
