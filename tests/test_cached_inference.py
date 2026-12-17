"""Check the published checkpoint's cached sweep against ordinary inference."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tm_service import example_vector, load_solver, permittivity


@torch.inference_mode()
def check_device(device: str) -> None:
    solver = load_solver(device)
    model = solver.model
    assert model.supports_material_cache
    design = torch.tensor(permittivity(example_vector()), dtype=torch.float32, device=device)
    cell = solver.material_from_wedge(design)
    mass = solver.mass_from_unit_cell(cell)
    largest_network_difference = 0.0
    largest_frequency_difference = 0.0
    # Exercise the full path, a reordered subset with a repeated index, and a single query.
    for indices in (None, [14, 0, 5, 14, 29], [14]):
        selected = None if indices is None else torch.tensor(indices, device=device)
        wave_vectors = solver.K_batch[:solver.Nk] if selected is None else solver.K_batch[selected]
        ordinary_input = solver.model_input_from_unit_cell(cell, selected)
        ordinary_subspace = model(ordinary_input, wave_vectors)
        ordinary_bands, _ = solver.solve_from_subspace(
            ordinary_subspace, mass, k_indices=selected
        )

        if len(wave_vectors) > 1:
            cached_subspace = model.forward_material_sweep(ordinary_input[:1], wave_vectors)
            relative = (
                torch.linalg.vector_norm(cached_subspace - ordinary_subspace)
                / torch.linalg.vector_norm(ordinary_subspace)
            ).item()
            # Changing batch shape can change CPU/CUDA floating-point kernel selection.
            assert relative < 5e-4, (device, indices, relative)
            largest_network_difference = max(largest_network_difference, relative)

        lift_batch_sizes = []

        def record_lift_batch(_layer, inputs):
            lift_batch_sizes.append(inputs[0].shape[0])

        hook = model.p.register_forward_pre_hook(record_lift_batch)
        try:
            bands, _ = solver.solve(design, k_indices=indices)
        finally:
            hook.remove()
        assert lift_batch_sizes == [1]
        ordinary_bands = ordinary_bands.reshape_as(bands)
        torch.testing.assert_close(bands, ordinary_bands, atol=1e-4, rtol=0)
        largest_frequency_difference = max(
            largest_frequency_difference, (bands - ordinary_bands).abs().max().item()
        )

    print(
        f"{device}: max relative DEN difference {largest_network_difference:.3g}; "
        f"max absolute frequency difference {largest_frequency_difference:.3g}"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_device("cpu")
    if torch.cuda.is_available():
        check_device("cuda")
