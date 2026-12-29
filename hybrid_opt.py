"""Random screening, diverse seed selection, refinement, and FEM verification.

Binary populations use shape [n_vars, population]. Band index j denotes the
gap between bands j and j+1 when bands are counted from one.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

# ----------------------------------------------------------------------------
# Objectives  (unified across stage A [numpy, maximize] and stage C [torch, loss])
# ----------------------------------------------------------------------------


@dataclass
class Objective:
    """Unified objective. `screen` maximizes; `refine_loss` minimizes (= -score).

    screen(bands_np[bs, Nk, Neig]) -> scores[bs]                 (numpy)
    refine_loss(bands_th[Nk, Neig]) -> scalar torch tensor       (autograd-friendly)
    score_one(bands_np[Nk, Neig]) -> float                       (single design)
    """

    name: str
    band_idx: int = 2
    omega: float = 0.5

    # -- numpy, batched: shape [bs, Nk, Neig] -> [bs] ------------------------
    def screen(self, bands: np.ndarray) -> np.ndarray:
        j = self.band_idx
        if self.name == "gap":
            lo = bands[:, :, j - 1].max(1)
            up = bands[:, :, j].min(1)
            return up - lo
        if self.name == "gmr":  # gap-midgap ratio  (rel-j)
            lo = bands[:, :, j - 1].max(1)
            up = bands[:, :, j].min(1)
            return (up - lo) / (up + lo)
        if self.name == "omega-j":
            lo = bands[:, :, j - 1].max(1)
            up = bands[:, :, j].min(1)
            return np.minimum(up - self.omega, self.omega - lo)
        if self.name == "omega":  # best gap straddling omega over all band pairs
            lo = bands[:, :, :-1].max(1)
            up = bands[:, :, 1:].min(1)
            return np.max(np.minimum(up - self.omega, self.omega - lo), axis=1)
        raise ValueError(f"unknown objective {self.name}")

    def score_one(self, bands: np.ndarray) -> float:
        return float(self.screen(bands[None, ...])[0])

    # -- torch, single design: [Nk, Neig] -> scalar loss --------------------
    def refine_loss(self, bands_th):
        import torch  # local import so the module loads without torch

        j = self.band_idx
        if self.name == "gap":
            lo = bands_th[:, j - 1].max()
            up = bands_th[:, j].min()
            return -(up - lo)
        if self.name == "gmr":
            lo = bands_th[:, j - 1].max()
            up = bands_th[:, j].min()
            return -(up - lo) / (up + lo)
        if self.name == "omega-j":
            lo = bands_th[:, j - 1].max()
            up = bands_th[:, j].min()
            return -torch.minimum(up - self.omega, self.omega - lo)
        if self.name == "omega":
            lo = bands_th[:, :-1].max(0).values
            up = bands_th[:, 1:].min(0).values
            return -torch.minimum(up - self.omega, self.omega - lo).max()
        raise ValueError(f"unknown objective {self.name}")


def make_objective(kind: str, band_idx: int = 2, omega: float = 0.5) -> Objective:
    aliases = {"relj": "gmr", "rel-j": "gmr", "j": "gap", "gap-j": "gap"}
    kind = aliases.get(kind, kind)
    return Objective(name=kind, band_idx=band_idx, omega=omega)


# ----------------------------------------------------------------------------
# Diversity
# ----------------------------------------------------------------------------


def pairwise_hamming_mean(pop: np.ndarray) -> float:
    """Mean pairwise Hamming distance (in bits) over a binary population.

    pop : [n_vars, S]   ->  scalar
    """
    X = pop.T.astype(np.float64)  # [S, D]
    notX = 1.0 - X
    H = X @ notX.T + notX @ X.T  # [S, S], hamming counts
    S = X.shape[0]
    if S < 2:
        return 0.0
    iu = np.triu_indices(S, k=1)
    return float(H[iu].mean())


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(a != b))


# ----------------------------------------------------------------------------
# Elite archive  (cross-generation, Hamming-deduplicated)
# ----------------------------------------------------------------------------


class EliteArchive:
    """Keeps the best, mutually-distinct individuals seen across all generations.

    Two near-identical designs (Hamming <= dedup_radius) are merged, keeping the
    higher score. Over capacity, the lowest-scoring entry is evicted. Optionally
    stores each entry's predicted bands.
    """

    def __init__(
        self, capacity: int = 200, dedup_radius: int = 0, store_bands: bool = True
    ):
        self.capacity = capacity
        self.dedup_radius = dedup_radius
        self.store_bands = store_bands
        self.vecs: list[np.ndarray] = []
        self.scores: list[float] = []
        self.bands: list[Optional[np.ndarray]] = []

    def _find_near(self, vec: np.ndarray) -> int:
        for i, v in enumerate(self.vecs):
            if hamming(v, vec) <= self.dedup_radius:
                return i
        return -1

    def add(self, vec: np.ndarray, score: float, band: Optional[np.ndarray] = None):
        vec = np.asarray(vec).astype(np.int8)
        i = self._find_near(vec)
        if i >= 0:
            if score > self.scores[i]:
                self.vecs[i], self.scores[i] = vec, score
                if self.store_bands:
                    self.bands[i] = band
            return
        self.vecs.append(vec)
        self.scores.append(float(score))
        self.bands.append(band if self.store_bands else None)
        if len(self.vecs) > self.capacity:
            w = int(np.argmin(self.scores))
            del self.vecs[w]
            del self.scores[w]
            del self.bands[w]

    def add_population(
        self, pop: np.ndarray, scores: np.ndarray, bands: Optional[np.ndarray], top: int
    ):
        """Add the `top` best individuals of one generation."""
        order = np.argsort(scores)[::-1][:top]
        for k in order:
            b = bands[k] if (self.store_bands and bands is not None) else None
            self.add(pop[:, k], float(scores[k]), b)

    def as_arrays(self):
        idx = np.argsort(self.scores)[::-1]
        vecs = (
            np.stack([self.vecs[i] for i in idx], 0) if self.vecs else np.zeros((0, 0))
        )
        scores = np.array([self.scores[i] for i in idx])
        bands = None
        if self.store_bands and self.bands and self.bands[idx[0]] is not None:
            bands = np.stack([self.bands[i] for i in idx], 0)
        return vecs, scores, bands


# ----------------------------------------------------------------------------
# Stage-A logging
# ----------------------------------------------------------------------------


@dataclass
class ScreenLog:
    proposer: str = ""
    # per-generation scalar trajectory
    best: list = field(default_factory=list)
    mean: list = field(default_factory=list)
    std: list = field(default_factory=list)
    diversity: list = field(default_factory=list)
    gen_time: list = field(default_factory=list)
    # interval snapshots (every snapshot_every gens)
    interval: list = field(default_factory=list)  # list of snapshot dicts
    # improvement-event snapshots (whenever best improves)
    improve: list = field(default_factory=list)  # list of snapshot dicts
    # candidate pool (archive) filled at the end
    cand_vecs: Optional[np.ndarray] = None
    cand_scores: Optional[np.ndarray] = None
    cand_bands: Optional[np.ndarray] = None

    def to_matdict(self, prefix="A_"):
        d = {
            prefix + "best": np.array(self.best),
            prefix + "mean": np.array(self.mean),
            prefix + "std": np.array(self.std),
            prefix + "diversity": np.array(self.diversity),
            prefix + "gen_time": np.array(self.gen_time),
            prefix + "proposer": self.proposer,
        }
        d[prefix + "interval"] = _snaps_to_obj(self.interval)
        d[prefix + "improve"] = _snaps_to_obj(self.improve)
        if self.cand_vecs is not None:
            d[prefix + "cand_vecs"] = self.cand_vecs
            d[prefix + "cand_scores"] = self.cand_scores
            if self.cand_bands is not None:
                d[prefix + "cand_bands"] = self.cand_bands
        return d


def _make_snapshot(gen, pop, scores, bands, n_elite, save_bands):
    order = np.argsort(scores)[::-1][:n_elite]
    snap = {
        "gen": gen,
        "vecs": pop[:, order].T.astype(np.int8),  # [n_elite, n_vars]
        "scores": scores[order].astype(np.float32),
    }
    if save_bands and bands is not None:
        snap["bands"] = bands[order].astype(np.float32)  # [n_elite, Nk, Neig]
    return snap


def _snaps_to_obj(snaps):
    """Pack ragged snapshot list into a numpy object array (scipy .mat friendly)."""
    arr = np.empty(len(snaps), dtype=object)
    for i, s in enumerate(snaps):
        arr[i] = s
    return arr


# ----------------------------------------------------------------------------
# Stage A driver
# ----------------------------------------------------------------------------


def run_screening(
    screen_eval: Callable[[np.ndarray], tuple],
    n_vars: int,
    pop_size: int = 200,
    max_gen: int = 100,
    early_stop_k: int = 20,
    tol: float = 1e-6,
    snapshot_every: int = 5,
    n_elite_snap: int = 5,
    archive_capacity: int = 200,
    dedup_radius: int = 0,
    save_bands: bool = True,
    seed: int = 0,
    verbose: bool = True,
) -> tuple[EliteArchive, ScreenLog]:
    """Screen independent random binary designs and retain diverse high scorers.

    screen_eval(pop_bin[n_vars, S]) -> (scores[S], bands[S, Nk, Neig] | None)
    """
    rng = np.random.default_rng(seed)
    arch = EliteArchive(
        capacity=archive_capacity, dedup_radius=dedup_radius, store_bands=save_bands
    )
    log = ScreenLog(proposer="random")

    best_score = -np.inf
    no_imp = 0
    for gen in range(max_gen):
        t0 = time.time()
        pop = rng.integers(0, 2, size=(n_vars, pop_size)).astype(np.int8)
        scores, bands = screen_eval(pop)
        scores = np.asarray(scores).reshape(-1)

        # scalar trajectory
        gen_best = float(scores.max())
        log.best.append(gen_best)
        log.mean.append(float(scores.mean()))
        log.std.append(float(scores.std()))
        log.diversity.append(pairwise_hamming_mean(pop))

        # archive
        arch.add_population(pop, scores, bands, top=n_elite_snap)

        # interval snapshot
        if gen % snapshot_every == 0:
            log.interval.append(
                _make_snapshot(gen, pop, scores, bands, n_elite_snap, save_bands)
            )

        # improvement snapshot + early stop
        improved = gen_best - best_score
        if improved > tol:
            best_score = gen_best
            no_imp = 0
            log.improve.append(
                _make_snapshot(gen, pop, scores, bands, n_elite_snap, save_bands)
            )
        else:
            no_imp += 1

        log.gen_time.append(time.time() - t0)
        if verbose and gen % snapshot_every == 0:
            print(
                f"[random] gen {gen:3d}  best={best_score:.6f}  "
                f"mean={log.mean[-1]:.4f}  div={log.diversity[-1]:.2f}  "
                f"imp={improved:.2e}"
            )

        if no_imp >= early_stop_k:
            if verbose:
                print(
                    f"[random] early stop at gen {gen} "
                    f"(no improvement > {tol} for {early_stop_k} gens)"
                )
            break

    cv, cs, cb = arch.as_arrays()
    log.cand_vecs, log.cand_scores, log.cand_bands = cv, cs, cb
    return arch, log


# ----------------------------------------------------------------------------
# Stage B: select diverse, high-scoring seeds from the archive
# ----------------------------------------------------------------------------


def cluster_candidates(
    archive: EliteArchive, n_candidates: int, min_hamming: int = 2
) -> dict:
    """Greedy farthest-point-style selection: repeatedly take the highest-scoring
    archive entry whose Hamming distance to all already-chosen seeds is
    >= min_hamming. Falls back to top-by-score if the diversity constraint
    cannot fill the quota.
    """
    vecs, scores, bands = archive.as_arrays()
    n = len(scores)
    if n == 0:
        return {
            "vecs": np.zeros((0, 0)),
            "scores": np.array([]),
            "bands": None,
            "src_idx": np.array([], dtype=int),
        }

    chosen: list[int] = []
    for i in range(n):  # archive already sorted by score desc
        if all(hamming(vecs[i], vecs[c]) >= min_hamming for c in chosen):
            chosen.append(i)
        if len(chosen) >= n_candidates:
            break
    # backfill by score if diversity constraint left us short
    if len(chosen) < n_candidates:
        for i in range(n):
            if i not in chosen:
                chosen.append(i)
            if len(chosen) >= n_candidates:
                break

    chosen = chosen[:n_candidates]
    out = {
        "vecs": vecs[chosen],
        "scores": scores[chosen],
        "src_idx": np.array(chosen, dtype=int),
        "bands": bands[chosen] if bands is not None else None,
    }
    return out


# ----------------------------------------------------------------------------
# Orchestrator: A -> B -> C -> D
# ----------------------------------------------------------------------------


@dataclass
class HybridResult:
    screen_log: ScreenLog
    seeds: dict
    refine_logs: list  # one per seed (whatever refine() returns)
    verify: list  # one per final design (whatever verify() returns)
    best_idx: int = -1

    def to_matdict(self):
        d = self.screen_log.to_matdict(prefix="A_")
        d["B_seed_vecs"] = self.seeds["vecs"]
        d["B_seed_scores"] = self.seeds["scores"]
        d["B_src_idx"] = self.seeds["src_idx"]
        d["C_refine"] = _snaps_to_obj(self.refine_logs)
        d["D_verify"] = _snaps_to_obj(self.verify)
        d["best_idx"] = self.best_idx
        return d


def run_hybrid(
    screen_eval: Callable,
    refine: Optional[Callable],
    verify: Optional[Callable],
    n_vars: int,
    n_candidates: int = 10,
    min_hamming: int = 2,
    screen_kwargs: Optional[dict] = None,
) -> HybridResult:
    """Full hybrid run.

    screen_eval(pop_bin[n_vars, S]) -> (scores[S], bands[S, Nk, Neig] | None)
    refine(seed_bin[n_vars])        -> dict with at least {'best_vec', 'Jmax'}
    verify(vec[n_vars])             -> dict of metrics
    """
    screen_kwargs = screen_kwargs or {}

    # Stage A
    archive, slog = run_screening(screen_eval, n_vars, **screen_kwargs)

    # Stage B
    seeds = cluster_candidates(archive, n_candidates, min_hamming=min_hamming)

    # Stage C
    refine_logs = []
    if refine is not None:
        for k in range(seeds["vecs"].shape[0]):
            rlog = refine(seeds["vecs"][k])
            rlog["seed_id"] = k
            rlog["src_idx"] = int(seeds["src_idx"][k])
            refine_logs.append(rlog)

    # Stage D
    verify_out = []
    final_vecs = (
        [r["best_vec"] for r in refine_logs] if refine_logs else list(seeds["vecs"])
    )
    if verify is not None:
        for vec in final_vecs:
            verify_out.append(verify(np.asarray(vec)))

    # pick best by refined Jmax if available, else by screen score
    best_idx = -1
    if refine_logs:
        best_idx = int(np.argmax([r.get("Jmax", -np.inf) for r in refine_logs]))
    elif len(seeds["scores"]):
        best_idx = 0

    return HybridResult(slog, seeds, refine_logs, verify_out, best_idx)
