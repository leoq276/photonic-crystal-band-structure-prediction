"""Differentiable TM band solver and the gap-j5 inverse-design workflow."""

import time
import numpy as np
import torch
import torch.nn as nn
import scipy.io as scio
import scipy.linalg as sla
from scipy.interpolate import NearestNDInterpolator

from model import DEN
from tm_core import (
    get_S1,
    get_T1,
    get_Mn,
    res_projection,
    K4_transform,
    find_mid_on_edge,
    band_gap_iou_loss,
    read_yaml,
    get_eigenpairs_torch,
)

EPS_AIR, EPS_MAT = 1.0, 8.9


class PreAssembleObj:
    def __init__(self, pre, use_torch=False, device="cuda"):
        self.weight = pre[0][0][0]
        self.yyT = pre[0][0][1]
        self.detB = pre[0][0][2]
        self.gphi = pre[0][0][3]
        self.yloc = pre[0][0][4]
        self.ii = pre[0][0][5].squeeze()
        self.jj = pre[0][0][6].squeeze()
        self.nt = pre[0][0][7].item()
        self.np = pre[0][0][8].item()
        self.dtype = torch.float32
        if use_torch:
            self.weight_th = torch.from_numpy(self.weight).to(device).to(self.dtype)
            self.yyT_th = torch.from_numpy(self.yyT).to(device).to(self.dtype)
            self.detB_th = torch.from_numpy(self.detB).to(device).to(self.dtype)
            indices = np.stack([self.ii - 1, self.jj - 1], axis=1).astype(
                np.int64, copy=False
            )
            self.iijj = torch.from_numpy(indices).to(device).T


def get_epsilon_int(points, pixels, xyq):
    F = NearestNDInterpolator(xyq, pixels)
    return F(points), F


def Mn_pt_int(pre: PreAssembleObj, pmid, pixels, xyq):
    eps_x_edge, F = get_epsilon_int(pmid, pixels, xyq)
    return get_Mn(pre, eps_x_edge.reshape(3, -1, order="F")), F


def Mn_pt_th(pre: PreAssembleObj, pixels, idx, grads=False):
    eps_x_edge = pixels[idx]
    return get_Mn_th(pre, eps_x_edge.reshape(-1, 3).T, grads)


def get_Mn_th(pre: PreAssembleObj, eps_x_edge: torch.Tensor, grads=False):
    vMn = ((pre.yyT_th * pre.weight_th) @ eps_x_edge) * pre.detB_th.T
    Mn = torch.sparse_coo_tensor(
        pre.iijj,
        vMn.T.reshape(-1),
        [pre.np, pre.np],
        device=eps_x_edge.device,
        requires_grad=grads,
    )
    return Mn


class BandSolver:
    def __init__(self, config_path, batch_size=15, device="cuda"):
        self.config_path = config_path
        self.config = (
            config_path if isinstance(config_path, dict) else read_yaml(config_path)
        )
        self.Neig = self.config["Neig"]
        self.basis_method = self.config.get("basis_method", "cholesky")
        self.cache_sweeps = self.config.get("cache_sweeps", True)
        self.m = int(self.config["d_out"] // 2)
        self.device = torch.device(device)
        self.dtype = torch.complex64
        self.bs = batch_size
        self.load_utilities()
        self.get_interp_idx()
        self.load_basis()
        self.load_matrices()
        self.assemble_S1()
        self.load_model()

    def load_utilities(self):
        print(f"Loading utilities from {self.config['utilities_path']}")
        data = scio.loadmat(self.config["utilities_path"])
        self.K = torch.tensor(data["K"].T, dtype=torch.float32)  # [Nk, 2]
        self.Nk = self.K.shape[0]
        self.N = int(self.Nk * self.bs)
        self.K_ = self.K.clone()
        self.K = K4_transform(self.K_, None)
        self.K_batch = (
            self.K.unsqueeze(0)
            .expand(self.bs, -1, -1)
            .reshape(self.N, self.config["k_feats"])
            .to(self.device)
        )

        self.xq = data["xq"].reshape(256, 1)  # [N, 1]
        self.yq = data["yq"].reshape(256, 1)  # [N, 1]
        self.xyq = np.concatenate([self.xq, self.yq], axis=1)

        self.p = torch.tensor(data["p"].T, dtype=torch.float32)
        self.p_batch = self.p.unsqueeze(0).expand(self.N, -1, -1).to(self.device)
        self.p_np = self.p.numpy()

        self.Nm = self.p.shape[0]
        self.t = data["t"].T - 1
        self.pmid = find_mid_on_edge(self.p_np, self.t)

        self.idx_A = (
            torch.arange(self.Nk).unsqueeze(0).expand(self.bs, -1).reshape(-1).tolist()
        )

        self.n_grid = self.config["n_grid"]
        del data

    def get_interp_idx(self):
        self.wedge2uc_idx()
        self.uc2mesh_idx()

    def wedge2uc_idx(self):
        g = self.n_grid
        h = g // 2
        uc_idx = torch.arange(h * (h + 1) / 2)
        full_grids = torch.zeros((g, g))

        tri_x, tri_y = torch.triu_indices(h, h)
        quadrant = torch.zeros((h, h))
        quadrant[tri_x, tri_y] = uc_idx
        quadrant = quadrant + quadrant.T - torch.diag(torch.diag(quadrant))
        full_grids[:h, :h] = quadrant
        full_grids[:h, h:] = torch.fliplr(quadrant)
        full_grids[h:, :] = torch.flipud(full_grids[:h, :])
        self.uc_idx = full_grids.flatten().to(torch.int)

    def uc2mesh_idx(self):
        g = self.n_grid
        uc_xy = np.arange(g**2).astype(int)
        F = NearestNDInterpolator(self.xyq, uc_xy)
        self.eps_p_idx = torch.from_numpy(F(self.p)).to(torch.int)
        self.eps_mid_idx = torch.from_numpy(F(self.pmid)).to(torch.int)

    def load_basis(self):
        print(f"Loading basis from {self.config['basis_path']}")
        self.basis_dim = self.config["modes"]
        data = scio.loadmat(self.config["basis_path"])
        self.basis = torch.tensor(
            data[self.config["basis_key"]][:, : self.basis_dim],
            dtype=torch.complex64,
            device=self.device,
        )
        del data

    def load_matrices(self):
        print(f"Loading matrices from {self.config['matrices_path']}")
        data = scio.loadmat(self.config["matrices_path"])
        self.M = data["M"].tocoo()
        self.S = data["S"].tocoo()
        self.S21 = data["S21"]
        pre_arr = data["pre"]
        self.pre = PreAssembleObj(pre_arr, use_torch=True, device=self.device)
        self.P_S21_np = res_projection(self.S21)
        self.Z = sla.orth(self.P_S21_np)
        self.P_S21 = torch.from_numpy(self.P_S21_np).to(
            dtype=torch.complex64, device=self.device
        )
        del data

    def load_model(self):
        self.model = DEN(
            modes=self.config["modes"],
            width=self.config["width"],
            basis=self.basis,
            d_in=self.config["d_in"],
            d_out=self.config["d_out"],
            n_layers=self.config["n_layers"],
            k_net_ls=self.config["k_net_ls"],
            k_feats=self.config["k_feats"],
            J=self.config["J"],
            k_hidden=self.config["k_hidden"],
            cplx=self.config["cplx"],
            rank=self.config["rank_ls"],
            bw=self.config["bw"],
        ).to(self.device)
        print(f"Loading model weights from {self.config['weight_path']}")
        self.model.load_state_dict(
            torch.load(
                self.config["weight_path"], map_location=self.device, weights_only=True
            )
        )
        # Inverse design changes the material, while weights and k-path stay fixed.
        self.model.eval().requires_grad_(False)
        self.bloch_cache = None
        if self.cache_sweeps and self.model.supports_material_cache:
            with torch.no_grad():
                self.bloch_cache = self.model.bloch_mixing(self.K_batch[:self.Nk])

    def assemble_S1(self):
        print("Assembling S1")
        self.S1 = []
        for K_i in self.K_.numpy():
            T1 = get_T1(self.pre, K_i)
            S1 = get_S1(self.S, self.M, T1, K_i).tocoo()
            indices = torch.as_tensor(np.stack([S1.row, S1.col]), dtype=torch.long)
            values = torch.tensor(S1.data, dtype=torch.complex64)
            S1_th = torch.sparse_coo_tensor(
                indices, values, torch.Size(S1.shape), device=self.device
            )
            self.S1.append(S1_th)

    def matrices_Mn(self, uc16: torch.Tensor):
        # uc16: [256]
        Mn = Mn_pt_th(self.pre, uc16, self.eps_mid_idx, grads=True)
        return Mn.to_dense()

    def solve(self, design_vec: torch.Tensor):
        """Predict bands from wedge permittivities of shape [36]."""
        uc16 = design_vec[self.uc_idx]
        t1 = time.time()
        Mn = self.matrices_Mn(uc16).to(self.dtype)
        k = self.K_batch[:self.Nk]
        eps = uc16[self.eps_p_idx].reshape(1, -1, 1)
        if self.bloch_cache is not None:
            material = torch.cat([eps, self.p_batch[:1]], dim=2)
            f_ls = self.model.forward_material_sweep(material, k, mixing=self.bloch_cache)
        else:
            inputs = torch.cat([eps.expand(self.Nk, -1, -1), self.p_batch[:self.Nk]], dim=2)
            f_ls = self.model(inputs, k)

        E_ls = self.get_eigenpairs(f_ls, Mn, self.idx_A[:self.Nk])
        t2 = time.time()
        return E_ls.reshape(self.Nk, self.Neig), t2 - t1

    def get_eigenpairs(self, f_ls: torch.Tensor, B: torch.Tensor, idx_A):
        bands, _ = get_eigenpairs_torch(
            self.S1, f_ls, B, self.P_S21, Neig=self.Neig, idx_A=idx_A,
            basis_method=self.basis_method,
        )
        return bands


class PhotonicCrystalOptimizer(nn.Module):
    """Differentiable density projection for one wedge design."""

    def __init__(self, grid_size, solver):
        super().__init__()
        self.eta = torch.tensor(0.5, dtype=torch.float)
        density = torch.randint(0, 2, grid_size, dtype=torch.float)
        self.density = nn.Parameter(density)
        self.solver = solver

    def get_epsilon(self, beta):
        """Map density in [0, 1] to permittivity using the original projection."""
        projected_density = torch.tanh(beta * self.eta) + torch.tanh(
            beta * (self.density - self.eta)
        )
        projected_density = projected_density / (2 * torch.tanh(beta * self.eta))
        return EPS_AIR + (EPS_MAT - EPS_AIR) * projected_density

    def forward(self, beta):
        epsilon = self.get_epsilon(beta)
        eigenvalues, _ = self.solver.solve(epsilon)
        return eigenvalues, epsilon


def train_designer(
    model,
    loss_fn,
    optimizer,
    epochs,
    schedule,
    es_k=100,
    verbose=True,
):
    """Refine one design and retain the best objective and periodic snapshots."""
    log = {
        "J value": [],
        "design": [],
        "band": [],
        "best": None,
        "band_best": None,
        "Jmax": [],
    }
    loss_min = torch.inf
    no_imp = 0
    tol = 1e-5
    beta = torch.tensor(1.0, dtype=torch.float)
    for iteration in range(epochs):
        optimizer.zero_grad()
        eigenvalues, design = model(beta)

        loss = loss_fn(eigenvalues)
        loss_val = loss.item()
        if loss_min - loss_val < tol:
            no_imp += 1
        else:
            no_imp = 0
            loss_min = loss_val
            log["best"] = design.detach().cpu()
            log["band_best"] = eigenvalues.detach().cpu()
            log["Jmax"] = -loss_val

        if no_imp >= es_k:
            print(
                f"Last improvement was less than 1e-05 for {es_k} epochs. Break at iter {iteration}. Jmax={-loss_val:.4f}."
            )
            break

        loss.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            model.density.clamp_(0.0, 1.0)

        log["J value"].append(-loss_val)
        if iteration % 20 == 0:
            if verbose:
                print(f"Iter {iteration}: objective = {-loss_val:.4f}")
            log["design"].append(design.detach().cpu())
            log["band"].append(eigenvalues.detach().cpu())

    return log


def wedge_dim(solver):
    g = solver.n_grid
    h = g // 2
    return h * (h + 1) // 2


def make_screen_eval(solver, objective):
    Nk, Neig, dev = solver.Nk, solver.Neig, solver.K_batch.device

    @torch.no_grad()
    def screen_eval(pop_bin):  # [n_vars, S] in {0,1}
        S = pop_bin.shape[1]
        eps_wedge = EPS_AIR + (EPS_MAT - EPS_AIR) * pop_bin.astype(np.float32)
        scores = np.zeros(S, dtype=np.float64)
        bands = np.zeros((S, Nk, Neig), dtype=np.float32)
        for s in range(S):
            dv = torch.tensor(eps_wedge[:, s], dtype=torch.float32, device=dev)
            E, _ = solver.solve(dv)
            E = E.detach().cpu().numpy()
            bands[s] = E
            scores[s] = objective.score_one(E)
        return scores, bands

    return screen_eval


def make_refine(solver, objective, n_iters=600, lr=0.1):
    n_vars = wedge_dim(solver)

    def refine(seed_bin):  # [n_vars] in {0,1}
        model = PhotonicCrystalOptimizer(grid_size=(n_vars,), solver=solver).to(
            solver.device
        )
        with torch.no_grad():
            model.density.copy_(
                torch.tensor(seed_bin, dtype=torch.float, device=model.density.device)
            )
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=200, gamma=0.7)
        log = train_designer(
            model,
            objective.refine_loss,
            opt,
            n_iters,
            sch,
            verbose=False,
        )
        best_eps = log["best"].numpy().reshape(-1)  # continuous epsilon wedge
        out = {
            "best_vec": best_eps,
            "Jmax": float(log["Jmax"]),
            "J_traj": np.asarray(log["J value"], dtype=np.float32),
        }
        if log["design"]:  # gradient-iter snapshots (every 20)
            out["design_snaps"] = np.stack(
                [d.numpy().reshape(-1) for d in log["design"]], 0
            )
            out["band_snaps"] = np.stack([b.numpy() for b in log["band"]], 0).astype(
                np.float32
            )
            out["snap_iters"] = (np.arange(len(log["design"])) * 20).astype(int)
        if log["band_best"] is not None:
            out["band_best"] = log["band_best"].numpy().astype(np.float32)
        return out

    return refine


def fem_bands(eps_wedge, solver):  # [n_vars] epsilon (1..8.9) -> [Nk, Neig]
    Nk, Neig = solver.Nk, solver.Neig
    uc_idx = solver.uc_idx.long().cpu().numpy()
    K_np = solver.K_.numpy()
    pre = solver.pre
    S_base, M_base = solver.S, solver.M
    pmid, xyq = solver.pmid, solver.xyq
    Z = solver.Z
    uc256 = eps_wedge[uc_idx]
    Mn = Mn_pt_int(pre, pmid, uc256, xyq)
    if isinstance(Mn, tuple):
        Mn = Mn[0]
    Bz = Z.conj().T @ (Mn @ Z)
    Bz = (Bz + Bz.conj().T) / 2
    E_fem = np.zeros((Nk, Neig))
    for ik in range(Nk):
        k = K_np[ik]
        S1 = get_S1(S_base, M_base, get_T1(pre, k), k)
        Az = Z.conj().T @ (S1 @ Z)
        Az = (Az + Az.conj().T) / 2
        w = sla.eigh(Az, Bz, eigvals_only=True, subset_by_index=[0, Neig - 1])
        E_fem[ik] = np.sqrt(np.clip(np.sort(w)[:Neig], 0.0, None)) / (2 * np.pi)
    return E_fem


def make_verify(solver, objective):
    dev = solver.K_batch.device

    @torch.no_grad()
    def verify(eps_wedge):
        eps_wedge = np.asarray(eps_wedge, dtype=np.float64)
        dv = torch.tensor(eps_wedge, dtype=torch.float32, device=dev)
        E_den = solver.solve(dv)[0].detach().cpu().numpy()
        E_fem = fem_bands(eps_wedge, solver)
        mae = np.abs(E_den - E_fem).mean(axis=0)
        return {
            "per_band_mae": mae.astype(np.float32),
            "obj_den": objective.score_one(E_den),
            "obj_fem": objective.score_one(E_fem),
            "E_den": E_den.astype(np.float32),
            "E_fem": E_fem.astype(np.float32),
        }

    return verify


# ============================================================================
# Gap / IoU helpers
# ============================================================================
def largest_gap(bands):
    """bands [Nk, Neig] -> (band_idx, (lo, hi)) of the widest band gap."""
    lo = bands[:, :-1].max(0)  # lo[b] = max_k band b
    up = bands[:, 1:].min(0)  # up[b] = min_k band b+1
    b = int(np.argmax(up - lo))
    return b + 1, (float(lo[b]), float(up[b]))


def target_gap_idx(bands, kind, band_idx):
    """Return (j, (lo, hi)) for the gap the objective targets.
    omega -> widest gap; everything else -> band pair `band_idx`."""
    if kind == "omega":
        return largest_gap(bands)
    j = band_idx
    return j, (float(bands[:, j - 1].max()), float(bands[:, j].min()))


def iou_single(E_fem, E_den, kind, band_idx, omega=None):
    """Single-target-gap IoU between true (FEM) and predicted (DEN) gaps,
    reusing utils.band_gap_iou_loss. omega objectives use the widest FEM gap."""
    j, gap_true = target_gap_idx(E_fem, kind, band_idx)  # band index fixed by the TRUTH
    gap_pred = (float(E_den[:, j - 1].max()), float(E_den[:, j].min()))
    dt = {j: gap_true} if gap_true[1] > gap_true[0] else {}
    dp = {j: gap_pred} if gap_pred[1] > gap_pred[0] else {}
    loss, ious = band_gap_iou_loss([dt], [dp])
    return dict(
        iou=float(ious[0]),
        iou_loss=float(loss),
        band=int(j),
        gap_true=tuple(map(float, gap_true)),
        gap_pred=tuple(map(float, gap_pred)),
    )
