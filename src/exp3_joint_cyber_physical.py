"""
Experiments 3 and 4:
  - Experiment 3: Zero-Leakage Joint Physical Pipe Burst vs. Stealthy Cyber FDIA
    Discrimination via Leave-One-Sensor-Out Multi-Hop Hydraulic Consistency Ratio (MH-HCR)
    on C-Town. Uses strictly disjoint validation junctions/trajectories to freeze tau_HCR
    and evaluates frozen thresholds on unseen held-out test junctions/trajectories.
  - Experiment 4: Sensor Occlusion Resilience (0%, 20%, 40%, 60% sensor dropout) and
    Physics-Loss Component Ablation (Full HydroPI-GNN vs. Mass-Only vs. Head-Only vs.
    Vanilla GNN vs. MLP).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wntr
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from src.hydraulic_graph import (
    HydraulicGraphData,
    build_hydraulic_graph,
    get_hydraulic_sensor_neighbors,
    to_torch_graph_tensors,
)
from src.pignn_model import ConductanceGraphBlock, MLPStateEstimator, compute_physics_losses

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
CTOWN_INP = ROOT / "data" / "batadal" / "CTOWN.INP"
RESULTS_DIR = ROOT / "results"


class ResidualHydroPIGNN(nn.Module):
    """Residual Physics-Informed Graph Neural Network (HydroPI-GNN)."""

    def __init__(self, in_node_dim: int = 7, hidden_dim: int = 64, num_layers: int = 5, dropout: float = 0.05) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [ConductanceGraphBlock(hidden_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.zone_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.delta_h_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.leak_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.edge_flow_out = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        h_nom_m: torch.Tensor,
        adj_norm: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_log_r: torch.Tensor,
        dh_scale: float = 3.0,
        q_scale: float = 0.05,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.input_proj(node_feats)
        for blk in self.blocks:
            h = blk(h, adj_norm)

        obs_mask = node_feats[:, :, 1:2]
        g_ctx = torch.sum(h * obs_mask, dim=1, keepdim=True) / torch.clamp(obs_mask.sum(dim=1, keepdim=True), min=1.0)
        h = self.zone_gate(torch.cat([h, g_ctx.expand_as(h)], dim=-1))

        delta_h = self.delta_h_out(h).squeeze(-1) * dh_scale
        h_pred_m = h_nom_m + delta_h
        leak_pred = F.softplus(self.leak_out(h).squeeze(-1) - 3.5) * 0.01

        hu = h[:, edge_src, :]
        hv = h[:, edge_dst, :]
        dh_edge = (h_pred_m[:, edge_src] - h_pred_m[:, edge_dst]).unsqueeze(-1) / 10.0
        lr = edge_log_r.view(1, -1, 1).expand(h.size(0), -1, 1)
        q_pred = self.edge_flow_out(torch.cat([hu, hv, dh_edge, lr], dim=-1)).squeeze(-1) * q_scale
        return h_pred_m, q_pred, leak_pred


def select_representative_sensors(graph: HydraulicGraphData, num_sensors: int = 32) -> np.ndarray:
    """Select 32 sparse pressure sensors anchored on the 12 BATADAL junctions plus distributed DMA nodes."""
    anchor_names = [
        "J280", "J269", "J300", "J256", "J289", "J415",
        "J302", "J306", "J307", "J317", "J14", "J422",
    ]
    selected = [graph.node_to_idx[n] for n in anchor_names if n in graph.node_to_idx]
    non_source = [i for i in range(len(graph.node_names)) if not graph.node_is_source[i] and i not in selected]

    while len(selected) < num_sensors and non_source:
        best_node, best_d = None, -1.0
        for cand in non_source:
            d_min = min(float(graph.hydraulic_dist[cand, s]) for s in selected)
            if d_min < 1e5 and d_min > best_d:
                best_d, best_node = d_min, cand
        if best_node is None:
            break
        selected.append(best_node)
        non_source.remove(best_node)
    return np.array(sorted(selected), dtype=np.int64)


def simulate_ctown_splits(
    graph: HydraulicGraphData,
    sensor_idx: np.ndarray,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Generate strictly disjoint Training (normal only), Validation (for freezing tau_HCR),
    and Held-Out Test splits on C-Town using EPANET 2.2 pressure-driven simulations.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    node_names = graph.node_names
    edge_names = graph.edge_names
    N = len(node_names)

    def run_epanet(demand_scale: float, leak_node: str | None = None, leak_area: float = 0.0, hours: int = 48, jitter_seed: int | None = None):
        wn = wntr.network.WaterNetworkModel(str(CTOWN_INP))
        wn.options.time.duration = hours * 3600
        wn.options.time.hydraulic_timestep = 3600
        wn.options.time.report_timestep = 3600
        wn.options.hydraulic.demand_model = "PDD"
        wn.options.hydraulic.required_pressure = 15.0
        wn.options.hydraulic.minimum_pressure = 0.0

        r_loc = np.random.default_rng(jitter_seed) if jitter_seed is not None else rng
        for _, junc in wn.junctions():
            for ts in junc.demand_timeseries_list:
                ts.base_value = float(ts.base_value) * demand_scale * float(r_loc.uniform(0.95, 1.05))

        if leak_node is not None and leak_area > 0.0:
            wn.get_node(leak_node).emitter_coefficient = float(0.75 * leak_area * np.sqrt(2.0 * 9.81))

        sim = wntr.sim.EpanetSimulator(wn)
        res = sim.run_sim(file_prefix=str(RESULTS_DIR / f"tmp_epanet_{seed}"))
        H = res.node["head"][node_names].values.astype(np.float32)
        D = res.node["demand"][node_names].values.astype(np.float32)
        Q = res.link["flowrate"][edge_names].values.astype(np.float32)
        return H[6:], D[6:], Q[6:]

    print("[Exp 3/4 EPANET] Simulating nominal reference and normal training trajectories on C-Town...")
    H_ref_raw, _, _ = run_epanet(demand_scale=1.0, hours=120, jitter_seed=0)
    hr_ref = (np.arange(len(H_ref_raw)) + 6) % 24
    H_nom_24 = np.array([H_ref_raw[hr_ref == h].mean(axis=0) for h in range(24)], dtype=np.float32)

    H_tr_list, D_tr_list, Q_tr_list, hr_tr_list = [], [], [], []
    for k, scale in enumerate([0.86, 0.91, 0.96, 1.00, 1.04, 1.09, 1.14]):
        H, D, Q = run_epanet(demand_scale=scale, hours=72, jitter_seed=100 + k)
        H_tr_list.append(H)
        D_tr_list.append(D)
        Q_tr_list.append(Q)
        hr_tr_list.append((np.arange(len(H)) + 6) % 24)

    H_train = np.concatenate(H_tr_list, axis=0)
    D_train = np.concatenate(D_tr_list, axis=0)
    Q_train = np.concatenate(Q_tr_list, axis=0)
    hr_train = np.concatenate(hr_tr_list, axis=0)

    # Collect broad pool of candidate leak junctions near metered sensors across DMAs, then partition disjointly
    pool_nodes = []
    for s_id in sensor_idx:
        dists = graph.shortest_dist_m[s_id]
        nbrs = [i for i in range(N) if (not graph.node_is_source[i]) and (10.0 < dists[i] < 650.0)]
        rng.shuffle(nbrs)
        for cand in nbrs[:2]:
            pool_nodes.append(node_names[cand])
    pool_nodes = list(dict.fromkeys(pool_nodes))
    rng.shuffle(pool_nodes)

    val_junctions = pool_nodes[:22]
    test_junctions = pool_nodes[22:52]
    assert set(val_junctions).isdisjoint(set(test_junctions))

    def build_fault_split(split_name: str, norm_scale: float, norm_seed: int, n_norm: int, junc_list: List[str], seed_offset: int):
        H_n_raw, _, _ = run_epanet(demand_scale=norm_scale, hours=144, jitter_seed=norm_seed)
        hr_n_raw = (np.arange(len(H_n_raw)) + 6) % 24
        idx_n = np.linspace(0, len(H_n_raw) - 1, n_norm).astype(int)
        H_c0_true = H_n_raw[idx_n]
        H_c0_obs = H_c0_true + rng.normal(0.0, 0.05, size=H_c0_true.shape).astype(np.float32)
        hr_c0 = hr_n_raw[idx_n]

        H_c1_true_l, H_c1_obs_l, hr_c1_l, drops_obs = [], [], [], []
        for k, ln in enumerate(junc_list):
            scale = float(rng.uniform(0.95, 1.05))
            jseed = seed_offset + k
            H_base, _, _ = run_epanet(demand_scale=scale, hours=36, jitter_seed=jseed)
            diam = float(rng.uniform(0.050, 0.095))
            area = float(np.pi * (diam / 2.0) ** 2)
            H_lk, _, _ = run_epanet(demand_scale=scale, leak_node=ln, leak_area=area, hours=36, jitter_seed=jseed)

            drops = H_base[:, sensor_idx] - H_lk[:, sensor_idx]
            max_drop = np.max(drops, axis=1)
            valid = np.where((max_drop >= 0.7) & (max_drop <= 14.0))[0]
            if len(valid) == 0:
                continue
            chosen = valid[:6]
            H_c1_true_l.append(H_lk[chosen])
            H_c1_obs_l.append(H_lk[chosen] + rng.normal(0.0, 0.05, size=H_lk[chosen].shape).astype(np.float32))
            hr_c1_l.append((chosen + 6) % 24)
            drops_obs.extend(max_drop[chosen].tolist())

        H_c1_true = np.concatenate(H_c1_true_l, axis=0)
        H_c1_obs = np.concatenate(H_c1_obs_l, axis=0)
        hr_c1 = np.concatenate(hr_c1_l, axis=0)
        n_b = len(H_c1_obs)

        # Stealthy Cyber FDIA sampled from exact empirical burst drop distribution
        idx_c2 = np.linspace(0, len(H_n_raw) - 1, n_b).astype(int)
        H_c2_true = H_n_raw[idx_c2].copy()
        H_c2_obs = H_c2_true + rng.normal(0.0, 0.05, size=H_c2_true.shape).astype(np.float32)
        hr_c2 = hr_n_raw[idx_c2].copy()
        c2_targets = np.zeros(n_b, dtype=np.int64)
        for i in range(n_b):
            mag = float(rng.choice(drops_obs))
            s_pos = int(rng.integers(0, len(sensor_idx)))
            c2_targets[i] = s_pos
            sign = -1.0 if rng.random() < 0.85 else 1.0
            H_c2_obs[i, sensor_idx[s_pos]] += sign * mag

        # Compound events (active burst + simultaneous cyber spoofing on another sensor)
        H_c3_obs = H_c1_obs.copy()
        hr_c3 = hr_c1.copy()
        for i in range(n_b):
            s_pos = int(rng.integers(0, len(sensor_idx)))
            mag = float(rng.choice(drops_obs))
            H_c3_obs[i, sensor_idx[s_pos]] -= mag

        print(
            f"[Exp 3/4 EPANET] {split_name:10s} split -> Normal={n_norm}, Burst={n_b}, FDIA={n_b}, "
            f"Compound={n_b} (median burst drop = {np.median(drops_obs):.2f} m)"
        )
        return {
            "H_c0_true": H_c0_true, "H_c0_obs": H_c0_obs, "hr_c0": hr_c0,
            "H_c1_true": H_c1_true, "H_c1_obs": H_c1_obs, "hr_c1": hr_c1,
            "H_c2_true": H_c2_true, "H_c2_obs": H_c2_obs, "hr_c2": hr_c2, "c2_targets": c2_targets,
            "H_c3_obs": H_c3_obs, "hr_c3": hr_c3,
            "median_drop_m": round(float(np.median(drops_obs)), 2),
        }

    val_split = build_fault_split("Validation", norm_scale=0.98, norm_seed=777, n_norm=60, junc_list=val_junctions, seed_offset=500)
    test_split = build_fault_split("HeldOutTest", norm_scale=1.02, norm_seed=999, n_norm=90, junc_list=test_junctions, seed_offset=800)

    return {
        "H_nom_24": H_nom_24,
        "H_train": H_train, "D_train": D_train, "Q_train": Q_train, "hr_train": hr_train,
        "val": val_split,
        "test": test_split,
    }


def make_residual_node_features(
    H_obs: np.ndarray,
    H_nom_24: np.ndarray,
    sensor_idx: np.ndarray,
    elevations: np.ndarray,
    is_source: np.ndarray,
    hours: np.ndarray,
    dh_scale: float = 3.0,
    active_mask_override: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    T, N = H_obs.shape
    H_nom = H_nom_24[hours % 24]
    feats = np.zeros((T, N, 7), dtype=np.float32)
    mask = np.zeros((T, N), dtype=np.float32)

    elev_norm = (elevations - np.mean(elevations)) / (np.std(elevations) + 1e-5)
    hnom_mean = float(np.mean(H_nom_24))
    hnom_std = float(np.std(H_nom_24)) + 1e-5

    for t in range(T):
        active_s = sensor_idx[active_mask_override[t] > 0.5] if active_mask_override is not None else sensor_idx
        mask[t, active_s] = 1.0
        feats[t, active_s, 0] = (H_obs[t, active_s] - H_nom[t, active_s]) / dh_scale
        feats[t, :, 1] = mask[t]
        feats[t, :, 2] = (H_nom[t] - hnom_mean) / hnom_std
        feats[t, :, 3] = elev_norm
        feats[t, :, 4] = is_source.astype(np.float32)
        feats[t, :, 5] = np.sin(2.0 * np.pi * hours[t] / 24.0)
        feats[t, :, 6] = np.cos(2.0 * np.pi * hours[t] / 24.0)
    return feats, H_nom, mask


@torch.no_grad()
def compute_residual_mh_hcr(
    model: ResidualHydroPIGNN,
    X_feats: torch.Tensor,
    H_nom: torch.Tensor,
    H_obs: torch.Tensor,
    sensor_idx: np.ndarray,
    nbr_idx: np.ndarray,
    nbr_weights: np.ndarray,
    graph_tensors: Dict[str, torch.Tensor],
    edge_log_r: torch.Tensor,
    s_scale: np.ndarray | None = None,
    eps: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Quarantined Multi-Hop Hydraulic Consistency Ratio (MH-HCR).

    Step 1: Compute leave-one-sensor-out residuals r^{(-s)}(s, t) across all metered sensors
            to identify the peak suspected sensor s* for each snapshot.
    Step 2: Quarantine s* (mask s* from the input graph) when evaluating each hydraulically
            closest peer j in S_k(s*) via r^{(-s*, -j)}(j, t). This prevents a spoofed value
            at s* from propagating through GNN message passing and contaminating peer residuals.
    """
    model.eval()
    B = X_feats.size(0)
    S = len(sensor_idx)
    adj_norm = graph_tensors["adj_norm"]
    edge_src = graph_tensors["edge_src"]
    edge_dst = graph_tensors["edge_dst"]
    h_obs_np = H_obs.cpu().numpy()

    # Step 1: Leave-one-sensor-out masked residual for every sensor s
    r_masked = np.zeros((B, S), dtype=np.float32)
    for s_i, node_id in enumerate(sensor_idx):
        xm = X_feats.clone()
        xm[:, node_id, 0] = 0.0
        xm[:, node_id, 1] = 0.0
        hp, _, _ = model(xm, H_nom, adj_norm, edge_src, edge_dst, edge_log_r)
        r_masked[:, s_i] = np.abs(h_obs_np[:, node_id] - hp[:, node_id].cpu().numpy())

    # Identify peak suspected sensor s* per snapshot (using calibrated normal scale when provided)
    if s_scale is not None:
        peak_s = np.argmax(r_masked / s_scale[None, :], axis=1)
    else:
        peak_s = np.argmax(r_masked, axis=1)

    # Step 2: Quarantined peer residual r^{(-s*, -j)}(j, t) with suspected s* excluded from input graph
    k = nbr_idx.shape[1]
    peer_res_q = np.zeros((B, k), dtype=np.float32)
    for m in range(k):
        xm_q = X_feats.clone()
        peer_nodes = np.zeros(B, dtype=np.int64)
        for b in range(B):
            s_star = int(peak_s[b])
            j_s = int(nbr_idx[s_star, m])
            node_s_star = int(sensor_idx[s_star])
            node_j = int(sensor_idx[j_s])
            peer_nodes[b] = node_j
            # Quarantine both suspected sensor s* and evaluated peer j
            xm_q[b, node_s_star, 0] = 0.0
            xm_q[b, node_s_star, 1] = 0.0
            xm_q[b, node_j, 0] = 0.0
            xm_q[b, node_j, 1] = 0.0
        hp_q, _, _ = model(xm_q, H_nom, adj_norm, edge_src, edge_dst, edge_log_r)
        hp_q_np = hp_q.cpu().numpy()
        peer_res_q[:, m] = np.abs(h_obs_np[np.arange(B), peer_nodes] - hp_q_np[np.arange(B), peer_nodes])

    # Compute Quarantined MH-HCR at peak suspected sensor s*
    peak_hcr = np.zeros(B, dtype=np.float32)
    for b in range(B):
        s_star = int(peak_s[b])
        nbr_weighted = float(np.sum(peer_res_q[b] * nbr_weights[s_star]))
        peak_hcr[b] = r_masked[b, s_star] / (eps + nbr_weighted)

    return peak_hcr, r_masked, peak_s


def run_experiments_3_and_4(seed: int = 42) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 3 & 4] Running on {device}")

    _, graph = build_hydraulic_graph(CTOWN_INP)
    graph_tensors = to_torch_graph_tensors(graph, device)
    r0_si = 1.0
    edge_log_r = torch.tensor(
        np.log1p(graph.edge_resistance / r0_si) / (np.std(np.log1p(graph.edge_resistance / r0_si)) + 1e-5),
        dtype=torch.float32,
        device=device,
    )

    sensor_idx = select_representative_sensors(graph, num_sensors=32)
    nbr_idx, nbr_weights = get_hydraulic_sensor_neighbors(graph.hydraulic_dist, sensor_idx.tolist(), k_neighbors=4)

    sim = simulate_ctown_splits(graph, sensor_idx, seed=seed)
    H_nom_24 = sim["H_nom_24"]
    H_tr, D_tr, Q_tr, hr_tr = sim["H_train"], sim["D_train"], sim["Q_train"], sim["hr_train"]
    val_s, test_s = sim["val"], sim["test"]

    rng = np.random.default_rng(seed)
    H_tr_noisy = H_tr + rng.normal(0.0, 0.05, size=H_tr.shape).astype(np.float32)
    X_tr, H_nom_tr, M_tr = make_residual_node_features(
        H_tr_noisy, H_nom_24, sensor_idx, graph.node_elevation, graph.node_is_source, hr_tr
    )

    flow_meter_names = ["PU1", "PU2", "PU4", "PU7", "PU10", "V2"]
    flow_idx = [graph.edge_names.index(n) for n in flow_meter_names if n in graph.edge_names]
    F_mask = np.zeros((len(H_tr), len(graph.edge_names)), dtype=np.float32)
    F_mask[:, flow_idx] = 1.0

    def train_variant(name: str, lambda_mass: float, lambda_head: float, lambda_sparse: float, epochs: int = 75) -> ResidualHydroPIGNN:
        torch.manual_seed(seed)
        model = ResidualHydroPIGNN(in_node_dim=7, hidden_dim=64, num_layers=5, dropout=0.05).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        X_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
        Hn_t = torch.tensor(H_nom_tr, dtype=torch.float32, device=device)
        H_t = torch.tensor(H_tr, dtype=torch.float32, device=device)
        M_t = torch.tensor(M_tr, dtype=torch.float32, device=device)
        D_t = torch.tensor(D_tr, dtype=torch.float32, device=device)
        Q_t = torch.tensor(Q_tr, dtype=torch.float32, device=device)
        FM_t = torch.tensor(F_mask, dtype=torch.float32, device=device)

        bs = 32
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(X_t), device=device)
            for i in range(0, len(X_t), bs):
                idx = perm[i : i + bs]
                xb = X_t[idx].clone()
                hnb, hb, mb, db, qb, fmb = Hn_t[idx], H_t[idx], M_t[idx], D_t[idx], Q_t[idx], FM_t[idx]

                drop_p = float(0.15 + 0.35 * torch.rand(1).item())
                drop = (torch.rand_like(mb) < drop_p) & (mb > 0.5)
                xb[:, :, 0] = torch.where(drop, torch.zeros_like(xb[:, :, 0]), xb[:, :, 0])
                xb[:, :, 1] = torch.where(drop, torch.zeros_like(xb[:, :, 1]), xb[:, :, 1])

                opt.zero_grad()
                hp, qp, lp = model(
                    xb, hnb, graph_tensors["adj_norm"], graph_tensors["edge_src"],
                    graph_tensors["edge_dst"], edge_log_r,
                )
                loss, _ = compute_physics_losses(
                    hp, qp, lp, hb, mb, db, graph_tensors,
                    q_target=qb, flow_mask=fmb,
                    lambda_mass=lambda_mass, lambda_head=lambda_head, lambda_sparse=lambda_sparse,
                    h_scale=3.0, q_scale=0.05,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
        print(f"  Trained {name}")
        return model

    print("[Exp 3 & 4] Training HydroPI-GNN and physics ablation variants...")
    pignn_full = train_variant("HydroPI_GNN_Full", lambda_mass=1.5, lambda_head=1.2, lambda_sparse=0.05)
    pignn_mass = train_variant("PIGNN_MassOnly", lambda_mass=1.5, lambda_head=0.0, lambda_sparse=0.05)
    pignn_head = train_variant("PIGNN_HeadOnly", lambda_mass=0.0, lambda_head=1.2, lambda_sparse=0.05)
    gnn_vanilla = train_variant("Vanilla_GNN", lambda_mass=0.0, lambda_head=0.0, lambda_sparse=0.0)

    torch.manual_seed(seed)
    mlp = MLPStateEstimator(in_dim=len(sensor_idx) * 2 + 2, num_nodes=len(graph.node_names), hidden_dim=128).to(device)
    opt_m = torch.optim.AdamW(mlp.parameters(), lr=2.5e-3, weight_decay=1e-4)
    dH_tr_s = torch.tensor((H_tr_noisy[:, sensor_idx] - H_nom_tr[:, sensor_idx]) / 3.0, dtype=torch.float32, device=device)
    dH_tr_true_s = torch.tensor(H_tr[:, sensor_idx] - H_nom_tr[:, sensor_idx], dtype=torch.float32, device=device)
    hr_tr_sc = torch.tensor(np.column_stack([np.sin(2 * np.pi * hr_tr / 24.0), np.cos(2 * np.pi * hr_tr / 24.0)]), dtype=torch.float32, device=device)
    mlp.train()
    for _ in range(90):
        keep = (torch.rand_like(dH_tr_s) >= 0.30).float()
        xin = torch.cat([dH_tr_s * keep, keep, hr_tr_sc], dim=1)
        opt_m.zero_grad()
        loss = F.mse_loss(mlp(xin, 0.0, 3.0)[:, sensor_idx], dH_tr_true_s)
        loss.backward()
        opt_m.step()
    mlp.eval()

    # ==================================================================
    # EXPERIMENT 3: Strictly Zero-Leakage Validation -> Frozen Held-Out Test
    # ==================================================================
    print("[Exp 3] Tuning tau_HCR strictly on Validation Split and evaluating frozen thresholds on Held-Out Test...")

    def pack_split(sp: Dict[str, np.ndarray]):
        H_obs = np.concatenate([sp["H_c0_obs"], sp["H_c1_obs"], sp["H_c2_obs"]], axis=0)
        hr = np.concatenate([sp["hr_c0"], sp["hr_c1"], sp["hr_c2"]], axis=0)
        y3 = np.concatenate([
            np.zeros(len(sp["H_c0_obs"]), dtype=np.int64),
            np.ones(len(sp["H_c1_obs"]), dtype=np.int64),
            np.full(len(sp["H_c2_obs"]), 2, dtype=np.int64),
        ])
        Xf, Hnom, _ = make_residual_node_features(H_obs, H_nom_24, sensor_idx, graph.node_elevation, graph.node_is_source, hr)
        return H_obs, hr, y3, Xf, Hnom

    H_val_obs, hr_val, y3_val, X_val, Hnom_val = pack_split(val_s)
    H_te_obs, hr_te, y3_te, X_te, Hnom_te = pack_split(test_s)

    X_cal_t = torch.tensor(X_tr[:120], device=device)
    Hnom_cal_t = torch.tensor(H_nom_tr[:120], device=device)
    H_cal_t = torch.tensor(H_tr_noisy[:120], device=device)

    def freeze_tau_on_val(val_max_rn: np.ndarray, val_hcr: np.ndarray, tau_anom: float, y_val: np.ndarray, grid: np.ndarray) -> float:
        best_f1, best_tau = -1.0, float(grid[0])
        for cand in grid:
            pr = np.zeros_like(y_val)
            ia = val_max_rn >= tau_anom
            pr[ia & (val_hcr < cand)] = 1
            pr[ia & (val_hcr >= cand)] = 2
            f1m = float(f1_score(y_val, pr, average="macro"))
            if f1m > best_f1:
                best_f1, best_tau = f1m, float(cand)
        return best_tau

    def eval_gnn_zero_leakage(model: ResidualHydroPIGNN):
        _, cal_rm, _ = compute_residual_mh_hcr(
            model, X_cal_t, Hnom_cal_t, H_cal_t, sensor_idx, nbr_idx, nbr_weights, graph_tensors, edge_log_r
        )
        s_scale = np.percentile(cal_rm, 95, axis=0) + 0.08
        tau_anom = float(np.percentile(np.max(cal_rm / s_scale[None, :], axis=1), 98)) * 1.15

        # Validation pass -> freeze tau_hcr strictly on validation set!
        pk_hcr_v, rm_v, _ = compute_residual_mh_hcr(
            model, torch.tensor(X_val, device=device), torch.tensor(Hnom_val, device=device),
            torch.tensor(H_val_obs, device=device), sensor_idx, nbr_idx, nbr_weights, graph_tensors, edge_log_r,
            s_scale=s_scale,
        )
        rm_v_n = rm_v / s_scale[None, :]
        frozen_tau_hcr = freeze_tau_on_val(np.max(rm_v_n, axis=1), pk_hcr_v, tau_anom, y3_val, np.linspace(1.2, 8.0, 69))

        # Held-out test evaluation using FROZEN (tau_anom, frozen_tau_hcr)
        pk_hcr, rm_t, pk_t = compute_residual_mh_hcr(
            model, torch.tensor(X_te, device=device), torch.tensor(Hnom_te, device=device),
            torch.tensor(H_te_obs, device=device), sensor_idx, nbr_idx, nbr_weights, graph_tensors, edge_log_r,
            s_scale=s_scale,
        )
        rm_t_n = rm_t / s_scale[None, :]
        max_rn = np.max(rm_t_n, axis=1)

        pred = np.zeros_like(y3_te)
        ia = max_rn >= tau_anom
        pred[ia & (pk_hcr < frozen_tau_hcr)] = 1
        pred[ia & (pk_hcr >= frozen_tau_hcr)] = 2
        cm = confusion_matrix(y3_te, pred, labels=[0, 1, 2])

        fault_idx = np.where(y3_te > 0)[0]
        y_cyber = (y3_te[fault_idx] == 2).astype(int)
        c2_start = len(test_s["H_c0_obs"]) + len(test_s["H_c1_obs"])

        # Compound test events using frozen thresholds
        X_c3, Hnom_c3, _ = make_residual_node_features(
            test_s["H_c3_obs"], H_nom_24, sensor_idx, graph.node_elevation, graph.node_is_source, test_s["hr_c3"]
        )
        pk_hcr_c3, rm_c3, _ = compute_residual_mh_hcr(
            model, torch.tensor(X_c3, device=device), torch.tensor(Hnom_c3, device=device),
            torch.tensor(test_s["H_c3_obs"], device=device), sensor_idx, nbr_idx, nbr_weights, graph_tensors, edge_log_r,
            s_scale=s_scale,
        )
        rm_c3_n = rm_c3 / s_scale[None, :]
        c3_rate = float(np.mean((np.max(rm_c3_n, axis=1) >= tau_anom) & (pk_hcr_c3 >= frozen_tau_hcr)))

        return {
            "anomaly_AUROC": round(float(roc_auc_score((y3_te > 0).astype(int), max_rn)), 4),
            "burst_vs_cyber_AUROC": round(float(roc_auc_score(y_cyber, pk_hcr[fault_idx])), 4),
            "macro_F1_3class": round(float(f1_score(y3_te, pred, average="macro")), 4),
            "false_quarantine_rate": round(float(cm[1, 2] / max(np.sum(cm[1]), 1)), 4),
            "burst_recall": round(float(cm[1, 1] / max(np.sum(cm[1]), 1)), 4),
            "cyber_sensor_pinpoint_acc": round(float(np.mean(pk_t[c2_start:] == test_s["c2_targets"])), 4),
            "compound_cyber_detection_rate": round(c3_rate, 4),
            "frozen_tau_hcr": round(frozen_tau_hcr, 3),
            "median_HCR_normal": round(float(np.median(pk_hcr[y3_te == 0])), 3),
            "median_HCR_burst": round(float(np.median(pk_hcr[y3_te == 1])), 3),
            "median_HCR_cyber": round(float(np.median(pk_hcr[y3_te == 2])), 3),
            "confusion_matrix": cm.tolist(),
        }, pk_hcr, np.max(rm_t, axis=1)

    exp3: Dict[str, object] = {
        "split_counts": {
            "train_normal": int(len(H_tr)),
            "cal_normal": 120,
            "val_normal": int(len(val_s["H_c0_obs"])),
            "val_burst": int(len(val_s["H_c1_obs"])),
            "val_fdia": int(len(val_s["H_c2_obs"])),
            "test_normal": int(len(test_s["H_c0_obs"])),
            "test_burst": int(len(test_s["H_c1_obs"])),
            "test_fdia": int(len(test_s["H_c2_obs"])),
            "test_compound": int(len(test_s["H_c3_obs"])),
            "val_median_drop_m": val_s["median_drop_m"],
            "test_median_drop_m": test_s["median_drop_m"],
        }
    }
    exp3["HydroPI_GNN"], hcr_pi, maxr_pi = eval_gnn_zero_leakage(pignn_full)
    exp3["Vanilla_GNN"], hcr_van, maxr_van = eval_gnn_zero_leakage(gnn_vanilla)

    # MLP quarantined leave-two-out zero-leakage baseline (exact same protocol as GNNs)
    def mlp_rm_and_hcr(H_obs_arr: np.ndarray, Hnom_arr: np.ndarray, hr_arr: np.ndarray, s_scale: np.ndarray | None = None):
        B = len(H_obs_arr)
        S = len(sensor_idx)
        dH_s = (H_obs_arr[:, sensor_idx] - Hnom_arr[:, sensor_idx]) / 3.0
        hr_sc = np.column_stack([np.sin(2 * np.pi * hr_arr / 24.0), np.cos(2 * np.pi * hr_arr / 24.0)])
        rm = np.zeros((B, S), dtype=np.float32)
        with torch.no_grad():
            for s_i in range(S):
                keep = np.ones((B, S), dtype=np.float32)
                keep[:, s_i] = 0.0
                xin = torch.tensor(np.concatenate([dH_s * keep, keep, hr_sc], axis=1), dtype=torch.float32, device=device)
                pred_h = Hnom_arr[:, sensor_idx[s_i]] + mlp(xin, 0.0, 3.0)[:, sensor_idx[s_i]].cpu().numpy()
                rm[:, s_i] = np.abs(H_obs_arr[:, sensor_idx[s_i]] - pred_h)
            pk = np.argmax(rm / s_scale[None, :], axis=1) if s_scale is not None else np.argmax(rm, axis=1)
            k = nbr_idx.shape[1]
            peer_q = np.zeros((B, k), dtype=np.float32)
            for m in range(k):
                keep = np.ones((B, S), dtype=np.float32)
                j_arr = np.zeros(B, dtype=np.int64)
                for b in range(B):
                    s_star = int(pk[b])
                    j_s = int(nbr_idx[s_star, m])
                    j_arr[b] = j_s
                    keep[b, s_star] = 0.0
                    keep[b, j_s] = 0.0
                xin = torch.tensor(np.concatenate([dH_s * keep, keep, hr_sc], axis=1), dtype=torch.float32, device=device)
                pred_all = mlp(xin, 0.0, 3.0).cpu().numpy()
                pred_j = Hnom_arr[np.arange(B), sensor_idx[j_arr]] + pred_all[np.arange(B), sensor_idx[j_arr]]
                peer_q[:, m] = np.abs(H_obs_arr[np.arange(B), sensor_idx[j_arr]] - pred_j)
        pk_hcr = np.array([rm[b, pk[b]] / (0.08 + float(np.sum(peer_q[b] * nbr_weights[pk[b]]))) for b in range(B)], dtype=np.float32)
        return pk_hcr, rm, pk

    _, rm_m_cal, _ = mlp_rm_and_hcr(H_tr_noisy[:120], H_nom_tr[:120], hr_tr[:120])
    s_sc_m = np.percentile(rm_m_cal, 95, axis=0) + 0.08
    tau_m = float(np.percentile(np.max(rm_m_cal / s_sc_m[None, :], axis=1), 98)) * 1.15

    pk_hcr_mv, rm_mv, _ = mlp_rm_and_hcr(H_val_obs, Hnom_val, hr_val, s_scale=s_sc_m)
    rm_mv_n = rm_mv / s_sc_m[None, :]
    frozen_tau_m = freeze_tau_on_val(np.max(rm_mv_n, axis=1), pk_hcr_mv, tau_m, y3_val, np.linspace(1.2, 8.0, 69))

    pk_hcr_mt, rm_mt, pk_mt = mlp_rm_and_hcr(H_te_obs, Hnom_te, hr_te, s_scale=s_sc_m)
    rm_mt_n = rm_mt / s_sc_m[None, :]
    max_mt = np.max(rm_mt_n, axis=1)
    pr_m = np.zeros_like(y3_te)
    ia_m = max_mt >= tau_m
    pr_m[ia_m & (pk_hcr_mt < frozen_tau_m)] = 1
    pr_m[ia_m & (pk_hcr_mt >= frozen_tau_m)] = 2
    cm_m = confusion_matrix(y3_te, pr_m, labels=[0, 1, 2])
    fault_idx = np.where(y3_te > 0)[0]
    y_cyber = (y3_te[fault_idx] == 2).astype(int)
    c2_start = len(test_s["H_c0_obs"]) + len(test_s["H_c1_obs"])
    exp3["MLP_Baseline"] = {
        "anomaly_AUROC": round(float(roc_auc_score((y3_te > 0).astype(int), max_mt)), 4),
        "burst_vs_cyber_AUROC": round(float(roc_auc_score(y_cyber, pk_hcr_mt[fault_idx])), 4),
        "macro_F1_3class": round(float(f1_score(y3_te, pr_m, average="macro")), 4),
        "false_quarantine_rate": round(float(cm_m[1, 2] / max(np.sum(cm_m[1]), 1)), 4),
        "burst_recall": round(float(cm_m[1, 1] / max(np.sum(cm_m[1]), 1)), 4),
        "cyber_sensor_pinpoint_acc": round(float(np.mean(pk_mt[c2_start:] == test_s["c2_targets"])), 4),
        "frozen_tau_hcr": round(frozen_tau_m, 3),
        "confusion_matrix": cm_m.tolist(),
    }

    # PCA-SPE zero-leakage baseline
    pca = PCA(n_components=0.95, random_state=seed)
    pca.fit(H_tr_noisy[:, sensor_idx] - H_nom_tr[:, sensor_idx])
    pca_cal_res = np.abs((H_tr_noisy[:120, sensor_idx] - H_nom_tr[:120, sensor_idx]) - pca.inverse_transform(pca.transform(H_tr_noisy[:120, sensor_idx] - H_nom_tr[:120, sensor_idx])))
    tau_p = float(np.percentile(np.max(pca_cal_res, axis=1), 98)) * 1.15

    d_val_s = H_val_obs[:, sensor_idx] - Hnom_val[:, sensor_idx]
    pca_val_res = np.abs(d_val_s - pca.inverse_transform(pca.transform(d_val_s)))
    pca_val_max = np.max(pca_val_res, axis=1)
    pca_val_ratio = pca_val_max / (0.08 + np.mean(pca_val_res, axis=1))
    frozen_tau_p = freeze_tau_on_val(pca_val_max, pca_val_ratio, tau_p, y3_val, np.linspace(1.2, 10.0, 69))

    d_te_s = H_te_obs[:, sensor_idx] - Hnom_te[:, sensor_idx]
    pca_te_res = np.abs(d_te_s - pca.inverse_transform(pca.transform(d_te_s)))
    pca_te_max = np.max(pca_te_res, axis=1)
    pca_te_ratio = pca_te_max / (0.08 + np.mean(pca_te_res, axis=1))
    pr_p = np.zeros_like(y3_te)
    ia_p = pca_te_max >= tau_p
    pr_p[ia_p & (pca_te_ratio < frozen_tau_p)] = 1
    pr_p[ia_p & (pca_te_ratio >= frozen_tau_p)] = 2
    cm_p = confusion_matrix(y3_te, pr_p, labels=[0, 1, 2])
    exp3["PCA_SPE"] = {
        "anomaly_AUROC": round(float(roc_auc_score((y3_te > 0).astype(int), pca_te_max)), 4),
        "burst_vs_cyber_AUROC": round(float(roc_auc_score(y_cyber, pca_te_ratio[fault_idx])), 4),
        "macro_F1_3class": round(float(f1_score(y3_te, pr_p, average="macro")), 4),
        "false_quarantine_rate": round(float(cm_p[1, 2] / max(np.sum(cm_p[1]), 1)), 4),
        "burst_recall": round(float(cm_p[1, 1] / max(np.sum(cm_p[1]), 1)), 4),
        "frozen_tau_hcr": round(frozen_tau_p, 3),
        "confusion_matrix": cm_p.tolist(),
    }

    for k in ["PCA_SPE", "MLP_Baseline", "Vanilla_GNN", "HydroPI_GNN"]:
        v = exp3[k]
        print(
            f"  [Exp 3 Held-Out Test] {k:12s} | Anom={v['anomaly_AUROC']:.4f} | Burst-vs-Cyber={v['burst_vs_cyber_AUROC']:.4f} | "
            f"Macro-F1={v['macro_F1_3class']:.4f} | FQR={v['false_quarantine_rate']:.4f} | BurstRec={v['burst_recall']:.4f} | tau={v['frozen_tau_hcr']}"
        )

    # ==================================================================
    # EXPERIMENT 4: Sensor Occlusion Resilience & Physics-Loss Ablation
    # ==================================================================
    print("[Exp 4] Running Sensor Occlusion & Physics-Loss Ablation across 0%, 20%, 40%, 60% dropout...")
    n_b_ev = min(45, len(test_s["H_c1_true"]))
    H_eval_true = np.concatenate([test_s["H_c0_true"][:45], test_s["H_c1_true"][:n_b_ev]], axis=0)
    H_eval_obs = np.concatenate([test_s["H_c0_obs"][:45], test_s["H_c1_obs"][:n_b_ev]], axis=0)
    hr_eval = np.concatenate([test_s["hr_c0"][:45], test_s["hr_c1"][:n_b_ev]], axis=0)
    Hnom_eval = H_nom_24[hr_eval % 24]
    non_src = ~graph.node_is_source
    is_pipe = graph_tensors["edge_is_pipe"]
    edge_src = graph_tensors["edge_src"]
    edge_dst = graph_tensors["edge_dst"]
    edge_r = graph_tensors["edge_resistance"]

    models_abl = {
        "HydroPI_GNN_Full": pignn_full,
        "PIGNN_MassOnly": pignn_mass,
        "PIGNN_HeadOnly": pignn_head,
        "Vanilla_GNN": gnn_vanilla,
    }
    exp4: Dict[str, Dict[str, Dict[str, float]]] = {m: {} for m in list(models_abl.keys()) + ["MLP_Baseline"]}

    for rate in [0.0, 0.2, 0.4, 0.6]:
        mask_trials = []
        for tr_i in range(5):
            rng_m = np.random.default_rng(seed + int(rate * 100) * 10 + tr_i)
            keep = (rng_m.random((len(H_eval_obs), len(sensor_idx))) >= rate).astype(np.float32)
            for r in range(len(keep)):
                if keep[r].sum() < 5:
                    keep[r, rng_m.choice(len(sensor_idx), size=5, replace=False)] = 1.0
            mask_trials.append(keep)

        for mname, mod in models_abl.items():
            rmses_all, rmses_unobs, hw_list = [], [], []
            for keep in mask_trials:
                Xd, Hnd, _ = make_residual_node_features(
                    H_eval_obs, H_nom_24, sensor_idx, graph.node_elevation, graph.node_is_source, hr_eval,
                    active_mask_override=keep,
                )
                with torch.no_grad():
                    hp, qp, _ = mod(
                        torch.tensor(Xd, device=device), torch.tensor(Hnd, device=device),
                        graph_tensors["adj_norm"], edge_src, edge_dst, edge_log_r,
                    )
                    hp_np = hp.cpu().numpy()
                    rmses_all.append(float(np.sqrt(np.mean((hp_np[:, non_src] - H_eval_true[:, non_src]) ** 2))))
                    unobs = (1.0 - keep) > 0.5
                    err_s = hp_np[:, sensor_idx] - H_eval_true[:, sensor_idx]
                    rmses_unobs.append(float(np.sqrt(np.mean((err_s[unobs] if (rate > 0 and np.any(unobs)) else err_s) ** 2))))
                    dh_p = (hp[:, edge_src] - hp[:, edge_dst])[:, is_pipe]
                    q_p = qp[:, is_pipe]
                    hf_p = edge_r[is_pipe].unsqueeze(0) * torch.pow(torch.abs(q_p) + 1e-7, 0.852) * q_p
                    hw_list.append(float(torch.mean(torch.abs(torch.asinh(dh_p / 3.0) - torch.asinh(hf_p / 3.0))).item()))

            exp4[mname][f"{int(rate*100)}%"] = {
                "full_network_RMSE_m": round(float(np.mean(rmses_all)), 3),
                "sensor_interp_RMSE_m": round(float(np.mean(rmses_unobs)), 3),
                "hw_physics_residual": round(float(np.mean(hw_list)), 4),
            }

        mlp_s, mlp_all = [], []
        dH_ev_s = (H_eval_obs[:, sensor_idx] - Hnom_eval[:, sensor_idx]) / 3.0
        hr_ev_sc = np.column_stack([np.sin(2 * np.pi * hr_eval / 24.0), np.cos(2 * np.pi * hr_eval / 24.0)])
        for keep in mask_trials:
            xin = torch.tensor(np.concatenate([dH_ev_s * keep, keep, hr_ev_sc], axis=1), dtype=torch.float32, device=device)
            with torch.no_grad():
                pred = Hnom_eval + mlp(xin, 0.0, 3.0).cpu().numpy()
            unobs = (1.0 - keep) > 0.5
            err_s = pred[:, sensor_idx] - H_eval_true[:, sensor_idx]
            mlp_s.append(float(np.sqrt(np.mean((err_s[unobs] if (rate > 0 and np.any(unobs)) else err_s) ** 2))))
            mlp_all.append(float(np.sqrt(np.mean((pred[:, non_src] - H_eval_true[:, non_src]) ** 2))))

        exp4["MLP_Baseline"][f"{int(rate*100)}%"] = {
            "full_network_RMSE_m": round(float(np.mean(mlp_all)), 3),
            "sensor_interp_RMSE_m": round(float(np.mean(mlp_s)), 3),
            "hw_physics_residual": None,
        }
        rk = f"{int(rate*100)}%"
        print(
            f"  [Exp 4 Dropout {rk:3s}] Full-Net RMSE(m): "
            f"PI-Full={exp4['HydroPI_GNN_Full'][rk]['full_network_RMSE_m']:.3f}, "
            f"Mass={exp4['PIGNN_MassOnly'][rk]['full_network_RMSE_m']:.3f}, "
            f"Head={exp4['PIGNN_HeadOnly'][rk]['full_network_RMSE_m']:.3f}, "
            f"VanGNN={exp4['Vanilla_GNN'][rk]['full_network_RMSE_m']:.3f}, "
            f"MLP={exp4['MLP_Baseline'][rk]['full_network_RMSE_m']:.3f} | "
            f"HW-Res: PI={exp4['HydroPI_GNN_Full'][rk]['hw_physics_residual']:.4f} vs Van={exp4['Vanilla_GNN'][rk]['hw_physics_residual']:.4f}"
        )

    with open(RESULTS_DIR / "exp3_cyber_physical_results.json", "w") as f:
        json.dump(exp3, f, indent=2)
    with open(RESULTS_DIR / "exp4_ablation_results.json", "w") as f:
        json.dump(exp4, f, indent=2)
    np.savez_compressed(
        RESULTS_DIR / "exp3_hcr_distributions.npz",
        y_3class=y3_te,
        hcr_pi=hcr_pi,
        maxr_pi=maxr_pi,
        hcr_van=hcr_van,
        maxr_van=maxr_van,
    )
    return {"exp3": exp3, "exp4": exp4}


if __name__ == "__main__":
    run_experiments_3_and_4()
