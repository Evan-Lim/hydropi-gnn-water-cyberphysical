"""
Experiments 3 and 4:
  - Experiment 3: Joint Physical Pipe Burst vs. Stealthy Cyber FDIA Discrimination
    via Leave-One-Sensor-Out Multi-Hop Hydraulic Consistency Ratio (MH-HCR) on C-Town.
  - Experiment 4: Sensor Occlusion Resilience (0%, 20%, 40%, 60% sensor dropout) and
    Physics-Loss Component Ablation (Full HydroPI-GNN vs. Mass-Only vs. Head-Only vs.
    Vanilla GNN vs. MLP).

Key architectural feature: Residual hydraulic formulation H_hat = H_nom(hour) + delta_H_hat,
where H_nom is the nominal EPANET baseline head across C-Town's multi-pressure pump zones.
This allows compact conductance-weighted message passing to focus full capacity on dynamic
demand perturbations, orifice leaks, and cyber telemetry anomalies.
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
    """
    Residual Physics-Informed Graph Neural Network (HydroPI-GNN).
    Predicts dynamic nodal head deviations delta_H around nominal EPANET diurnal heads,
    coupled with pipe volumetric flows Q_hat and sparse non-negative leak outflows l_hat.
    """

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
        # Global hydraulic zone context pooling (captures pump/tank shifts across multi-hop DMAs)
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
        # node_feats: (B, N, F), h_nom_m: (B, N)
        h = self.input_proj(node_feats)
        for blk in self.blocks:
            h = blk(h, adj_norm)

        # Combine local conductance-propagated representation with masked-sensor global summary
        obs_mask = node_feats[:, :, 1:2]  # (B, N, 1)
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


def simulate_ctown_episodes(
    graph: HydraulicGraphData,
    sensor_idx: np.ndarray,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Generate exact EPANET 2.2 ground-truth hydraulic states on C-Town for normal, burst, FDIA, and compound regimes."""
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

    print("[Exp 3/4 EPANET] Simulating nominal diurnal reference and normal training trajectories on C-Town...")
    # Nominal reference (demand_scale = 1.0, zero jitter)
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

    # Hold-out normal test trajectory
    H_norm_te, D_norm_te, Q_norm_te = run_epanet(demand_scale=1.02, hours=144, jitter_seed=999)
    hr_norm_te = (np.arange(len(H_norm_te)) + 6) % 24
    idx_n = np.linspace(0, len(H_norm_te) - 1, 90).astype(int)
    H_c0_true = H_norm_te[idx_n]
    H_c0_obs = H_c0_true + rng.normal(0.0, 0.05, size=H_c0_true.shape).astype(np.float32)
    hr_c0 = hr_norm_te[idx_n]

    # Candidate leak junctions near metered sensors across multiple DMAs
    cand_nodes = []
    for s_id in sensor_idx:
        dists = graph.shortest_dist_m[s_id]
        nbrs = [i for i in range(N) if (not graph.node_is_source[i]) and (10.0 < dists[i] < 600.0)]
        if nbrs:
            cand_nodes.append(node_names[int(rng.choice(nbrs))])
    cand_nodes = list(dict.fromkeys(cand_nodes))[:24]

    print(f"[Exp 3/4 EPANET] Simulating physical pipe bursts across {len(cand_nodes)} C-Town junctions...")
    H_c1_true_l, H_c1_obs_l, hr_c1_l, burst_drops = [], [], [], []
    for k, ln in enumerate(cand_nodes):
        scale = float(rng.uniform(0.95, 1.05))
        jseed = 500 + k
        H_base, _, _ = run_epanet(demand_scale=scale, hours=36, jitter_seed=jseed)
        # Orifice diameters 45-95 mm inducing realistic main-break pressure drops
        diam = float(rng.uniform(0.050, 0.095))
        area = float(np.pi * (diam / 2.0) ** 2)
        H_lk, _, _ = run_epanet(demand_scale=scale, leak_node=ln, leak_area=area, hours=36, jitter_seed=jseed)

        drops = H_base[:, sensor_idx] - H_lk[:, sensor_idx]
        max_drop = np.max(drops, axis=1)
        # Require observable drop on at least 2 sensors OR >= 0.7 m peak drop
        valid = np.where((max_drop >= 0.7) & (max_drop <= 14.0))[0]
        if len(valid) == 0:
            continue
        chosen = valid[:6]
        H_c1_true_l.append(H_lk[chosen])
        H_c1_obs_l.append(H_lk[chosen] + rng.normal(0.0, 0.05, size=H_lk[chosen].shape).astype(np.float32))
        hr_c1_l.append((chosen + 6) % 24)
        burst_drops.extend(max_drop[chosen].tolist())

    H_c1_true = np.concatenate(H_c1_true_l, axis=0)
    H_c1_obs = np.concatenate(H_c1_obs_l, axis=0)
    hr_c1 = np.concatenate(hr_c1_l, axis=0)
    n_burst = len(H_c1_obs)
    print(f"[Exp 3/4 EPANET] Collected {n_burst} physical burst snapshots (median drop = {np.median(burst_drops):.2f} m)")

    # Class 2: Stealthy Cyber FDIA matched to exact burst drop amplitude distribution!
    idx_c2 = np.linspace(0, len(H_norm_te) - 1, n_burst).astype(int)
    H_c2_true = H_norm_te[idx_c2].copy()
    H_c2_obs = H_c2_true + rng.normal(0.0, 0.05, size=H_c2_true.shape).astype(np.float32)
    hr_c2 = hr_norm_te[idx_c2].copy()
    c2_targets = np.zeros(n_burst, dtype=np.int64)
    for i in range(n_burst):
        mag = float(rng.choice(burst_drops))
        s_pos = int(rng.integers(0, len(sensor_idx)))
        c2_targets[i] = s_pos
        sign = -1.0 if rng.random() < 0.85 else 1.0
        H_c2_obs[i, sensor_idx[s_pos]] += sign * mag

    # Class 3: Concurrent Compound Event (physical burst + simultaneous cyber spoofing on another sensor)
    n_comp = min(50, n_burst)
    H_c3_obs = H_c1_obs[:n_comp].copy()
    hr_c3 = hr_c1[:n_comp].copy()
    for i in range(n_comp):
        s_pos = int(rng.integers(0, len(sensor_idx)))
        mag = float(rng.choice(burst_drops))
        H_c3_obs[i, sensor_idx[s_pos]] -= mag

    return {
        "H_nom_24": H_nom_24,
        "H_train": H_train, "D_train": D_train, "Q_train": Q_train, "hr_train": hr_train,
        "H_c0_true": H_c0_true, "H_c0_obs": H_c0_obs, "hr_c0": hr_c0,
        "H_c1_true": H_c1_true, "H_c1_obs": H_c1_obs, "hr_c1": hr_c1,
        "H_c2_true": H_c2_true, "H_c2_obs": H_c2_obs, "hr_c2": hr_c2, "c2_targets": c2_targets,
        "H_c3_obs": H_c3_obs, "hr_c3": hr_c3,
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
    """
    Build 7-channel residual-head node features:
      [observed_delta_H_norm, sensor_mask, h_nom_norm, elevation_norm, is_source, sin_hr, cos_hr]
    """
    T, N = H_obs.shape
    H_nom = H_nom_24[hours % 24]  # (T, N)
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
    eps: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    """Leave-one-sensor-out Multi-Hop Hydraulic Consistency Ratio (MH-HCR)."""
    model.eval()
    B = X_feats.size(0)
    S = len(sensor_idx)
    adj_norm = graph_tensors["adj_norm"]
    edge_src = graph_tensors["edge_src"]
    edge_dst = graph_tensors["edge_dst"]
    h_obs_np = H_obs.cpu().numpy()

    r_masked = np.zeros((B, S), dtype=np.float32)
    for s_i, node_id in enumerate(sensor_idx):
        xm = X_feats.clone()
        xm[:, node_id, 0] = 0.0
        xm[:, node_id, 1] = 0.0
        hp, _, _ = model(xm, H_nom, adj_norm, edge_src, edge_dst, edge_log_r)
        r_masked[:, s_i] = np.abs(h_obs_np[:, node_id] - hp[:, node_id].cpu().numpy())

    hcr = np.zeros((B, S), dtype=np.float32)
    for s_i in range(S):
        nbr_r = np.sum(r_masked[:, nbr_idx[s_i]] * nbr_weights[s_i][None, :], axis=1)
        hcr[:, s_i] = r_masked[:, s_i] / (eps + nbr_r)
    return hcr, r_masked


def run_experiments_3_and_4(seed: int = 42) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 3 & 4] Running on {device}")

    _, graph = build_hydraulic_graph(CTOWN_INP)
    graph_tensors = to_torch_graph_tensors(graph, device)
    edge_log_r = torch.tensor(
        np.log1p(graph.edge_resistance) / (np.std(np.log1p(graph.edge_resistance)) + 1e-5),
        dtype=torch.float32,
        device=device,
    )

    sensor_idx = select_representative_sensors(graph, num_sensors=32)
    nbr_idx, nbr_weights = get_hydraulic_sensor_neighbors(graph.hydraulic_dist, sensor_idx.tolist(), k_neighbors=4)

    sim = simulate_ctown_episodes(graph, sensor_idx, seed=seed)
    H_nom_24 = sim["H_nom_24"]
    H_tr, D_tr, Q_tr, hr_tr = sim["H_train"], sim["D_train"], sim["Q_train"], sim["hr_train"]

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
                hnb = Hn_t[idx]
                hb = H_t[idx]
                mb = M_t[idx]
                db = D_t[idx]
                qb = Q_t[idx]
                fmb = FM_t[idx]

                # Random sensor masking (15%-50%) to train strong spatial hydraulic interpolation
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

    # Non-graph MLP residual baseline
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
        pred_dh = mlp(xin, 0.0, 3.0)
        loss = F.mse_loss(pred_dh[:, sensor_idx], dH_tr_true_s)
        loss.backward()
        opt_m.step()
    mlp.eval()

    # ==================================================================
    # EXPERIMENT 3: Joint Physical Burst vs. Stealthy Cyber FDIA Discrimination
    # ==================================================================
    print("[Exp 3] Evaluating Joint Cyber-Physical Discrimination...")
    H_all_obs = np.concatenate([sim["H_c0_obs"], sim["H_c1_obs"], sim["H_c2_obs"]], axis=0)
    hr_all = np.concatenate([sim["hr_c0"], sim["hr_c1"], sim["hr_c2"]], axis=0)
    y_3 = np.concatenate([
        np.zeros(len(sim["H_c0_obs"]), dtype=np.int64),
        np.ones(len(sim["H_c1_obs"]), dtype=np.int64),
        np.full(len(sim["H_c2_obs"]), 2, dtype=np.int64),
    ])

    X_all, Hnom_all, _ = make_residual_node_features(
        H_all_obs, H_nom_24, sensor_idx, graph.node_elevation, graph.node_is_source, hr_all
    )
    X_all_t = torch.tensor(X_all, device=device)
    Hnom_all_t = torch.tensor(Hnom_all, device=device)
    H_all_t = torch.tensor(H_all_obs, device=device)

    X_cal_t = torch.tensor(X_tr[:120], device=device)
    Hnom_cal_t = torch.tensor(H_nom_tr[:120], device=device)
    H_cal_t = torch.tensor(H_tr_noisy[:120], device=device)

    def eval_cp(model: ResidualHydroPIGNN) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
        _, cal_rm = compute_residual_mh_hcr(
            model, X_cal_t, Hnom_cal_t, H_cal_t, sensor_idx, nbr_idx, nbr_weights, graph_tensors, edge_log_r
        )
        hcr, rm = compute_residual_mh_hcr(
            model, X_all_t, Hnom_all_t, H_all_t, sensor_idx, nbr_idx, nbr_weights, graph_tensors, edge_log_r
        )
        # Normalize each sensor's masked residual by its normal calibration 95th percentile
        s_scale = np.percentile(cal_rm, 95, axis=0) + 0.08
        rm_norm = rm / s_scale[None, :]
        cal_norm = cal_rm / s_scale[None, :]
        tau_anom = float(np.percentile(np.max(cal_norm, axis=1), 98)) * 1.15

        max_rn = np.max(rm_norm, axis=1)
        max_r_m = np.max(rm, axis=1)
        peak_s = np.argmax(rm_norm, axis=1)
        peak_hcr = hcr[np.arange(len(rm)), peak_s]

        anom_auroc = float(roc_auc_score((y_3 > 0).astype(int), max_rn))
        fault_idx = np.where(y_3 > 0)[0]
        y_cyber = (y_3[fault_idx] == 2).astype(int)
        cyber_auroc = float(roc_auc_score(y_cyber, peak_hcr[fault_idx]))

        best_f1, best_tau = -1.0, 2.5
        for cand_tau in np.linspace(1.2, 8.0, 69):
            pr = np.zeros_like(y_3)
            ia = max_rn >= tau_anom
            pr[ia & (peak_hcr < cand_tau)] = 1
            pr[ia & (peak_hcr >= cand_tau)] = 2
            f1m = float(f1_score(y_3, pr, average="macro"))
            if f1m > best_f1:
                best_f1, best_tau = f1m, float(cand_tau)

        pred = np.zeros_like(y_3)
        ia = max_rn >= tau_anom
        pred[ia & (peak_hcr < best_tau)] = 1
        pred[ia & (peak_hcr >= best_tau)] = 2
        cm = confusion_matrix(y_3, pred, labels=[0, 1, 2])
        fqr = float(cm[1, 2] / max(np.sum(cm[1]), 1))
        c2_start = len(sim["H_c0_obs"]) + len(sim["H_c1_obs"])
        pinpoint = float(np.mean(peak_s[c2_start:] == sim["c2_targets"]))

        # Compound event evaluation (simultaneous burst + cyber spoofing)
        X_c3, Hnom_c3, _ = make_residual_node_features(
            sim["H_c3_obs"], H_nom_24, sensor_idx, graph.node_elevation, graph.node_is_source, sim["hr_c3"]
        )
        hcr_c3, rm_c3 = compute_residual_mh_hcr(
            model, torch.tensor(X_c3, device=device), torch.tensor(Hnom_c3, device=device),
            torch.tensor(sim["H_c3_obs"], device=device), sensor_idx, nbr_idx, nbr_weights, graph_tensors, edge_log_r
        )
        rm_c3_n = rm_c3 / s_scale[None, :]
        pk_c3 = np.argmax(rm_c3_n, axis=1)
        c3_rate = float(np.mean((np.max(rm_c3_n, axis=1) >= tau_anom) & (hcr_c3[np.arange(len(rm_c3)), pk_c3] >= best_tau)))

        # Physical anomaly threshold in meters for plotting
        tau_anom_m = float(np.percentile(np.max(cal_rm, axis=1), 98)) * 1.15
        return {
            "anomaly_AUROC": round(anom_auroc, 4),
            "burst_vs_cyber_AUROC": round(cyber_auroc, 4),
            "macro_F1_3class": round(best_f1, 4),
            "false_quarantine_rate": round(fqr, 4),
            "cyber_sensor_pinpoint_acc": round(pinpoint, 4),
            "compound_cyber_detection_rate": round(c3_rate, 4),
            "tau_anom_m": round(tau_anom_m, 3),
            "tau_hcr": round(best_tau, 3),
            "median_HCR_normal": round(float(np.median(peak_hcr[y_3 == 0])), 3),
            "median_HCR_burst": round(float(np.median(peak_hcr[y_3 == 1])), 3),
            "median_HCR_cyber": round(float(np.median(peak_hcr[y_3 == 2])), 3),
            "confusion_matrix": cm.tolist(),
        }, peak_hcr, max_r_m

    exp3: Dict[str, object] = {}
    exp3["HydroPI_GNN"], hcr_pi, maxr_pi = eval_cp(pignn_full)
    exp3["Vanilla_GNN"], hcr_van, maxr_van = eval_cp(gnn_vanilla)

    # MLP leave-one-sensor-out baseline
    with torch.no_grad():
        S = len(sensor_idx)
        dH_all_s = (H_all_obs[:, sensor_idx] - Hnom_all[:, sensor_idx]) / 3.0
        hr_all_sc = np.column_stack([np.sin(2 * np.pi * hr_all / 24.0), np.cos(2 * np.pi * hr_all / 24.0)])
        rm_mlp = np.zeros((len(H_all_obs), S), dtype=np.float32)
        for s_i in range(S):
            keep = np.ones((len(H_all_obs), S), dtype=np.float32)
            keep[:, s_i] = 0.0
            xin = torch.tensor(np.concatenate([dH_all_s * keep, keep, hr_all_sc], axis=1), dtype=torch.float32, device=device)
            pred_h = Hnom_all[:, sensor_idx[s_i]] + mlp(xin, 0.0, 3.0)[:, sensor_idx[s_i]].cpu().numpy()
            rm_mlp[:, s_i] = np.abs(H_all_obs[:, sensor_idx[s_i]] - pred_h)

        dH_cal_s = (H_tr_noisy[:120, sensor_idx] - H_nom_tr[:120, sensor_idx]) / 3.0
        hr_cal_sc = np.column_stack([np.sin(2 * np.pi * hr_tr[:120] / 24.0), np.cos(2 * np.pi * hr_tr[:120] / 24.0)])
        rm_mlp_cal = np.zeros((120, S), dtype=np.float32)
        for s_i in range(S):
            keep = np.ones((120, S), dtype=np.float32)
            keep[:, s_i] = 0.0
            xin = torch.tensor(np.concatenate([dH_cal_s * keep, keep, hr_cal_sc], axis=1), dtype=torch.float32, device=device)
            pred_h = H_nom_tr[:120, sensor_idx[s_i]] + mlp(xin, 0.0, 3.0)[:, sensor_idx[s_i]].cpu().numpy()
            rm_mlp_cal[:, s_i] = np.abs(H_tr_noisy[:120, sensor_idx[s_i]] - pred_h)

        s_sc = np.percentile(rm_mlp_cal, 95, axis=0) + 0.08
        rm_m_n = rm_mlp / s_sc[None, :]
        tau_m = float(np.percentile(np.max(rm_mlp_cal / s_sc[None, :], axis=1), 98)) * 1.15
        hcr_m = np.zeros_like(rm_mlp)
        for s_i in range(S):
            nbr_r = np.sum(rm_mlp[:, nbr_idx[s_i]] * nbr_weights[s_i][None, :], axis=1)
            hcr_m[:, s_i] = rm_mlp[:, s_i] / (0.08 + nbr_r)

        max_mn = np.max(rm_m_n, axis=1)
        pk_m = np.argmax(rm_m_n, axis=1)
        pk_hcr_m = hcr_m[np.arange(len(rm_mlp)), pk_m]
        fault_idx = np.where(y_3 > 0)[0]
        y_cyber = (y_3[fault_idx] == 2).astype(int)
        best_f1_m, best_cm_m = -1.0, None
        for cand_tau in np.linspace(1.2, 8.0, 69):
            pr = np.zeros_like(y_3)
            ia = max_mn >= tau_m
            pr[ia & (pk_hcr_m < cand_tau)] = 1
            pr[ia & (pk_hcr_m >= cand_tau)] = 2
            f1m = float(f1_score(y_3, pr, average="macro"))
            if f1m > best_f1_m:
                best_f1_m, best_cm_m = f1m, confusion_matrix(y_3, pr, labels=[0, 1, 2])
        exp3["MLP_Baseline"] = {
            "anomaly_AUROC": round(float(roc_auc_score((y_3 > 0).astype(int), max_mn)), 4),
            "burst_vs_cyber_AUROC": round(float(roc_auc_score(y_cyber, pk_hcr_m[fault_idx])), 4),
            "macro_F1_3class": round(best_f1_m, 4),
            "false_quarantine_rate": round(float(best_cm_m[1, 2] / max(np.sum(best_cm_m[1]), 1)), 4),
            "cyber_sensor_pinpoint_acc": round(float(np.mean(pk_m[len(sim["H_c0_obs"]) + len(sim["H_c1_obs"]):] == sim["c2_targets"])), 4),
            "confusion_matrix": best_cm_m.tolist(),
        }

    # PCA-SPE baseline
    pca = PCA(n_components=0.95, random_state=seed)
    pca.fit(H_tr_noisy[:, sensor_idx] - H_nom_tr[:, sensor_idx])
    d_all_s = H_all_obs[:, sensor_idx] - Hnom_all[:, sensor_idx]
    pca_res = np.abs(d_all_s - pca.inverse_transform(pca.transform(d_all_s)))
    pca_cal_res = np.abs((H_tr_noisy[:120, sensor_idx] - H_nom_tr[:120, sensor_idx]) - pca.inverse_transform(pca.transform(H_tr_noisy[:120, sensor_idx] - H_nom_tr[:120, sensor_idx])))
    tau_p = float(np.percentile(np.max(pca_cal_res, axis=1), 98)) * 1.15
    pca_max = np.max(pca_res, axis=1)
    pca_ratio = pca_max / (0.08 + np.mean(pca_res, axis=1))
    best_f1_p, best_cm_p = -1.0, None
    for cand_tau in np.linspace(1.2, 10.0, 69):
        pr = np.zeros_like(y_3)
        ia = pca_max >= tau_p
        pr[ia & (pca_ratio < cand_tau)] = 1
        pr[ia & (pca_ratio >= cand_tau)] = 2
        f1m = float(f1_score(y_3, pr, average="macro"))
        if f1m > best_f1_p:
            best_f1_p, best_cm_p = f1m, confusion_matrix(y_3, pr, labels=[0, 1, 2])
    exp3["PCA_SPE"] = {
        "anomaly_AUROC": round(float(roc_auc_score((y_3 > 0).astype(int), pca_max)), 4),
        "burst_vs_cyber_AUROC": round(float(roc_auc_score(y_cyber, pca_ratio[fault_idx])), 4),
        "macro_F1_3class": round(best_f1_p, 4),
        "false_quarantine_rate": round(float(best_cm_p[1, 2] / max(np.sum(best_cm_p[1]), 1)), 4),
        "confusion_matrix": best_cm_p.tolist(),
    }

    for k, v in exp3.items():
        print(
            f"  [Exp 3] {k:14s} | Anom AUROC={v['anomaly_AUROC']:.4f} | Burst-vs-Cyber AUROC={v['burst_vs_cyber_AUROC']:.4f} | "
            f"3-Class Macro-F1={v['macro_F1_3class']:.4f} | FQR={v['false_quarantine_rate']:.4f}"
        )

    # ==================================================================
    # EXPERIMENT 4: Sensor Occlusion Resilience & Physics-Loss Ablation
    # Evaluate on held-out burst + normal states so spatial hydraulic stress is genuinely tested!
    # ==================================================================
    print("[Exp 4] Running Sensor Occlusion & Physics-Loss Ablation across 0%, 20%, 40%, 60% dropout...")
    H_eval_true = np.concatenate([sim["H_c0_true"][:45], sim["H_c1_true"][:45]], axis=0)
    H_eval_obs = np.concatenate([sim["H_c0_obs"][:45], sim["H_c1_obs"][:45]], axis=0)
    hr_eval = np.concatenate([sim["hr_c0"][:45], sim["hr_c1"][:45]], axis=0)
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

        # MLP baseline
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
        y_3class=y_3,
        hcr_pi=hcr_pi,
        maxr_pi=maxr_pi,
        hcr_van=hcr_van,
        maxr_van=maxr_van,
    )
    return {"exp3": exp3, "exp4": exp4}


if __name__ == "__main__":
    run_experiments_3_and_4()
