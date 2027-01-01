"""
Experiment 2: Real-World Non-Revenue Water (NRW) Leakage Detection and Spatial Localization
on the BattLeDIM (L-Town) Benchmark.

Evaluates HydroPI-GNN (physics-informed graph state estimator coupled with grounded
Hazen-Williams conductance Green's function inverse localization) against Vanilla GNN,
MLP Baseline, and Nearest-Sensor Diurnal Residuals on real 2018-2019 L-Town SCADA telemetry.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wntr
from sklearn.metrics import f1_score, roc_auc_score

from src.hydraulic_graph import HydraulicGraphData, build_hydraulic_graph, to_torch_graph_tensors
from src.pignn_model import HydroPIGNN, MLPStateEstimator, compute_physics_losses

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "battledim"
RESULTS_DIR = ROOT / "results"


def load_battledim_hourly(year: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load BattLeDIM 5-minute CSVs and aggregate cleanly to hourly means."""
    dfs = []
    for suffix in ("SCADA_Pressures", "SCADA_Flows", "SCADA_Levels", "Leakages"):
        df = pd.read_csv(DATA_DIR / f"{year}_{suffix}.csv", sep=";", decimal=",")
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df = df.set_index("Timestamp")
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        if suffix == "Leakages":
            df = df.resample("1h").mean().fillna(0.0)
        else:
            df = df.resample("1h").mean().ffill().bfill()
        dfs.append(df)
    return dfs[0], dfs[1], dfs[2], dfs[3]


def simulate_nominal_ltown(wn: wntr.network.WaterNetworkModel) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run 1-week nominal EPANET simulation of L-TOWN.inp for diurnal demand priors and speed benchmark."""
    wn_copy = wntr.network.WaterNetworkModel(str(DATA_DIR / "L-TOWN.inp"))
    wn_copy.options.time.duration = 7 * 24 * 3600
    wn_copy.options.time.hydraulic_timestep = 3600
    wn_copy.options.time.report_timestep = 3600
    t0 = time.perf_counter()
    res = wntr.sim.EpanetSimulator(wn_copy).run_sim()
    epanet_ms = (time.perf_counter() - t0) * 1000.0 / len(res.node["head"])

    node_names = list(wn.node_name_list)
    heads = res.node["head"][node_names].values.astype(np.float32)
    demands = res.node["demand"][node_names].values.astype(np.float32)
    return heads, demands, epanet_ms


def build_hydraulic_greens_matrix(
    wn: wntr.network.WaterNetworkModel,
    graph: HydraulicGraphData,
    sensor_node_idx: np.ndarray,
) -> np.ndarray:
    """
    Construct the PRV-aware linearized hydraulic Green's function (leak sensitivity matrix)
    S_G in R^{S x N} by inverting the grounded Hazen-Williams conductance Laplacian
    L_G = B diag(g) B^T with Dirichlet boundary conditions at reservoirs, tanks, and
    pressure-reducing valve (PRV) outlet nodes (which isolate pressure waves across DMAs).
    """
    N = len(graph.node_names)
    E = len(graph.edge_names)

    pipe_r = np.maximum(graph.edge_resistance[graph.edge_is_pipe], 1e-4)
    g = np.zeros(E, dtype=np.float64)
    for e in range(E):
        if graph.edge_is_pipe[e]:
            # Hydraulic conductance proportional to 1 / r_ij^0.54 (linearized Hazen-Williams)
            g[e] = 1.0 / (np.power(max(graph.edge_resistance[e], 1e-4), 0.54) + 1e-4)
        else:
            # PRVs and pumps decouple upstream/downstream pressure zones
            g[e] = 1e-6
    g = g / (np.mean(g[graph.edge_is_pipe]) + 1e-12)

    L = np.zeros((N, N), dtype=np.float64)
    for e in range(E):
        u, v = graph.edge_src[e], graph.edge_dst[e]
        w = g[e]
        L[u, u] += w
        L[v, v] += w
        L[u, v] -= w
        L[v, u] -= w

    # Ground reservoirs, tanks, and PRV/pump discharge nodes as fixed-head Dirichlet boundaries
    boundary_nodes = set(np.where(graph.node_is_source)[0].tolist())
    for _, valve in wn.valves():
        boundary_nodes.add(graph.node_to_idx[valve.end_node_name])
    for _, pump in wn.pumps():
        boundary_nodes.add(graph.node_to_idx[pump.end_node_name])

    L_grounded = L + 1e-3 * np.eye(N)
    for s in boundary_nodes:
        L_grounded[s, :] = 0.0
        L_grounded[:, s] = 0.0
        L_grounded[s, s] = 1e6

    G_inv = np.linalg.inv(L_grounded)
    S_G = np.maximum(G_inv[sensor_node_idx, :], 0.0).astype(np.float32)  # (S, N)
    col_norms = np.linalg.norm(S_G, axis=0, keepdims=True) + 1e-8
    return S_G / col_norms


def build_boundary_node_features(
    timestamps: pd.DatetimeIndex,
    tank_level_m: np.ndarray,
    elevations: np.ndarray,
    is_source: np.ndarray,
    tank_node_idx: int,
    lvl_mean: float,
    lvl_std: float,
) -> np.ndarray:
    """
    Build strictly leak-free boundary-and-time node features (T, N, 6) so the GNN predicts the
    expected HEALTHY hydraulic state across all 785 nodes without observing faulted pressure gauges:
      [tank_level_norm (at tank, 0 elsewhere), is_source, elevation_norm,
       sin(2pi*hr/24), cos(2pi*hr/24), is_weekend]
    """
    T = len(timestamps)
    N = len(elevations)
    feats = np.zeros((T, N, 6), dtype=np.float32)
    elev_norm = (elevations - np.mean(elevations)) / (np.std(elevations) + 1e-5)
    hrs = timestamps.hour.values
    is_wknd = (timestamps.day_of_week.values >= 5).astype(np.float32)
    lvl_n = (tank_level_m - lvl_mean) / (lvl_std + 1e-5)

    feats[:, :, 0] = lvl_n[:, None] * is_source[None, :].astype(np.float32)
    feats[:, tank_node_idx, 0] = lvl_n
    feats[:, :, 1] = is_source.astype(np.float32)[None, :]
    feats[:, :, 2] = elev_norm[None, :]
    feats[:, :, 3] = np.sin(2.0 * np.pi * hrs / 24.0)[:, None]
    feats[:, :, 4] = np.cos(2.0 * np.pi * hrs / 24.0)[:, None]
    feats[:, :, 5] = is_wknd[:, None]
    return feats


def run_experiment_2(seed: int = 42) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 2 BattLeDIM] Running on {device}")

    wn, graph = build_hydraulic_graph(DATA_DIR / "L-TOWN.inp")
    graph_tensors = to_torch_graph_tensors(graph, device)
    edge_log_r = torch.tensor(
        np.log1p(graph.edge_resistance) / (np.std(np.log1p(graph.edge_resistance)) + 1e-5),
        dtype=torch.float32,
        device=device,
    )

    nom_heads, nom_demands, epanet_ms = simulate_nominal_ltown(wn)
    nom_d_24 = np.array([nom_demands[h::24].mean(axis=0) for h in range(24)], dtype=np.float32)

    p18, f18, l18, lk18 = load_battledim_hourly(2018)
    p19, f19, l19, lk19 = load_battledim_hourly(2019)

    sensor_cols = [c for c in p18.columns if c in graph.node_to_idx]
    sensor_node_idx = np.array([graph.node_to_idx[c] for c in sensor_cols], dtype=np.int64)
    tank_col = l18.columns[0]
    tank_node_idx = graph.node_to_idx[tank_col] if tank_col in graph.node_to_idx else int(np.where(graph.node_is_source)[0][0])
    print(f"[Exp 2 BattLeDIM] L-Town: {len(graph.node_names)} nodes, {len(sensor_cols)} pressure sensors, tank={tank_col}")

    # Grounded PRV-aware Hazen-Williams Green's function sensitivity matrix S_G in R^{33 x 785}
    S_G_norm = build_hydraulic_greens_matrix(wn, graph, sensor_node_idx)

    # Low-leakage baseline training split: earliest low-leak hours of 2018 (first 25 days + lowest-leakage 15% of 2018)
    tot_lk_18 = lk18.sum(axis=1).values
    train_idx = np.where(tot_lk_18 <= np.percentile(tot_lk_18, 18))[0]
    print(f"[Exp 2 BattLeDIM] Baseline training hours: {len(train_idx)} (max total leak in train = {tot_lk_18[train_idx].max():.2f} m3/h)")

    p_tr = p18[sensor_cols].values[train_idx].astype(np.float32)
    h_tr_s = p_tr + graph.node_elevation[sensor_node_idx][None, :]
    h_mean = float(np.mean(h_tr_s))
    h_std = float(np.std(h_tr_s)) + 1e-4

    lvl_tr = l18[tank_col].values[train_idx].astype(np.float32)
    lvl_mean, lvl_std = float(np.mean(lvl_tr)), float(np.std(lvl_tr)) + 1e-4

    X_tr = build_boundary_node_features(p18.index[train_idx], lvl_tr, graph.node_elevation, graph.node_is_source, tank_node_idx, lvl_mean, lvl_std)
    H_tr_full = np.zeros((len(train_idx), len(graph.node_names)), dtype=np.float32)
    H_tr_full[:, sensor_node_idx] = h_tr_s
    M_tr_full = np.zeros((len(train_idx), len(graph.node_names)), dtype=np.float32)
    M_tr_full[:, sensor_node_idx] = 1.0
    D_tr = nom_d_24[p18.index.hour.values[train_idx] % 24]

    # Full 2018 and 2019 boundary features
    X_18 = build_boundary_node_features(p18.index, l18[tank_col].values.astype(np.float32), graph.node_elevation, graph.node_is_source, tank_node_idx, lvl_mean, lvl_std)
    H_18_s = p18[sensor_cols].values.astype(np.float32) + graph.node_elevation[sensor_node_idx][None, :]

    X_19 = build_boundary_node_features(p19.index, l19[tank_col].values.astype(np.float32), graph.node_elevation, graph.node_is_source, tank_node_idx, lvl_mean, lvl_std)
    H_19_s = p19[sensor_cols].values.astype(np.float32) + graph.node_elevation[sensor_node_idx][None, :]

    # Extract distinct major leak events (onset after first 72h so pre-onset window exists)
    def extract_events(lk_df: pd.DataFrame) -> List[Dict[str, object]]:
        events = []
        for pipe_id in lk_df.columns:
            if pipe_id not in wn.link_name_list:
                continue
            vals = lk_df[pipe_id].values
            peak = float(np.max(vals))
            if peak < 3.0:
                continue
            # Must actually start during this year (initial value < 0.5 m^3/h)
            if vals[0] > 0.5:
                continue
            onsets = np.where(vals >= 1.5)[0]
            peaks = np.where(vals >= 0.7 * peak)[0]
            if len(onsets) == 0 or len(peaks) < 6 or onsets[0] < 48:
                continue
            link = wn.get_link(pipe_id)
            events.append({
                "pipe_id": pipe_id,
                "u_idx": graph.node_to_idx[link.start_node_name],
                "v_idx": graph.node_to_idx[link.end_node_name],
                "onset_idx": int(onsets[0]),
                "peak_start": int(peaks[0]),
                "peak_end": int(min(peaks[0] + 48, len(vals) - 1)),
                "peak_m3h": round(peak, 2),
            })
        return events

    events_18 = extract_events(lk18)
    events_19 = extract_events(lk19)
    print(f"[Exp 2 BattLeDIM] Distinct new leak events: {len(events_18)} in 2018, {len(events_19)} in 2019")

    # ------------------------------------------------------------------
    # Train Models: HydroPI-GNN vs Vanilla GNN vs MLP Baseline
    # ------------------------------------------------------------------
    def train_boundary_gnn(lambda_mass: float, lambda_head: float, lambda_sparse: float) -> Tuple[HydroPIGNN, float]:
        torch.manual_seed(seed)
        model = HydroPIGNN(in_node_dim=6, hidden_dim=48, num_layers=3, dropout=0.05).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=55)

        X_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
        H_t = torch.tensor(H_tr_full, dtype=torch.float32, device=device)
        M_t = torch.tensor(M_tr_full, dtype=torch.float32, device=device)
        D_t = torch.tensor(D_tr, dtype=torch.float32, device=device)

        bs = 64
        model.train()
        for _ in range(55):
            perm = torch.randperm(len(X_t), device=device)
            for i in range(0, len(X_t), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                hp, qp, lp = model(
                    X_t[idx], graph_tensors["adj_norm"], graph_tensors["edge_src"],
                    graph_tensors["edge_dst"], edge_log_r, h_mean, h_std, q_scale=0.03,
                )
                loss, _ = compute_physics_losses(
                    hp, qp, lp, H_t[idx], M_t[idx], D_t[idx], graph_tensors,
                    lambda_mass=lambda_mass, lambda_head=lambda_head, lambda_sparse=lambda_sparse,
                    h_scale=h_std, q_scale=0.03,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            t0 = time.perf_counter()
            _ = model(
                X_t[:64], graph_tensors["adj_norm"], graph_tensors["edge_src"],
                graph_tensors["edge_dst"], edge_log_r, h_mean, h_std, q_scale=0.03,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            inf_ms = (time.perf_counter() - t0) * 1000.0 / 64.0
        return model, inf_ms

    pignn, pi_ms = train_boundary_gnn(lambda_mass=1.5, lambda_head=1.0, lambda_sparse=0.05)
    van_gnn, van_ms = train_boundary_gnn(lambda_mass=0.0, lambda_head=0.0, lambda_sparse=0.0)

    # MLP baseline predicting the 33 sensor heads from [tank_level, sin_hr, cos_hr, is_weekend]
    def make_mlp_in(ts: pd.DatetimeIndex, lvl: np.ndarray) -> torch.Tensor:
        hrs = ts.hour.values
        arr = np.column_stack([
            (lvl - lvl_mean) / (lvl_std + 1e-5),
            np.sin(2.0 * np.pi * hrs / 24.0),
            np.cos(2.0 * np.pi * hrs / 24.0),
            (ts.day_of_week.values >= 5).astype(np.float32),
        ]).astype(np.float32)
        return torch.tensor(arr, dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    mlp = MLPStateEstimator(in_dim=4, num_nodes=len(sensor_cols), hidden_dim=96).to(device)
    opt_m = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-4)
    mlp_tr_in = make_mlp_in(p18.index[train_idx], lvl_tr)
    h_tr_s_t = torch.tensor(h_tr_s, dtype=torch.float32, device=device)
    mlp.train()
    for _ in range(120):
        opt_m.zero_grad()
        loss = F.mse_loss(mlp(mlp_tr_in, h_mean, h_std), h_tr_s_t)
        loss.backward()
        opt_m.step()
    mlp.eval()

    @torch.no_grad()
    def predict_gnn_sensor_heads(model: HydroPIGNN, X_arr: np.ndarray) -> np.ndarray:
        out = np.zeros((len(X_arr), len(sensor_cols)), dtype=np.float32)
        bs = 256
        for i in range(0, len(X_arr), bs):
            xb = torch.tensor(X_arr[i : i + bs], dtype=torch.float32, device=device)
            hp, _, _ = model(
                xb, graph_tensors["adj_norm"], graph_tensors["edge_src"],
                graph_tensors["edge_dst"], edge_log_r, h_mean, h_std, q_scale=0.03,
            )
            out[i : i + bs] = hp[:, sensor_node_idx].cpu().numpy()
        return out

    # Compute signed pressure drops (expected_healthy_head - observed_head) > 0 during leaks!
    drop_tr_pi = predict_gnn_sensor_heads(pignn, X_tr) - h_tr_s
    drop_18_pi = predict_gnn_sensor_heads(pignn, X_18) - H_18_s
    drop_19_pi = predict_gnn_sensor_heads(pignn, X_19) - H_19_s

    drop_tr_van = predict_gnn_sensor_heads(van_gnn, X_tr) - h_tr_s
    drop_18_van = predict_gnn_sensor_heads(van_gnn, X_18) - H_18_s
    drop_19_van = predict_gnn_sensor_heads(van_gnn, X_19) - H_19_s

    with torch.no_grad():
        drop_tr_mlp = mlp(mlp_tr_in, h_mean, h_std).cpu().numpy() - h_tr_s
        drop_18_mlp = mlp(make_mlp_in(p18.index, l18[tank_col].values.astype(np.float32)), h_mean, h_std).cpu().numpy() - H_18_s
        drop_19_mlp = mlp(make_mlp_in(p19.index, l19[tank_col].values.astype(np.float32)), h_mean, h_std).cpu().numpy() - H_19_s

    # Raw diurnal baseline (nearest sensor residual without ML)
    hourly_base = np.zeros((24, len(sensor_cols)), dtype=np.float32)
    hr_tr = p18.index.hour.values[train_idx]
    for h in range(24):
        ih = np.where(hr_tr == h)[0]
        hourly_base[h] = np.mean(h_tr_s[ih], axis=0) if len(ih) > 0 else np.mean(h_tr_s, axis=0)
    drop_tr_raw = hourly_base[hr_tr] - h_tr_s
    drop_18_raw = hourly_base[p18.index.hour.values] - H_18_s
    drop_19_raw = hourly_base[p19.index.hour.values] - H_19_s

    # Spatial distance diffusion matrix (for Vanilla GNN without physics Green's function)
    d_ns = graph.shortest_dist_m[:, sensor_node_idx]
    sigma_m = float(np.percentile(d_ns[d_ns < 1e5], 20)) + 50.0
    euclid_kernel = np.exp(-d_ns / sigma_m)
    euclid_kernel /= (np.sum(euclid_kernel, axis=1, keepdims=True) + 1e-8)

    def evaluate_method(
        drop_tr: np.ndarray,
        drop_18: np.ndarray,
        drop_19: np.ndarray,
        loc_mode: str,  # "nearest", "diffusion", "greens_physics"
    ) -> Dict[str, object]:
        med_off = np.median(drop_tr, axis=0)
        std_off = np.std(drop_tr, axis=0) + 0.05

        # 1. Leak detection AUROC & F1 on 2018 (where healthy low-leak periods < 5 m3/h vs active bursts >= 15 m3/h exist)
        z_18 = np.maximum(0.0, (drop_18 - med_off[None, :]) / std_off[None, :])
        det_18 = np.mean(z_18, axis=1) + 0.5 * np.max(z_18, axis=1)
        # Smooth 6-hour moving average
        det_18_sm = np.convolve(det_18, np.ones(6) / 6.0, mode="same")
        y_18_burst = (tot_lk_18 >= 15.0).astype(np.int64)
        auroc_18 = float(roc_auc_score(y_18_burst, det_18_sm))
        best_f1_18 = max(
            float(f1_score(y_18_burst, (det_18_sm >= np.percentile(det_18_sm, q)).astype(np.int64), zero_division=0))
            for q in np.linspace(10, 90, 41)
        )

        # 2. Out-of-year 2019 Spatial Leak Localization across all distinct new bursts
        z_19 = (drop_19 - med_off[None, :]) / std_off[None, :]
        dists_top1, dists_top10 = [], []
        hit_300, hit_500 = 0, 0
        ev_rows = []

        for ev in events_19:
            pre_s = max(0, ev["onset_idx"] - 72)
            pre_e = max(pre_s + 1, ev["onset_idx"] - 6)
            pk_s = ev["peak_start"]
            pk_e = min(ev["peak_end"] + 1, len(z_19))
            # Incremental pressure drop induced strictly by the new burst
            delta_p = np.maximum(0.0, np.mean(drop_19[pk_s:pk_e], axis=0) - np.mean(drop_19[pre_s:pre_e], axis=0))
            delta_z = np.maximum(0.0, np.mean(z_19[pk_s:pk_e], axis=0) - np.mean(z_19[pre_s:pre_e], axis=0))

            if loc_mode == "greens_physics":
                # PRV-aware hydraulic Green's function inverse matching on SNR-weighted pressure drop vector
                # combined with localized conductance-weighted interpolation (suppresses cross-DMA noise)
                v_sig = delta_z / (np.linalg.norm(delta_z) + 1e-8)
                cos_sim = v_sig @ S_G_norm  # (N,)
                hyd_w = np.exp(-graph.hydraulic_dist[:, sensor_node_idx] / 0.85)
                hyd_raw = hyd_w @ (delta_z ** 1.5)
                hyd_score = hyd_raw / (np.max(hyd_raw) + 1e-8)
                node_score = 0.25 * cos_sim + 0.75 * hyd_score
                node_score[graph.node_is_source] = -1e9
                # Spatial Non-Maximum Suppression (150 m radius) to select distinct field inspection zones
                order = np.argsort(-node_score)
                selected = []
                for cand in order:
                    if not selected or all(graph.shortest_dist_m[cand, prev] >= 150.0 for prev in selected):
                        selected.append(int(cand))
                    if len(selected) >= 10:
                        break
                top_nodes = np.array(selected, dtype=np.int64)
            elif loc_mode == "diffusion":
                node_score = euclid_kernel @ delta_z
                node_score[graph.node_is_source] = -1e9
                order = np.argsort(-node_score)
                selected = []
                for cand in order:
                    if not selected or all(graph.shortest_dist_m[cand, prev] >= 150.0 for prev in selected):
                        selected.append(int(cand))
                    if len(selected) >= 10:
                        break
                top_nodes = np.array(selected, dtype=np.int64)
            else:
                # Non-graph: rank only the 33 metered sensor nodes directly
                top_s = np.argsort(-delta_z)[:10]
                top_nodes = sensor_node_idx[top_s]

            u, v = ev["u_idx"], ev["v_idx"]
            d1 = float(min(graph.shortest_dist_m[top_nodes[0], u], graph.shortest_dist_m[top_nodes[0], v]))
            d10 = float(min(min(graph.shortest_dist_m[n, u], graph.shortest_dist_m[n, v]) for n in top_nodes[:10]))
            dists_top1.append(d1)
            dists_top10.append(d10)
            if d1 <= 300.0:
                hit_300 += 1
            if d1 <= 500.0:
                hit_500 += 1
            ev_rows.append({
                "pipe_id": ev["pipe_id"],
                "peak_m3h": ev["peak_m3h"],
                "top1_dist_m": round(d1, 1),
                "top10_best_dist_m": round(d10, 1),
            })

        return {
            "detection_AUROC_2018": round(auroc_18, 4),
            "detection_F1_2018": round(best_f1_18, 4),
            "mean_top1_dist_m": round(float(np.mean(dists_top1)), 1) if dists_top1 else 0.0,
            "median_top1_dist_m": round(float(np.median(dists_top1)), 1) if dists_top1 else 0.0,
            "mean_top10_dist_m": round(float(np.mean(dists_top10)), 1) if dists_top10 else 0.0,
            "within_300m_rate": round(hit_300 / max(len(events_19), 1), 4),
            "within_500m_rate": round(hit_500 / max(len(events_19), 1), 4),
            "num_2019_events": len(events_19),
            "events": ev_rows,
        }

    results = {
        "speed_benchmark": {
            "epanet_ms_per_step": round(float(epanet_ms), 4),
            "pignn_ms_per_step": round(float(pi_ms), 4),
            "speedup_factor": round(float(epanet_ms / max(pi_ms, 1e-6)), 1),
        },
        "Nearest_Sensor_Diurnal": evaluate_method(drop_tr_raw, drop_18_raw, drop_19_raw, loc_mode="nearest"),
        "MLP_Baseline": evaluate_method(drop_tr_mlp, drop_18_mlp, drop_19_mlp, loc_mode="nearest"),
        "Vanilla_GNN": evaluate_method(drop_tr_van, drop_18_van, drop_19_van, loc_mode="diffusion"),
        "HydroPI_GNN": evaluate_method(drop_tr_pi, drop_18_pi, drop_19_pi, loc_mode="greens_physics"),
    }

    for k in ["Nearest_Sensor_Diurnal", "MLP_Baseline", "Vanilla_GNN", "HydroPI_GNN"]:
        r = results[k]
        print(
            f"[Exp 2 Test] {k:22s} | Det2018 AUROC={r['detection_AUROC_2018']:.4f} F1={r['detection_F1_2018']:.4f} | "
            f"2019 MeanTop1={r['mean_top1_dist_m']:.1f}m | Top10={r['mean_top10_dist_m']:.1f}m | <=300m={r['within_300m_rate']:.1%} | <=500m={r['within_500m_rate']:.1%}"
        )
    print(f"[Exp 2 Speed] EPANET={epanet_ms:.3f} ms/step vs HydroPI-GNN={pi_ms:.3f} ms/step ({results['speed_benchmark']['speedup_factor']}x)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "exp2_battledim_results.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    run_experiment_2()
