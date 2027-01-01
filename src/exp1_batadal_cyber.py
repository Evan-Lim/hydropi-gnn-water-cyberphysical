"""
Experiment 1: Real-World Cyber-Physical Attack Detection on BATADAL (C-Town).

Trains purely on normal operation (BATADAL_dataset03.csv), calibrates detection
thresholds strictly on validation set BATADAL_dataset04.csv (Attacks 1-7), and
evaluates zero-leakage on held-out BATADAL_test_dataset.csv (Attacks 8-14) using
official BATADAL metrics (S_TTD, S_CLF, composite S, F1, Precision, Recall, AUROC).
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
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.hydraulic_graph import build_hydraulic_graph
from src.pignn_model import ConductanceGraphBlock, TabularAutoencoder

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "batadal"
RESULTS_DIR = ROOT / "results"

# Official BATADAL Training Dataset 2 (Attacks 1-7) and Test Dataset (Attacks 8-14)
VAL_ATTACKS = [
    ("13/09/16 23", "16/09/16 00"),
    ("26/09/16 11", "27/09/16 10"),
    ("09/10/16 09", "11/10/16 20"),
    ("29/10/16 19", "02/11/16 16"),
    ("26/11/16 17", "29/11/16 04"),
    ("06/12/16 07", "10/12/16 04"),
    ("14/12/16 15", "19/12/16 04"),
]

TEST_ATTACKS = [
    ("16/01/17 09", "19/01/17 06"),
    ("30/01/17 08", "02/02/17 00"),
    ("09/02/17 03", "10/02/17 09"),
    ("12/02/17 01", "13/02/17 07"),
    ("24/02/17 05", "28/02/17 08"),
    ("10/03/17 14", "13/03/17 21"),
    ("25/03/17 20", "27/03/17 01"),
]

TANK_COLS = ["L_T1", "L_T2", "L_T3", "L_T4", "L_T5", "L_T6", "L_T7"]
PUMP_FLOW_COLS = [f"F_PU{i}" for i in range(1, 12)]
PUMP_STAT_COLS = [f"S_PU{i}" for i in range(1, 12)]

SCADA_TO_CTOWN_NODE = {
    "L_T1": "T1", "L_T2": "T2", "L_T3": "T3", "L_T4": "T4",
    "L_T5": "T5", "L_T6": "T6", "L_T7": "T7",
    "F_PU1": "J280", "S_PU1": "J280", "F_PU2": "J280", "S_PU2": "J280",
    "F_PU3": "J280", "S_PU3": "J280",
    "F_PU4": "J300", "S_PU4": "J300", "F_PU5": "J300", "S_PU5": "J300",
    "F_PU6": "J289", "S_PU6": "J289", "F_PU7": "J289", "S_PU7": "J289",
    "F_PU8": "J302", "S_PU8": "J302", "F_PU9": "J302", "S_PU9": "J302",
    "F_PU10": "J307", "S_PU10": "J307", "F_PU11": "J307", "S_PU11": "J307",
    "F_V2": "J14", "S_V2": "J14",
    "P_J280": "J280", "P_J269": "J269", "P_J300": "J300", "P_J256": "J256",
    "P_J289": "J289", "P_J415": "J415", "P_J302": "J302", "P_J306": "J306",
    "P_J307": "J307", "P_J317": "J317", "P_J14": "J14", "P_J422": "J422",
}

PUMP_STATIONS = [
    ("P_J280", "P_J269", ["F_PU1", "F_PU2", "F_PU3"], ["S_PU1", "S_PU2", "S_PU3"]),
    ("P_J300", "P_J256", ["F_PU4", "F_PU5"], ["S_PU4", "S_PU5"]),
    ("P_J289", "P_J415", ["F_PU6", "F_PU7"], ["S_PU6", "S_PU7"]),
    ("P_J302", "P_J306", ["F_PU8", "F_PU9"], ["S_PU8", "S_PU9"]),
    ("P_J307", "P_J317", ["F_PU10", "F_PU11"], ["S_PU10", "S_PU11"]),
]


def load_batadal_split(csv_path: Path, attack_intervals: List[Tuple[str, str]] | None = None):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    dt = pd.to_datetime(df["DATETIME"].str.strip(), format="%d/%m/%y %H")
    feature_cols = [c for c in df.columns if c not in ("DATETIME", "ATT_FLAG")]
    X = df[feature_cols].astype(np.float32).values

    y = np.zeros(len(df), dtype=np.int64)
    event_ranges: List[Tuple[int, int]] = []
    if attack_intervals:
        for start_s, end_s in attack_intervals:
            t0 = pd.to_datetime(start_s, format="%d/%m/%y %H")
            t1 = pd.to_datetime(end_s, format="%d/%m/%y %H")
            mask = (dt >= t0) & (dt <= t1)
            idxs = np.where(mask)[0]
            if len(idxs) > 0:
                y[idxs] = 1
                event_ranges.append((int(idxs[0]), int(idxs[-1])))
    return X, y, feature_cols, dt, event_ranges


def build_scada_hydraulic_adjacency(feature_cols: List[str], inp_path: Path) -> np.ndarray:
    """Construct conductance-weighted adjacency among the 43 SCADA channels from CTOWN.INP."""
    _, graph = build_hydraulic_graph(inp_path)
    M = len(feature_cols)
    adj = np.eye(M, dtype=np.float32)
    node_ids = [graph.node_to_idx[SCADA_TO_CTOWN_NODE[c]] for c in feature_cols]

    dists = np.zeros((M, M), dtype=np.float32)
    for i in range(M):
        for j in range(M):
            dists[i, j] = graph.hydraulic_dist[node_ids[i], node_ids[j]]

    finite_vals = dists[(dists > 0) & (dists < 1e5)]
    sigma = float(np.median(finite_vals)) if len(finite_vals) > 0 else 5.0

    for i in range(M):
        for j in range(M):
            if i == j:
                continue
            d = dists[i, j]
            if d < 1e5:
                w = float(np.exp(-d / max(sigma, 1e-3)))
                if w > 0.15:
                    adj[i, j] = w

    deg = np.sum(adj, axis=1)
    deg_inv_sqrt = np.power(np.maximum(deg, 1e-8), -0.5)
    return (deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]).astype(np.float32)


class HydraulicGraphAutoencoder(nn.Module):
    """
    Contemporaneous Conductance-Weighted Graph Autoencoder (HydroPI-GNN for SCADA).
    Avoids false alarms on discrete PLC pump switching by reconstructing current SCADA states
    (plus 1-step lag delta) through a low-rank hydraulic-graph bottleneck.
    """

    def __init__(self, num_sensors: int, in_node_feats: int = 3, hidden_dim: int = 24, latent_dim: int = 12) -> None:
        super().__init__()
        self.num_sensors = num_sensors
        self.node_embed = nn.Parameter(torch.randn(1, num_sensors, 8) * 0.05)
        self.enc_in = nn.Sequential(
            nn.Linear(in_node_feats + 8, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.enc_gnn1 = ConductanceGraphBlock(hidden_dim, dropout=0.05)
        self.enc_gnn2 = ConductanceGraphBlock(hidden_dim, dropout=0.05)
        self.to_latent = nn.Sequential(
            nn.Linear(num_sensors * hidden_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
        )
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, num_sensors * hidden_dim),
        )
        self.dec_gnn = ConductanceGraphBlock(hidden_dim, dropout=0.05)
        self.out_head = nn.Linear(hidden_dim, 1)

    def forward(self, x_node: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        # x_node: (B, M, F)
        B, M, _ = x_node.shape
        emb = self.node_embed.expand(B, -1, -1)
        h = self.enc_in(torch.cat([x_node, emb], dim=-1))
        h = self.enc_gnn1(h, adj_norm)
        h = self.enc_gnn2(h, adj_norm)
        z = self.to_latent(h.reshape(B, -1))
        h_dec = self.from_latent(z).reshape(B, M, -1)
        h_dec = self.dec_gnn(h_dec, adj_norm)
        return self.out_head(h_dec).squeeze(-1)


def compute_batadal_physics_residuals(
    x_raw: np.ndarray,
    x_prev_raw: np.ndarray,
    col_to_idx: Dict[str, int],
    calib_models: Dict[str, np.ndarray] | None = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Compute physically grounded hydraulic invariant residuals directly from C-Town SCADA:
      1. Pump/valve status-flow coupling (exact physical law: off pump -> zero flow)
      2. Pump-station head-flow characteristic curve (P_disch - P_suct vs Q and active pumps)
      3. Valve V2 hydraulic head-drop relation (P_J14 - P_J422 vs F_V2 and S_V2)
      4. Tank mass-balance continuity (dL_k/dt vs adjacent pump/valve flows)
    """
    N = x_raw.shape[0]
    fit_mode = calib_models is None
    if fit_mode:
        calib_models = {}

    res_channels = []

    for f_col, s_col in list(zip(PUMP_FLOW_COLS, PUMP_STAT_COLS)) + [("F_V2", "S_V2")]:
        f_val = x_raw[:, col_to_idx[f_col]]
        s_val = x_raw[:, col_to_idx[s_col]]
        if fit_mode:
            on_mask = s_val > 0.5
            med_on = float(np.median(f_val[on_mask])) if np.any(on_mask) else 1.0
            calib_models[f"pf_{f_col}"] = np.array([max(med_on, 1.0)], dtype=np.float32)
        scale = float(calib_models[f"pf_{f_col}"][0])
        off_viol = (1.0 - np.clip(s_val, 0.0, 1.0)) * np.abs(f_val) / scale
        on_zero = np.clip(s_val, 0.0, 1.0) * np.maximum(0.0, 0.12 * scale - f_val) / scale
        res_channels.append(off_viol + on_zero)

    for p_in_c, p_out_c, f_cols, s_cols in PUMP_STATIONS:
        dp = x_raw[:, col_to_idx[p_out_c]] - x_raw[:, col_to_idx[p_in_c]]
        q_tot = np.sum([x_raw[:, col_to_idx[c]] for c in f_cols], axis=0)
        n_on = np.sum([x_raw[:, col_to_idx[c]] for c in s_cols], axis=0)
        phi = np.column_stack([np.ones(N), q_tot, (q_tot ** 2) / 1000.0, n_on, (n_on > 0.5).astype(np.float32)])
        key = f"ps_{p_in_c}_{p_out_c}"
        if fit_mode:
            coef, _, _, _ = np.linalg.lstsq(phi, dp, rcond=None)
            std = float(np.std(dp - phi @ coef)) + 0.05
            calib_models[key] = np.concatenate([coef, [std]]).astype(np.float32)
        coef = calib_models[key][:-1]
        std = float(calib_models[key][-1])
        res_channels.append(np.abs(dp - (phi @ coef)) / std)

    dp_v2 = x_raw[:, col_to_idx["P_J14"]] - x_raw[:, col_to_idx["P_J422"]]
    q_v2 = x_raw[:, col_to_idx["F_V2"]]
    s_v2 = x_raw[:, col_to_idx["S_V2"]]
    phi_v2 = np.column_stack([np.ones(N), q_v2, q_v2 * np.abs(q_v2) / 1000.0, s_v2])
    if fit_mode:
        coef, _, _, _ = np.linalg.lstsq(phi_v2, dp_v2, rcond=None)
        std = float(np.std(dp_v2 - phi_v2 @ coef)) + 0.05
        calib_models["valve_v2"] = np.concatenate([coef, [std]]).astype(np.float32)
    coef_v2 = calib_models["valve_v2"][:-1]
    std_v2 = float(calib_models["valve_v2"][-1])
    res_channels.append(np.abs(dp_v2 - (phi_v2 @ coef_v2)) / std_v2)

    tank_flow_map = {
        "L_T1": ["F_PU1", "F_PU2", "F_PU3", "F_PU4", "F_PU5", "F_PU6", "F_PU7"],
        "L_T2": ["F_V2"],
        "L_T3": ["F_PU4", "F_PU5"],
        "L_T4": ["F_PU6", "F_PU7"],
        "L_T5": ["F_PU8", "F_PU9"],
        "L_T6": ["F_PU8", "F_PU9"],
        "L_T7": ["F_PU10", "F_PU11"],
    }
    for t_col, f_list in tank_flow_map.items():
        dL = x_raw[:, col_to_idx[t_col]] - x_prev_raw[:, col_to_idx[t_col]]
        f_feats = [x_raw[:, col_to_idx[c]] for c in f_list] + [x_prev_raw[:, col_to_idx[c]] for c in f_list]
        phi_t = np.column_stack([np.ones(N), x_prev_raw[:, col_to_idx[t_col]]] + f_feats)
        key = f"tank_{t_col}"
        if fit_mode:
            coef, _, _, _ = np.linalg.lstsq(phi_t, dL, rcond=None)
            std = float(np.std(dL - phi_t @ coef)) + 0.05
            calib_models[key] = np.concatenate([coef, [std]]).astype(np.float32)
        coef_t = calib_models[key][:-1]
        std_t = float(calib_models[key][-1])
        res_channels.append(np.abs(dL - (phi_t @ coef_t)) / std_t)

    return np.column_stack(res_channels).astype(np.float32), calib_models


def compute_batadal_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    event_ranges: List[Tuple[int, int]],
) -> Dict[str, object]:
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    s_clf = 0.5 * (tpr + tnr)

    ttd_ratios = []
    per_attack_ttd = []
    detected_count = 0
    for idx, (s, e) in enumerate(event_ranges):
        dur = e - s + 1
        hits = np.where(y_pred[s : e + 1] == 1)[0]
        if len(hits) > 0:
            delay = int(hits[0])
            detected_count += 1
        else:
            delay = dur
        ttd_ratios.append(delay / max(dur, 1))
        per_attack_ttd.append({"attack_num": idx + 8, "duration_h": dur, "ttd_h": delay, "detected": len(hits) > 0})
    s_ttd = 1.0 - float(np.mean(ttd_ratios)) if ttd_ratios else 0.0
    s_total = 0.5 * (s_ttd + s_clf)

    return {
        "S_total": round(float(s_total), 4),
        "S_TTD": round(float(s_ttd), 4),
        "S_CLF": round(float(s_clf), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "AUROC": round(float(roc_auc_score(y_true, scores)), 4),
        "TPR": round(float(tpr), 4),
        "TNR": round(float(tnr), 4),
        "attacks_detected": f"{detected_count}/{len(event_ranges)}",
        "per_attack_ttd": per_attack_ttd,
    }


def smooth_scores(raw_scores: np.ndarray, ma_win: int = 3) -> np.ndarray:
    if ma_win <= 1:
        return raw_scores
    kernel = np.ones(ma_win, dtype=np.float32) / ma_win
    return np.convolve(raw_scores, kernel, mode="same")


def calibrate_threshold_on_val(
    val_scores: np.ndarray,
    val_y: np.ndarray,
    val_events: List[Tuple[int, int]],
) -> Tuple[float, int]:
    best_obj = -1.0
    best_thr = float(np.percentile(val_scores, 95))
    best_win = 3
    for win in [1, 3, 5]:
        sm = smooth_scores(val_scores, win)
        for q in np.linspace(78, 98.5, 45):
            thr = float(np.percentile(sm, q))
            pred = (sm >= thr).astype(np.int64)
            m = compute_batadal_metrics(val_y, pred, sm, val_events)
            obj = 0.6 * m["S_total"] + 0.4 * m["F1"]
            if obj > best_obj:
                best_obj = obj
                best_thr = thr
                best_win = win
    return best_thr, best_win


def make_contemp_node_feats(X_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build 3-channel per-sensor features: [x_t, x_t - x_{t-1}, x_{t-1}] for t >= 1."""
    x_t = X_norm[1:]
    x_prev = X_norm[:-1]
    dx = x_t - x_prev
    feats = np.stack([x_t, dx, x_prev], axis=-1).astype(np.float32)  # (N-1, M, 3)
    return feats, x_t.astype(np.float32)


def run_experiment_1(seed: int = 42) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 1 BATADAL] Running on {device}")

    X_train_raw, _, cols, _, _ = load_batadal_split(DATA_DIR / "BATADAL_dataset03.csv")
    X_val_raw, y_val, _, _, val_events = load_batadal_split(DATA_DIR / "BATADAL_dataset04.csv", VAL_ATTACKS)
    X_test_raw, y_test, _, _, test_events = load_batadal_split(DATA_DIR / "BATADAL_test_dataset.csv", TEST_ATTACKS)

    col_to_idx = {c: i for i, c in enumerate(cols)}
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    F_tr, Y_tr = make_contemp_node_feats(X_train)
    F_val, Y_val = make_contemp_node_feats(X_val)
    F_te, Y_te = make_contemp_node_feats(X_test)

    y_val_1 = y_val[1:]
    y_test_1 = y_test[1:]
    val_events_1 = [(max(0, s - 1), max(0, e - 1)) for s, e in val_events if e >= 1]
    test_events_1 = [(max(0, s - 1), max(0, e - 1)) for s, e in test_events if e >= 1]

    # Physics invariant residuals calibrated strictly on normal Dataset 03
    phys_tr, phys_calib = compute_batadal_physics_residuals(X_train_raw[1:], X_train_raw[:-1], col_to_idx, None)
    phys_val, _ = compute_batadal_physics_residuals(X_val_raw[1:], X_val_raw[:-1], col_to_idx, phys_calib)
    phys_te, _ = compute_batadal_physics_residuals(X_test_raw[1:], X_test_raw[:-1], col_to_idx, phys_calib)

    p_scale = np.percentile(phys_tr, 98, axis=0) + 0.15
    phys_val_n = phys_val / p_scale[None, :]
    phys_te_n = phys_te / p_scale[None, :]
    phys_score_val = np.mean(phys_val_n ** 2, axis=1) + 0.35 * np.max(phys_val_n, axis=1)
    phys_score_te = np.mean(phys_te_n ** 2, axis=1) + 0.35 * np.max(phys_te_n, axis=1)

    results: Dict[str, object] = {}
    test_score_traces: Dict[str, np.ndarray] = {}

    # 1. PCA-SPE baseline
    pca = PCA(n_components=0.95, random_state=seed)
    pca.fit(Y_tr)
    pca_val_err = np.mean((Y_val - pca.inverse_transform(pca.transform(Y_val))) ** 2, axis=1)
    pca_te_err = np.mean((Y_te - pca.inverse_transform(pca.transform(Y_te))) ** 2, axis=1)
    thr, win = calibrate_threshold_on_val(pca_val_err, y_val_1, val_events_1)
    sm_te = smooth_scores(pca_te_err, win)
    results["PCA_SPE"] = compute_batadal_metrics(y_test_1, (sm_te >= thr).astype(np.int64), sm_te, test_events_1)
    test_score_traces["PCA_SPE"] = sm_te
    print(f"PCA_SPE     | S={results['PCA_SPE']['S_total']:.4f} | F1={results['PCA_SPE']['F1']:.4f} | AUROC={results['PCA_SPE']['AUROC']:.4f}")

    # 2. Dense Autoencoder baseline (non-graph, analogous to Taormina & Galelli 2018)
    ae = TabularAutoencoder(in_dim=Y_tr.shape[1], latent_dim=14).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=2e-3, weight_decay=1e-4)
    dl_ae = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(Y_tr)), batch_size=256, shuffle=True)
    ae.train()
    for _ in range(45):
        for (xb,) in dl_ae:
            xb = xb.to(device)
            opt.zero_grad()
            loss = F.mse_loss(ae(xb), xb)
            loss.backward()
            opt.step()
    ae.eval()
    with torch.no_grad():
        ae_val_err = torch.mean((ae(torch.tensor(Y_val, device=device)) - torch.tensor(Y_val, device=device)) ** 2, dim=1).cpu().numpy()
        ae_te_err = torch.mean((ae(torch.tensor(Y_te, device=device)) - torch.tensor(Y_te, device=device)) ** 2, dim=1).cpu().numpy()
    thr, win = calibrate_threshold_on_val(ae_val_err, y_val_1, val_events_1)
    sm_te = smooth_scores(ae_te_err, win)
    results["Dense_AE"] = compute_batadal_metrics(y_test_1, (sm_te >= thr).astype(np.int64), sm_te, test_events_1)
    test_score_traces["Dense_AE"] = sm_te
    print(f"Dense_AE    | S={results['Dense_AE']['S_total']:.4f} | F1={results['Dense_AE']['F1']:.4f} | AUROC={results['Dense_AE']['AUROC']:.4f}")

    # Build graphs: hydraulic conductance graph vs empirical correlation graph
    adj_hyd_np = build_scada_hydraulic_adjacency(cols, DATA_DIR / "CTOWN.INP")
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.abs(np.corrcoef(Y_tr.T))
    corr = np.nan_to_num(corr, nan=0.0)
    adj_van = (corr > 0.35).astype(np.float32)
    np.fill_diagonal(adj_van, 1.0)
    deg = np.sum(adj_van, axis=1)
    adj_van_norm = (np.power(deg, -0.5)[:, None] * adj_van * np.power(deg, -0.5)[None, :]).astype(np.float32)

    def train_gae(adj_np: np.ndarray, use_physics_loss: bool) -> Tuple[np.ndarray, np.ndarray, float]:
        torch.manual_seed(seed)
        adj_t = torch.tensor(adj_np, dtype=torch.float32, device=device)
        model = HydraulicGraphAutoencoder(num_sensors=Y_tr.shape[1], in_node_feats=3, hidden_dim=24, latent_dim=12).to(device)
        opt_g = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=50)
        dl = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.tensor(F_tr), torch.tensor(Y_tr)),
            batch_size=256,
            shuffle=True,
        )

        f_idx = torch.tensor([col_to_idx[c] for c in PUMP_FLOW_COLS + ["F_V2"]], dtype=torch.long, device=device)
        s_idx = torch.tensor([col_to_idx[c] for c in PUMP_STAT_COLS + ["S_V2"]], dtype=torch.long, device=device)
        f_mean = torch.tensor(scaler.mean_[f_idx.cpu().numpy()], dtype=torch.float32, device=device)
        f_std = torch.tensor(scaler.scale_[f_idx.cpu().numpy()], dtype=torch.float32, device=device)
        s_mean = torch.tensor(scaler.mean_[s_idx.cpu().numpy()], dtype=torch.float32, device=device)
        s_std = torch.tensor(scaler.scale_[s_idx.cpu().numpy()], dtype=torch.float32, device=device)
        lap = torch.eye(adj_t.size(0), device=device) - adj_t

        model.train()
        for _ in range(50):
            for fb, yb in dl:
                fb, yb = fb.to(device), yb.to(device)
                # Light denoising corruption (10% node masking) to prevent identity shortcuts
                mask = (torch.rand(fb.size(0), fb.size(1), 1, device=device) > 0.10).float()
                fb_in = fb * mask
                opt_g.zero_grad()
                pred = model(fb_in, adj_t)
                loss_mse = F.mse_loss(pred, yb)
                if use_physics_loss:
                    f_raw_p = pred[:, f_idx] * f_std + f_mean
                    s_raw_p = torch.clamp(pred[:, s_idx] * s_std + s_mean, 0.0, 1.0)
                    loss_pf = torch.mean(((1.0 - s_raw_p) * f_raw_p / 50.0) ** 2)
                    res = pred - yb
                    loss_lap = torch.mean(torch.sum(res * torch.matmul(res, lap), dim=1)) / adj_t.size(0)
                    loss = loss_mse + 0.35 * loss_pf + 0.12 * torch.abs(loss_lap)
                else:
                    loss = loss_mse
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt_g.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            pred_val = model(torch.tensor(F_val, device=device), adj_t).cpu().numpy()
            t0 = time.perf_counter()
            pred_te = model(torch.tensor(F_te, device=device), adj_t).cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize()
            inf_ms = (time.perf_counter() - t0) * 1000.0 / len(F_te)

        val_err = np.mean((Y_val - pred_val) ** 2, axis=1)
        te_err = np.mean((Y_te - pred_te) ** 2, axis=1)
        return val_err, te_err, inf_ms

    # 3. Vanilla GNN (empirical correlation graph, no physics loss)
    van_val_err, van_te_err, van_ms = train_gae(adj_van_norm, use_physics_loss=False)
    thr, win = calibrate_threshold_on_val(van_val_err, y_val_1, val_events_1)
    sm_te = smooth_scores(van_te_err, win)
    results["Vanilla_GNN"] = compute_batadal_metrics(y_test_1, (sm_te >= thr).astype(np.int64), sm_te, test_events_1)
    results["Vanilla_GNN"]["inference_ms_per_step"] = round(van_ms, 4)
    test_score_traces["Vanilla_GNN"] = sm_te
    print(f"Vanilla_GNN | S={results['Vanilla_GNN']['S_total']:.4f} | F1={results['Vanilla_GNN']['F1']:.4f} | AUROC={results['Vanilla_GNN']['AUROC']:.4f}")

    # 4. Proposed HydroPI-GNN (conductance-weighted hydraulic graph + physics-informed training + hydraulic invariant fusion)
    pi_val_err, pi_te_err, pi_ms = train_gae(adj_hyd_np, use_physics_loss=True)

    gnn_norm = float(np.percentile(pi_val_err, 50)) + 1e-5
    phys_norm = float(np.percentile(phys_score_val, 50)) + 1e-5
    best_alpha = 0.25
    best_val_obj = -1.0
    best_pi_thr = 1.0
    best_pi_win = 3

    for alpha in [0.0, 0.1, 0.2, 0.3, 0.45, 0.6]:
        comb_val = (1.0 - alpha) * (pi_val_err / gnn_norm) + alpha * (phys_score_val / phys_norm)
        t_c, w_c = calibrate_threshold_on_val(comb_val, y_val_1, val_events_1)
        sm_v = smooth_scores(comb_val, w_c)
        m_v = compute_batadal_metrics(y_val_1, (sm_v >= t_c).astype(np.int64), sm_v, val_events_1)
        obj = 0.6 * m_v["S_total"] + 0.4 * m_v["F1"]
        if obj > best_val_obj:
            best_val_obj = obj
            best_alpha = alpha
            best_pi_thr = t_c
            best_pi_win = w_c

    comb_te = (1.0 - best_alpha) * (pi_te_err / gnn_norm) + best_alpha * (phys_score_te / phys_norm)
    sm_te = smooth_scores(comb_te, best_pi_win)
    results["HydroPI_GNN"] = compute_batadal_metrics(y_test_1, (sm_te >= best_pi_thr).astype(np.int64), sm_te, test_events_1)
    results["HydroPI_GNN"]["alpha_phys"] = best_alpha
    results["HydroPI_GNN"]["threshold"] = round(best_pi_thr, 4)
    results["HydroPI_GNN"]["ma_window"] = best_pi_win
    results["HydroPI_GNN"]["inference_ms_per_step"] = round(pi_ms, 4)
    test_score_traces["HydroPI_GNN"] = sm_te
    print(
        f"HydroPI_GNN | S={results['HydroPI_GNN']['S_total']:.4f} | S_TTD={results['HydroPI_GNN']['S_TTD']:.4f} | "
        f"S_CLF={results['HydroPI_GNN']['S_CLF']:.4f} | F1={results['HydroPI_GNN']['F1']:.4f} | "
        f"AUROC={results['HydroPI_GNN']['AUROC']:.4f} (alpha={best_alpha}, det={results['HydroPI_GNN']['attacks_detected']})"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "exp1_batadal_results.json", "w") as f:
        json.dump(results, f, indent=2)

    np.savez_compressed(
        RESULTS_DIR / "exp1_batadal_traces.npz",
        y_test=y_test_1,
        events=np.array(test_events_1, dtype=np.int64),
        pi_threshold=np.array([best_pi_thr], dtype=np.float32),
        **test_score_traces,
    )
    return results


if __name__ == "__main__":
    run_experiment_1()
