"""Physics-Informed Graph Neural Network (HydroPI-GNN) and baseline architectures."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConductanceGraphBlock(nn.Module):
    """Conductance-weighted graph convolution with gated residual connection."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.lin_self = nn.Linear(hidden_dim, hidden_dim)
        self.lin_neigh = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        # x: (B, N, H), adj_norm: (N, N)
        neigh = torch.einsum("ij,bjh->bih", adj_norm, x)
        out = self.lin_self(x) + self.lin_neigh(neigh)
        out = F.gelu(out)
        out = self.dropout(out)
        return self.norm(x + out)


class HydroPIGNN(nn.Module):
    """
    Physics-Informed Graph Neural Network for joint hydraulic state estimation,
    leakage field inference, and cyber-physical consistency verification.

    Predicts:
      - h_hat: normalized nodal total hydraulic head (B, N)
      - q_hat: pipe flow rates in m^3/s (B, E)
      - leak_hat: non-negative sparse nodal leak outflows in m^3/s (B, N)
    """

    def __init__(
        self,
        in_node_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 4,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [ConductanceGraphBlock(hidden_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.head_out = nn.Sequential(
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
        adj_norm: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_log_r: torch.Tensor,
        h_mean: float,
        h_std: float,
        q_scale: float = 0.05,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # node_feats: (B, N, F)
        h = self.input_proj(node_feats)
        for block in self.blocks:
            h = block(h, adj_norm)

        h_norm_pred = self.head_out(h).squeeze(-1)  # (B, N)
        h_pred_m = h_norm_pred * h_std + h_mean

        # Sparse non-negative nodal leak outflow (m^3/s)
        leak_pred = F.softplus(self.leak_out(h).squeeze(-1) - 3.0) * 0.01  # (B, N)

        # Edge flow prediction conditioned on endpoint embeddings, predicted head diff, and log resistance
        hu = h[:, edge_src, :]
        hv = h[:, edge_dst, :]
        dh = (h_pred_m[:, edge_src] - h_pred_m[:, edge_dst]).unsqueeze(-1) / max(h_std, 1.0)
        lr = edge_log_r.view(1, -1, 1).expand(h.size(0), -1, 1)
        edge_in = torch.cat([hu, hv, dh, lr], dim=-1)
        q_pred = self.edge_flow_out(edge_in).squeeze(-1) * q_scale  # (B, E)

        return h_pred_m, q_pred, leak_pred


def compute_physics_losses(
    h_pred_m: torch.Tensor,
    q_pred: torch.Tensor,
    leak_pred: torch.Tensor,
    h_target_m: torch.Tensor,
    sensor_mask: torch.Tensor,
    demand_m3s: torch.Tensor,
    graph_tensors: Dict[str, torch.Tensor],
    q_target: torch.Tensor | None = None,
    flow_mask: torch.Tensor | None = None,
    lambda_mass: float = 2.0,
    lambda_head: float = 1.0,
    lambda_sparse: float = 0.05,
    h_scale: float = 10.0,
    q_scale: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute composite supervised + multi-physics loss:
      L = L_sup + lambda_mass * L_mass + lambda_head * L_head + lambda_sparse * L_sparse
    """
    # 1. Supervised nodal head loss over observed (unmasked) sensors
    diff_h = (h_pred_m - h_target_m) / max(h_scale, 1.0)
    sup_h = torch.sum((diff_h ** 2) * sensor_mask) / torch.clamp(sensor_mask.sum(), min=1.0)

    if q_target is not None and flow_mask is not None and flow_mask.sum() > 0:
        diff_q = (q_pred - q_target) / max(q_scale, 1e-4)
        sup_q = torch.sum((diff_q ** 2) * flow_mask) / torch.clamp(flow_mask.sum(), min=1.0)
    else:
        sup_q = torch.tensor(0.0, device=h_pred_m.device)

    loss_sup = sup_h + 0.5 * sup_q

    # 2. Nodal mass continuity at non-source junctions: sum(Q_out - Q_in) + d_i + l_i = 0
    # Note: incidence B has +1 at start_node (outflow), -1 at end_node (inflow).
    # Flow balance: inflow - outflow = demand + leak  =>  -(B @ Q) - demand - leak = 0
    incidence = graph_tensors["incidence"]  # (N, E)
    non_source = (~graph_tensors["node_is_source"]).float().unsqueeze(0)  # (1, N)
    net_inflow = -torch.einsum("ne,be->bn", incidence, q_pred)  # (B, N)
    mass_res = (net_inflow - demand_m3s - leak_pred) / max(q_scale, 1e-4)
    loss_mass = torch.sum((mass_res ** 2) * non_source) / torch.clamp(non_source.sum() * h_pred_m.size(0), min=1.0)

    # 3. Hazen-Williams head-loss balance on passive pipes:
    #    H_u - H_v = r_ij * |Q_ij|^0.852 * Q_ij
    #    Use smooth cube-root/log compression to stabilize gradients across wide r_ij ranges
    edge_src = graph_tensors["edge_src"]
    edge_dst = graph_tensors["edge_dst"]
    edge_r = graph_tensors["edge_resistance"]
    is_pipe = graph_tensors["edge_is_pipe"]

    dh_pred = h_pred_m[:, edge_src] - h_pred_m[:, edge_dst]  # (B, E)
    q_pipe = q_pred[:, is_pipe]
    r_pipe = edge_r[is_pipe].unsqueeze(0)
    hf_calc = r_pipe * torch.pow(torch.abs(q_pipe) + 1e-7, 0.852) * q_pipe
    # Smoothly scale head-loss residuals using asinh so extreme r_ij pipes do not dominate gradients
    dh_pipe = dh_pred[:, is_pipe]
    head_res = torch.asinh(dh_pipe / max(h_scale, 1.0)) - torch.asinh(hf_calc / max(h_scale, 1.0))
    loss_head = torch.mean(head_res ** 2)

    # 4. L1 sparsity on nodal leak vector
    loss_sparse = torch.mean(torch.abs(leak_pred) * non_source) / max(q_scale, 1e-4)

    total = loss_sup + lambda_mass * loss_mass + lambda_head * loss_head + lambda_sparse * loss_sparse
    stats = {
        "total": float(total.item()),
        "sup": float(loss_sup.item()),
        "mass": float(loss_mass.item()),
        "head": float(loss_head.item()),
        "sparse": float(loss_sparse.item()),
    }
    return total, stats


class TabularAutoencoder(nn.Module):
    """Dense autoencoder baseline (non-graph) for flat SCADA telemetry."""

    def __init__(self, in_dim: int, latent_dim: int = 16) -> None:
        super().__init__()
        h1 = max(in_dim * 2, 64)
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Linear(h1, 32),
            nn.GELU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, h1),
            nn.GELU(),
            nn.Linear(h1, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class MLPStateEstimator(nn.Module):
    """Non-graph MLP baseline mapping observed sensor vector to full nodal heads."""

    def __init__(self, in_dim: int, num_nodes: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_nodes),
        )

    def forward(self, x: torch.Tensor, h_mean: float, h_std: float) -> torch.Tensor:
        return self.net(x) * h_std + h_mean


@torch.no_grad()
def compute_multi_hop_hcr(
    model: HydroPIGNN,
    base_node_feats: torch.Tensor,
    h_obs_m: torch.Tensor,
    sensor_node_indices: np.ndarray,
    nbr_idx: np.ndarray,
    nbr_weights: np.ndarray,
    graph_tensors: Dict[str, torch.Tensor],
    edge_log_r: torch.Tensor,
    h_mean: float,
    h_std: float,
    eps: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute leave-one-sensor-out Multi-Hop Hydraulic Consistency Ratio (MH-HCR).

    For every sample b and metered sensor s:
      r_masked(b, s) = |H_obs(b, s) - H_hat^{(-s)}(b, s)|
      r_nbr(b, s)    = sum_{j in S_k(s)} w_{sj} * |H_obs(b, j) - H_hat(b, j)|
      HCR(b, s)      = r_masked(b, s) / (eps + r_nbr(b, s))

    Returns:
      hcr_scores: (B, S)
      r_masked: (B, S)
      r_unmasked: (B, S)
      leak_preds: (B, N)
    """
    model.eval()
    B, N, _ = base_node_feats.shape
    S = len(sensor_node_indices)
    adj_norm = graph_tensors["adj_norm"]
    edge_src = graph_tensors["edge_src"]
    edge_dst = graph_tensors["edge_dst"]

    # Unmasked pass
    h_hat_full, _, leak_pred = model(
        base_node_feats, adj_norm, edge_src, edge_dst, edge_log_r, h_mean, h_std
    )
    h_hat_np = h_hat_full.cpu().numpy()
    h_obs_np = h_obs_m.cpu().numpy()
    r_unmasked = np.abs(h_obs_np[:, sensor_node_indices] - h_hat_np[:, sensor_node_indices])

    # Leave-one-sensor-out masked passes
    r_masked = np.zeros((B, S), dtype=np.float32)
    for s_idx, node_id in enumerate(sensor_node_indices):
        masked_feats = base_node_feats.clone()
        # Feature 0 is normalized observed head, Feature 1 is binary observation mask
        masked_feats[:, node_id, 0] = 0.0
        masked_feats[:, node_id, 1] = 0.0
        h_hat_m, _, _ = model(
            masked_feats, adj_norm, edge_src, edge_dst, edge_log_r, h_mean, h_std
        )
        r_masked[:, s_idx] = np.abs(h_obs_np[:, node_id] - h_hat_m[:, node_id].cpu().numpy())

    # Neighborhood residual using hydraulically closest metered sensors S_k(s)
    hcr_scores = np.zeros((B, S), dtype=np.float32)
    for s_idx in range(S):
        j_indices = nbr_idx[s_idx]
        w = nbr_weights[s_idx]  # (k,)
        nbr_res = np.sum(r_masked[:, j_indices] * w[None, :], axis=1)
        hcr_scores[:, s_idx] = r_masked[:, s_idx] / (eps + nbr_res)

    return hcr_scores, r_masked, r_unmasked, leak_pred.cpu().numpy()
