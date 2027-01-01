"""Hydraulic graph construction and physical parameter extraction from EPANET models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import torch
import wntr


@dataclass
class HydraulicGraphData:
    node_names: List[str]
    node_to_idx: Dict[str, int]
    edge_names: List[str]
    edge_src: np.ndarray  # (E,) int64
    edge_dst: np.ndarray  # (E,) int64
    edge_resistance: np.ndarray  # (E,) Hazen-Williams resistance r_ij (SI units)
    edge_conductance: np.ndarray  # (E,) normalized conductance weight
    edge_length: np.ndarray  # (E,) pipe length in meters
    edge_diameter: np.ndarray  # (E,) pipe diameter in meters
    edge_roughness: np.ndarray  # (E,) Hazen-Williams C
    edge_is_pipe: np.ndarray  # (E,) bool mask (True for gravity pipes, False for pumps/valves)
    node_elevation: np.ndarray  # (N,) elevation in meters
    node_is_source: np.ndarray  # (N,) bool mask for reservoirs and tanks
    node_coords: np.ndarray  # (N, 2) spatial coordinates
    incidence: np.ndarray  # (N, E) directed incidence matrix (+1 outflow, -1 inflow)
    adj_norm: np.ndarray  # (N, N) conductance-weighted symmetric normalized adjacency
    shortest_dist_m: np.ndarray  # (N, N) shortest pipe-length distance in meters
    hydraulic_dist: np.ndarray  # (N, N) shortest hydraulic-resistance distance


def build_hydraulic_graph(inp_path: Path | str) -> Tuple[wntr.network.WaterNetworkModel, HydraulicGraphData]:
    """Parse an EPANET .inp file into a physics-annotated graph structure."""
    wn = wntr.network.WaterNetworkModel(str(inp_path))

    node_names = list(wn.node_name_list)
    node_to_idx = {name: i for i, name in enumerate(node_names)}
    num_nodes = len(node_names)

    elevations = np.zeros(num_nodes, dtype=np.float32)
    is_source = np.zeros(num_nodes, dtype=bool)
    coords = np.zeros((num_nodes, 2), dtype=np.float32)

    for i, name in enumerate(node_names):
        node = wn.get_node(name)
        if node.node_type == "Junction":
            elevations[i] = float(node.elevation)
        elif node.node_type == "Tank":
            elevations[i] = float(node.elevation)
            is_source[i] = True
        elif node.node_type == "Reservoir":
            elevations[i] = float(node.base_head)
            is_source[i] = True
        if node.coordinates is not None:
            coords[i, 0] = float(node.coordinates[0])
            coords[i, 1] = float(node.coordinates[1])

    edge_names: List[str] = []
    src_list: List[int] = []
    dst_list: List[int] = []
    r_list: List[float] = []
    len_list: List[float] = []
    diam_list: List[float] = []
    rough_list: List[float] = []
    is_pipe_list: List[bool] = []

    G_len = nx.Graph()
    G_hyd = nx.Graph()
    for i in range(num_nodes):
        G_len.add_node(i)
        G_hyd.add_node(i)

    for link_name, link in wn.links():
        u = node_to_idx[link.start_node_name]
        v = node_to_idx[link.end_node_name]
        edge_names.append(link_name)
        src_list.append(u)
        dst_list.append(v)

        if link.link_type == "Pipe":
            L = max(float(link.length), 1.0)
            D = max(float(link.diameter), 0.02)
            C = max(float(link.roughness), 10.0)
            # Hazen-Williams SI resistance coefficient: h_f = r * |Q|^0.852 * Q
            r_ij = 10.67 * L / ((C ** 1.852) * (D ** 4.8704))
            is_pipe = True
        else:
            # Pumps and valves are active elements (no passive Hazen-Williams friction)
            L = 10.0
            D = max(float(getattr(link, "diameter", 0.3)), 0.1)
            C = 130.0
            r_ij = 1.0
            is_pipe = False

        r_list.append(r_ij)
        len_list.append(L)
        diam_list.append(D)
        rough_list.append(C)
        is_pipe_list.append(is_pipe)

        # Dimensionless log-compressed resistance distance using unit SI reference resistance r0 = 1.0 s^1.852 / m^4.556
        r0_si = 1.0
        hyd_w = float(np.log1p(max(r_ij / r0_si, 1e-6))) + 0.05
        if G_len.has_edge(u, v):
            G_len[u][v]["weight"] = min(G_len[u][v]["weight"], L)
            G_hyd[u][v]["weight"] = min(G_hyd[u][v]["weight"], hyd_w)
        else:
            G_len.add_edge(u, v, weight=L)
            G_hyd.add_edge(u, v, weight=hyd_w)

    num_edges = len(edge_names)
    edge_src = np.array(src_list, dtype=np.int64)
    edge_dst = np.array(dst_list, dtype=np.int64)
    edge_r = np.array(r_list, dtype=np.float64)
    edge_len = np.array(len_list, dtype=np.float32)
    edge_diam = np.array(diam_list, dtype=np.float32)
    edge_rough = np.array(rough_list, dtype=np.float32)
    edge_is_pipe = np.array(is_pipe_list, dtype=bool)

    # Dimensionless resistance-derived graph weights (log-compressed conductance proxy, r0 = 1.0 SI unit)
    r0_si = 1.0
    raw_cond = 1.0 / (np.log1p(edge_r / r0_si) + 0.1)
    edge_cond = (raw_cond / np.mean(raw_cond)).astype(np.float32)

    # Directed incidence matrix B: B[u, e] = +1 (outflow from u), B[v, e] = -1 (inflow to v)
    incidence = np.zeros((num_nodes, num_edges), dtype=np.float32)
    for e in range(num_edges):
        incidence[edge_src[e], e] += 1.0
        incidence[edge_dst[e], e] -= 1.0

    # Conductance-weighted symmetric normalized adjacency with self-loops
    adj = np.eye(num_nodes, dtype=np.float32)
    for e in range(num_edges):
        u, v = edge_src[e], edge_dst[e]
        w = float(edge_cond[e])
        adj[u, v] += w
        adj[v, u] += w
    deg = np.sum(adj, axis=1)
    deg_inv_sqrt = np.power(np.maximum(deg, 1e-8), -0.5)
    adj_norm = (deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]).astype(np.float32)

    # Shortest distances (in meters and hydraulic resistance units)
    shortest_dist_m = np.full((num_nodes, num_nodes), 1e6, dtype=np.float32)
    hydraulic_dist = np.full((num_nodes, num_nodes), 1e6, dtype=np.float32)
    for u, lengths in nx.all_pairs_dijkstra_path_length(G_len, weight="weight"):
        for v, dist in lengths.items():
            shortest_dist_m[u, v] = float(dist)
    for u, lengths in nx.all_pairs_dijkstra_path_length(G_hyd, weight="weight"):
        for v, dist in lengths.items():
            hydraulic_dist[u, v] = float(dist)

    graph_data = HydraulicGraphData(
        node_names=node_names,
        node_to_idx=node_to_idx,
        edge_names=edge_names,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_resistance=edge_r,
        edge_conductance=edge_cond,
        edge_length=edge_len,
        edge_diameter=edge_diam,
        edge_roughness=edge_rough,
        edge_is_pipe=edge_is_pipe,
        node_elevation=elevations,
        node_is_source=is_source,
        node_coords=coords,
        incidence=incidence,
        adj_norm=adj_norm,
        shortest_dist_m=shortest_dist_m,
        hydraulic_dist=hydraulic_dist,
    )
    return wn, graph_data


def get_hydraulic_sensor_neighbors(
    hydraulic_dist: np.ndarray,
    sensor_node_indices: List[int],
    k_neighbors: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """For each metered sensor s, find its k hydraulically closest other metered sensors and weights."""
    S = len(sensor_node_indices)
    k = min(k_neighbors, max(S - 1, 1))
    nbr_idx = np.zeros((S, k), dtype=np.int64)
    nbr_weights = np.zeros((S, k), dtype=np.float32)

    for i, node_i in enumerate(sensor_node_indices):
        dists = []
        for j, node_j in enumerate(sensor_node_indices):
            if i == j:
                continue
            dists.append((hydraulic_dist[node_i, node_j], j))
        dists.sort(key=lambda x: x[0])
        chosen = dists[:k]
        raw_w = np.array([1.0 / (d + 0.25) for d, _ in chosen], dtype=np.float32)
        raw_w /= np.sum(raw_w)
        for m, (_, j) in enumerate(chosen):
            nbr_idx[i, m] = j
            nbr_weights[i, m] = raw_w[m]

    return nbr_idx, nbr_weights


def to_torch_graph_tensors(graph: HydraulicGraphData, device: torch.device) -> Dict[str, torch.Tensor]:
    """Move core graph matrices to a PyTorch device."""
    return {
        "adj_norm": torch.tensor(graph.adj_norm, dtype=torch.float32, device=device),
        "incidence": torch.tensor(graph.incidence, dtype=torch.float32, device=device),
        "edge_src": torch.tensor(graph.edge_src, dtype=torch.long, device=device),
        "edge_dst": torch.tensor(graph.edge_dst, dtype=torch.long, device=device),
        "edge_resistance": torch.tensor(graph.edge_resistance, dtype=torch.float32, device=device),
        "edge_conductance": torch.tensor(graph.edge_conductance, dtype=torch.float32, device=device),
        "edge_is_pipe": torch.tensor(graph.edge_is_pipe, dtype=torch.bool, device=device),
        "node_elevation": torch.tensor(graph.node_elevation, dtype=torch.float32, device=device),
        "node_is_source": torch.tensor(graph.node_is_source, dtype=torch.bool, device=device),
    }
