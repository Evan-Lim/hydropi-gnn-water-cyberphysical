"""Like-for-like latency and throughput benchmark: HydroPI-GNN (GPU/CPU, B=1 and B=64) vs EPANET 2.2 on L-Town."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import wntr

from src.hydraulic_graph import build_hydraulic_graph, to_torch_graph_tensors
from src.pignn_model import HydroPIGNN

ROOT = Path(__file__).resolve().parents[1]
LTOWN_INP = ROOT / "data" / "battledim" / "L-TOWN.inp"
RESULTS_DIR = ROOT / "results"


def time_epanet(hours: int, repeats: int = 3) -> float:
    times = []
    for r in range(repeats):
        wn = wntr.network.WaterNetworkModel(str(LTOWN_INP))
        wn.options.time.duration = hours * 3600
        wn.options.time.hydraulic_timestep = 3600
        wn.options.time.report_timestep = 3600
        t0 = time.perf_counter()
        _ = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=str(RESULTS_DIR / f"tmp_lat_{hours}_{r}"))
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def time_pignn(graph_tensors, edge_log_r, num_nodes: int, batch_size: int, device: torch.device, iters: int = 80) -> float:
    model = HydroPIGNN(in_node_dim=6, hidden_dim=48, num_layers=3, dropout=0.0).to(device)
    model.eval()
    x = torch.randn(batch_size, num_nodes, 6, device=device)
    adj = graph_tensors["adj_norm"].to(device)
    src = graph_tensors["edge_src"].to(device)
    dst = graph_tensors["edge_dst"].to(device)
    lr = edge_log_r.to(device)

    with torch.no_grad():
        # Warm-up passes
        for _ in range(15):
            _ = model(x, adj, src, dst, lr, 50.0, 10.0, 0.03)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(x, adj, src, dst, lr, 50.0, 10.0, 0.03)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / (iters * batch_size)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _, graph = build_hydraulic_graph(LTOWN_INP)
    N = len(graph.node_names)
    cpu = torch.device("cpu")
    gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gt_cpu = to_torch_graph_tensors(graph, cpu)
    lr_cpu = torch.tensor(
        np.log1p(graph.edge_resistance) / (np.std(np.log1p(graph.edge_resistance)) + 1e-5),
        dtype=torch.float32,
        device=cpu,
    )

    # EPANET 168h vs 720h to isolate marginal solve time without startup/file-write overhead
    t_168_s = time_epanet(168, repeats=3)
    t_720_s = time_epanet(720, repeats=3)
    epanet_168_ms_per_step = (t_168_s * 1000.0) / 169.0
    epanet_marginal_ms_per_step = ((t_720_s - t_168_s) * 1000.0) / (720.0 - 168.0)

    # Clean up temp epanet files
    for p in RESULTS_DIR.glob("tmp_lat_*"):
        p.unlink(missing_ok=True)

    gpu_b1_ms = time_pignn(gt_cpu, lr_cpu, N, batch_size=1, device=gpu, iters=120)
    gpu_b64_ms = time_pignn(gt_cpu, lr_cpu, N, batch_size=64, device=gpu, iters=60)
    cpu_b1_ms = time_pignn(gt_cpu, lr_cpu, N, batch_size=1, device=cpu, iters=40)
    cpu_b64_ms = time_pignn(gt_cpu, lr_cpu, N, batch_size=64, device=cpu, iters=10)

    out = {
        "network": "L-Town (785 nodes, 909 links)",
        "epanet_168h_total_with_io_ms_per_step": round(epanet_168_ms_per_step, 3),
        "epanet_marginal_no_startup_ms_per_step": round(epanet_marginal_ms_per_step, 3),
        "pignn_gpu_single_b1_ms": round(gpu_b1_ms, 3),
        "pignn_gpu_batch64_amortized_ms": round(gpu_b64_ms, 3),
        "pignn_cpu_single_b1_ms": round(cpu_b1_ms, 3),
        "pignn_cpu_batch64_amortized_ms": round(cpu_b64_ms, 3),
        "gpu_b1_vs_epanet_total_x": round(epanet_168_ms_per_step / gpu_b1_ms, 1),
        "gpu_b1_vs_epanet_marginal_x": round(epanet_marginal_ms_per_step / gpu_b1_ms, 1),
        "gpu_b64_vs_epanet_total_x": round(epanet_168_ms_per_step / gpu_b64_ms, 1),
        "gpu_b64_vs_epanet_marginal_x": round(epanet_marginal_ms_per_step / gpu_b64_ms, 1),
        "cpu_b1_vs_epanet_marginal_x": round(epanet_marginal_ms_per_step / cpu_b1_ms, 1),
    }
    with open(RESULTS_DIR / "latency_benchmark.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
