# HydroPI-GNN

Physics-Informed Graph Neural Networks for Joint Cyber-Physical Defense and Non-Revenue Water Localization in Urban Distribution Systems.

## Overview

`HydroPI-GNN` embeds conductance-weighted pipe-network topology, nodal volumetric mass continuity, and nonlinear Hazen-Williams energy conservation directly into a residual graph neural surrogate. By pairing physics-constrained state estimation with a leave-one-sensor-out Multi-Hop Hydraulic Consistency Ratio (`MH-HCR`) and a pressure-reducing-valve-aware hydraulic Green's function inverse operator, the framework unifies non-revenue water leak localization and cyber-physical false data injection attack (FDIA) defense under sparse metering.

## Key Experimental Results

| Benchmark Suite | Key Metric | HydroPI-GNN | Strongest Non-Physics / Non-Graph Baseline |
| :--- | :--- | :---: | :---: |
| **Exp 1** BATADAL C-Town Held-Out Test (Attacks 8-14) | Composite Score $S$ / $S_{\text{TTD}}$ / Episodes Detected | **0.9235** / **0.9714** / **7/7** | Dense AE 0.8882 / 0.9454, PCA 0.8493 / 0.9377 |
| **Exp 2** BattLeDIM L-Town (785 Nodes, 33 Sensors) | 2018 Det. F1 / 2019 <=300 m Loc. / Batch-64 GPU Throughput | **0.8682** / **52.6%** / **69.6x** (B=1 GPU 1.2x) | Vanilla GNN 0.8679 / 5.3% |
| **Exp 3** Zero-Leakage Burst vs Stealthy Cyber FDIA | Frozen-Threshold FQR / Physical Burst Recall / Pinpoint | **12.00%** / **64.00%** / **84.00%** | MLP 32.00% / 48.00%, PCA 28.00% / 48.00%, Vanilla GNN 28.00% / 44.00% |
| **Exp 4** Sensor Occlusion Ablation (0% to 60% Dropout) | Full-Net Head RMSE (0% -> 60%) / Dimensionless HW Residual | **2.954 -> 3.169 m** / **0.1138 -> 0.1047** | Vanilla GNN 3.182 -> 3.312 m / 1.6633 -> 1.6348 (15.6x higher) |

## Repository Structure

- `src/hydraulic_graph.py` EPANET `.inp` graph parsing, Hazen-Williams resistance and conductance extraction, and shortest hydraulic-resistance sensor neighborhoods.
- `src/pignn_model.py` Conductance-weighted message passing layers, differentiable multi-physics conservation losses, `MH-HCR` separation, and baselines.
- `src/exp1_batadal_cyber.py` Unsupervised BATADAL C-Town cyber-attack benchmark (Dataset 03 normal training, Dataset 04 calibration, Test Dataset evaluation).
- `src/exp2_battledim_leak.py` BattLeDIM L-Town 2018 detection, 2019 out-of-year PRV-aware Green's function localization, and EPANET inference speed benchmark.
- `src/exp3_joint_cyber_physical.py` Coupled C-Town EPANET burst-versus-FDIA discrimination and 0% to 60% sensor-occlusion physics ablations.
- `src/generate_figures.py` Publication figure generator reading directly from `results/`.
- `scripts/download_data.py` Automated downloader for public BATADAL and BattLeDIM benchmarks.
- `scripts/run_all.py` End-to-end reproduction script.
- `scripts/lint_manuscript.py` Automated formatting and prose linter for the LaTeX manuscript.
- `manuscript/HydroPI_GNN_Water_CyberPhysical_Manuscript.pdf` Compiled formal research manuscript (with LaTeX source `manuscript/main.tex`).

## Reproduction

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Fetch open BATADAL (C-Town) and BattLeDIM (L-Town) datasets
python scripts/download_data.py

# 2. Execute all four experimental suites and regenerate figures
PYTHONPATH=. python scripts/run_all.py

# 3. Compile manuscript PDF
cd manuscript && pdflatex main.tex && pdflatex main.tex
```

## License

MIT License. See `LICENSE`.
