# VaDi-RL

Official PyTorch implementation of **Valid-Action Discrete-Diffusion Reinforcement Learning (VaDi-RL)** for joint trajectory planning and task offloading in multi-UAV-enabled mobile edge computing (MEC) networks.

## Repository Structure

- `env/multi_uav_mec_env.py`: Multi-UAV MEC environment, AoI dynamics, channel/computing models, and sequential feasibility masking.
- `agents/`:
  - `diffusion_agent.py`: VaDi-RL discrete diffusion policy with sequential feasibility masking and executed-action weighting (EAW), plus unmasked/ablation variants.
  - `masked_ar_agent.py`: Masked autoregressive (Masked AR) baseline.
  - `ppo_agent.py`: PPO and Masked PPO baselines.
  - `d2sac_agent.py`: D²SAC and Masked D²SAC baselines.
  - `baselines.py`, `nearest_greedy.py`, `_heuristics.py`: Random and Nearest-Greedy baselines.
- `configs/protocol.json`: Environment parameters, algorithm hyperparameters, scenarios, and seeds.
- `run_experiment.py`: Single-seed train, validation checkpoint selection, and final 30-environment test pipeline.
- `run_suite.py`: Multi-seed and multi-method runner.
- `eval_bs_load_sweep.py`: BS background load sweep (70% to 95%) without retraining.
- `eval_scalability.py`: Scalability evaluation across larger UAV and IoT device counts using trained VaDi-RL checkpoints.
- `analyze_results.py`: Two-way bootstrap 95% confidence intervals and Holm-adjusted bootstrap and Welch's t-test comparisons.
- `plot_results.py`: Diagnostic and summary plotting utilities.
- `third_party/`: Unmodified diffusion module from AGOD used by `agents/d2sac_agent.py` (see `third_party/README.md`).

## Installation

Python 3.11+ and PyTorch with CUDA support are recommended.

```bash
pip install -r requirements.txt
```

## Usage

### 1. Default Setting (3 UAVs, 12 IoT Devices)

Run the five main methods across all five training seeds:

```bash
python run_suite.py --protocol configs/protocol.json --scenario nominal --methods random,nearest_greedy,ppo,d2sac,masked_diffusion --max-workers 4
```

### 2. Masked Policy Comparison

```bash
python run_suite.py --protocol configs/protocol.json --scenario nominal --methods masked_ppo,masked_d2sac,masked_ar,masked_diffusion --max-workers 4
```

### 3. Ablation Study and EAW Sensitivity

```bash
python run_suite.py --protocol configs/protocol.json --scenario nominal --methods rld2_noreplay,rld2_eaw,vadi_noreplay,vadi_w1,vadi_w2,vadi_w6,vadi_w8 --max-workers 4
```

### 4. BS Background Load Sweep (70% to 95%)

```bash
python eval_bs_load_sweep.py --protocol configs/protocol.json --result-root results --source-scenario nominal
```

### 5. Modified Local Processing Conditions

```bash
python run_suite.py --protocol configs/protocol.json --scenario local_processing --methods random,nearest_greedy,ppo,d2sac,masked_diffusion --max-workers 4
```

### 6. Scalability Evaluation

```bash
python eval_scalability.py --protocol configs/protocol.json --checkpoint-root results/nominal/masked_diffusion --scenario scale_6_12 --train-seed 20260861
```

Supported scenarios: `scale_3_12`, `scale_3_24`, `scale_3_36`, `scale_6_12`, `scale_9_12`.

### 7. Statistical Analysis

Compute two-way bootstrap 95% confidence intervals and Holm-adjusted pairwise tests from completed test results:

```bash
python analyze_results.py --protocol configs/protocol.json --result-root results --scenario nominal
```

## License

This project is released under the MIT License (see `LICENSE`), except for the third-party files under `third_party/AGOD/` whose copyright remains with their original authors (see `third_party/README.md`).
