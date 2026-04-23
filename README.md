# Model-Based Reinforcement Learning for Autonomous Car Parking

**Course:** 24784 — Trustworthy AI Autonomy (Project 2) | Carnegie Mellon University

---

## Overview

This project implements **Model-Based Reinforcement Learning (MBRL)** to autonomously park a car in a simulated environment. Instead of learning a policy that directly maps observations to actions, we learn a **dynamics model** of the environment and use it for explicit planning — an approach that is more data-efficient and, when the model is accurate, more robust to distribution shift.

**Goal:** Park a vehicle at a target location with the correct heading by controlling gas pedal and steering angle.

---

## Environment

[`highway-env`](https://github.com/eleurent/highway-env) `parking-v0` — a `GoalEnv` where:

| Component | Details |
|-----------|---------|
| **Observation** | Vehicle kinematic state: position (x, y), velocity (vx, vy), heading (cos θ, sin θ) |
| **Goal** | Target parking spot: position + heading |
| **Actions** | Continuous: gas pedal ∈ [−1, 1], steering angle ∈ [−1, 1] |
| **Success** | Vehicle reaches the goal location within heading tolerance |

---

## Approach

### Step 1 — Data Collection
Collect 2000 random rollout transitions `(s_t, a_t, s_{t+1})` from the environment to train the dynamics models.

### Step 2 — Learn a Dynamics Model

Both models predict `x_{t+1} = x_t + Δx` (residual formulation — more stable than predicting the next state directly).

#### Option A: Neural Network Dynamics (MLP)

```
Input:  [state (6D), action (2D)]  →  2-layer MLP  →  Δstate (6D)
```

- **Architecture:** 2 fully-connected layers with ReLU
- **Training split:** 70% train / 30% validation
- **Training data:** 2000 transitions
- **Inference speed:** very fast — suitable for real-time planning

#### Option B: Gaussian Process Dynamics (gpytorch)

```
MultitaskGPModel with RBF kernel — one GP output per state dimension
```

- **Benefit:** Provides principled **uncertainty estimates** alongside predictions
- **Drawback:** Scales poorly — O(n³) training, slow inference on large datasets
- **Training split:** 20% train (400 transitions), 15 epochs, lr = 0.2

### Step 3 — Plan with CEM (Cross-Entropy Method)

CEM is a derivative-free, sampling-based optimizer for action sequences:

```
1. Initialize: μ = 0, σ = 1  (Gaussian over action sequences of length T)
2. For K iterations:
   a. Sample N action sequences from N(μ, σ)
   b. Roll out each sequence through the learned dynamics model
   c. Score each sequence using the reward: r = −‖W(s − s_goal)‖₁
   d. Keep the top-k elite sequences
   e. Update μ, σ to fit the elite set
3. Execute the first action of the best sequence (MPC-style)
```

---

## Results

### Environment — parking-v0

![Parking Environment Start](screenshots/env_start.png)

![Environment Rollout](screenshots/env_rollout.png)

### NN vs GP: Training Loss & Planning Speed

![Model Comparison](screenshots/model_comparison.png)

| Dynamics Model | Planning Time (T=20 steps) | Final Reward at t=19 |
|---------------|---------------------------|----------------------|
| **Neural Network** | ~0.59 s | **−0.368** |
| **Gaussian Process** | ~157 s | −0.415 |

The NN dynamics model is **266× faster** while achieving a better final reward. The GP's uncertainty estimates are theoretically appealing but computationally prohibitive for online planning.

### CEM Planning Convergence

![CEM Planning](screenshots/cem_planning.png)

---

## Setup

```bash
# Environment
pip install git+https://github.com/eleurent/highway-env#egg=highway-env
pip install gym pyvirtualdisplay

# Gaussian processes
pip install gpytorch

# PyTorch (GPU recommended)
pip install torch torchvision

# For video rendering on Linux/Colab
apt-get install -y xvfb python-opengl ffmpeg
```

> Tested with PyTorch 2.0.1+cu118 and gpytorch 1.10. **Google Colab (GPU runtime) recommended** — the GP model in particular is slow on CPU.

## Usage

Open `MBRL_for_car_parking.ipynb` in Google Colab or Jupyter and run cells sequentially. The notebook is structured as:

| Section | What it covers |
|---------|---------------|
| 0. Setup | Install dependencies, configure environment |
| 1. Environment | Explore `parking-v0` observation/action spaces |
| 2. Data Collection | Random rollouts to build a transition dataset |
| 3. NN Dynamics | Train and validate the MLP dynamics model |
| 4. GP Dynamics | Train and validate the Gaussian Process model |
| 5. CEM Planning | Plan action sequences with each dynamics model |
| 6. Visualization | Record and display episode videos |

---

## Key Concepts

| Term | Meaning |
|------|---------|
| **MBRL** | Reinforcement learning where a dynamics model is learned and used for planning, rather than learning a direct policy |
| **Residual dynamics** | Predicting `Δx = x_{t+1} − x_t` instead of `x_{t+1}` directly — more numerically stable |
| **CEM** | A zeroth-order optimizer that iteratively fits a Gaussian to the best-performing action sequences |
| **GoalEnv** | Gym environment that exposes a `desired_goal` alongside the observation |
| **MultitaskGP** | A GP that jointly models multiple output dimensions, sharing kernel hyperparameters |
| **MPC** | Model Predictive Control — re-plan at every timestep using the current state |
