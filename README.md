<p align="center">
  <img src="assets/tau-logo.png" alt="TAU Subnet Logo" width="200" />
</p>

<h1 align="center">TAU: Proof-of-Generalization Subnet</h1>

<p align="center">
  <strong>A Bittensor-native subnet that measures model generalization under distribution shift using adaptive adversarial task generation and deterministic economic scoring.</strong>
</p>

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Subnet Status](https://img.shields.io/badge/status-research--prototype-blue.svg)]()

---

## Table of Contents

1. [Vision](#1-vision)
2. [The Overfitting Problem in Decentralized AI](#2-the-overfitting-problem-in-decentralized-ai)
3. [Architecture Overview](#3-architecture-overview)
4. [Mathematical Formulation](#4-mathematical-formulation)
5. [Game Theory & Incentive Design](#5-game-theory--incentive-design)
6. [Modules](#6-modules)
7. [Getting Started](#7-getting-started)
8. [Simulation](#8-simulation)
9. [API Server](#9-api-server)
10. [Testing](#10-testing)
11. [Roadmap](#11-roadmap)
12. [References](#12-references)

---

## 1. Vision

Current decentralized AI subnets evaluate miners on static benchmarks. Miners quickly learn to overfit to the evaluation distribution, producing models that score well on tests but fail catastrophically when deployed to novel domains.

**TAU changes the rules of the game.** Instead of measuring *how well you memorised the test*, TAU measures *how well you generalise to tests you've never seen.*

The core insight: **true intelligence is not pattern matching — it is pattern transfer.**

TAU implements a *Proof-of-Generalization* protocol where:

- Tasks **change every epoch** via controlled distribution shift
- Miners are scored on **robustness** to these shifts, not just raw accuracy
- **Overconfidence** is explicitly penalised
- **Collusion** is detected and slashed via output diversity analysis
- Economic rewards are **stake-weighted** and **diversity-adjusted**

---

## 2. The Overfitting Problem in Decentralized AI

### Why Static Benchmarks Fail

In the standard Bittensor paradigm, validators issue tasks drawn from a fixed distribution $\mathcal{D}$. A rational miner maximises:

$$\max_\theta \; \mathbb{E}_{x \sim \mathcal{D}} \left[ \text{score}(f_\theta(x), y) \right]$$

This creates a *benchmark arms race* where miners specialise for $\mathcal{D}$ rather than learning generalisable representations. The result:

| Failure Mode | Description |
|---|---|
| **Distribution Memorisation** | Miners memorise evaluation patterns |
| **Brittleness** | Small perturbations cause catastrophic failure |
| **Collusion** | Miners share outputs to inflate collective scores |
| **Sybil Gaming** | Multiple registrations with identical models |

### TAU's Solution

TAU replaces static evaluation with an **adversarial, non-stationary** evaluation protocol:

$$\max_\theta \; \mathbb{E}_{t} \left[ \mathbb{E}_{x \sim \mathcal{D}_t} \left[ \text{score}(f_\theta(x), y) \right] \right]$$

where $\mathcal{D}_t$ is an epoch-dependent distribution that shifts adversarially.

---

## 3. Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│                     TAU SUBNET ARCHITECTURE                  │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌─────────────┐    ┌──────────────────┐                     │
│  │   Task       │───▶│  Distribution    │                     │
│  │  Generator   │    │  Shift Engine    │                     │
│  └──────┬──────┘    └────────┬─────────┘                     │
│         │                    │                                │
│         ▼                    ▼                                │
│  ┌────────────────────────────────────┐                      │
│  │          VALIDATOR                 │                      │
│  │  ┌──────────┐  ┌───────────────┐   │                      │
│  │  │ Scoring  │  │  Diversity    │   │                      │
│  │  │ Engine   │  │  Analyzer     │   │                      │
│  │  └────┬─────┘  └───────┬───────┘   │                      │
│  │       │                │           │                      │
│  │  ┌────▼────────────────▼───────┐   │                      │
│  │  │    Economics Engine          │   │                      │
│  │  │  ┌─────────┐ ┌──────────┐   │   │                      │
│  │  │  │ Rewards │ │ Slashing │   │   │                      │
│  │  │  └─────────┘ └──────────┘   │   │                      │
│  │  └─────────────────────────────┘   │                      │
│  └────────────────────────────────────┘                      │
│         │         │         │         │                      │
│         ▼         ▼         ▼         ▼                      │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐           │
│  │ Miner 0 │ │ Miner 1 │ │ Miner 2 │ │ Miner N │           │
│  │ (Honest)│ │ (Lazy)  │ │(Overcon)│ │  (...)  │           │
│  └─────────┘ └─────────┘ └─────────┘ └─────────┘           │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐    │
│  │                 SQLite State Store                    │    │
│  │  epoch_state: scores, rewards, slashes, shifts       │    │
│  └──────────────────────────────────────────────────────┘    │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐    │
│  │              FastAPI Task Server (:8000)              │    │
│  │  GET /epoch/{e}  POST /submit  GET /scores/{e}       │    │
│  └──────────────────────────────────────────────────────┘    │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

### Epoch Lifecycle

```
Epoch t
  │
  ├─ 1. TaskGenerator.generate_epoch_tasks(t)
  │     └─ Deterministic via SHA-256(seed ∥ epoch)
  │
  ├─ 2. DistributionShiftEngine.apply_shift(tasks, t)
  │     ├─ Noise injection (σ grows with √t)
  │     ├─ Context rescaling
  │     └─ Template rotation
  │
  ├─ 3. Dispatch tasks → Miners
  │
  ├─ 4. Collect MinerResponse[]
  │
  ├─ 5. Score each miner (deterministic)
  │     └─ ScoreBreakdown{accuracy, robustness, consistency, OC}
  │
  ├─ 6. Compute diversity factors
  │     └─ Cosine similarity between miner output embeddings
  │
  ├─ 7. Slashing checks
  │     ├─ Collapse detection (Δscore > threshold)
  │     ├─ Collusion detection (similarity > 0.92)
  │     └─ Exploit pattern detection (variance < ε)
  │
  ├─ 8. Distribute rewards
  │     └─ Reward_i = Stake_i × NormScore_i × Div_i × (1 − Slash_i)
  │
  └─ 9. Persist to SQLite
```

---

## 4. Mathematical Formulation

### 4.1 Composite Scoring Function

> **Determinism Guarantee:** All scoring, slashing, and reward calculations are pure deterministic functions of submitted responses and epoch seed. Any validator, anywhere, will produce bit-identical results for the same inputs — eliminating validator manipulation as an attack vector.

For miner $i$ at epoch $t$:

$$S_i^{(t)} = \alpha \cdot A_i + \beta \cdot R_i + \gamma \cdot C_i - \delta \cdot P_i$$

where:

| Symbol | Component | Definition |
|---|---|---|
| $A_i$ | **Accuracy** | $1 - \frac{\|\hat{y}_i - y\|_2}{\sqrt{2}}$ |
| $R_i$ | **Robustness** | $\frac{A_i^{\text{shifted}}}{A_i^{\text{base}} + \epsilon}$ |
| $C_i$ | **Consistency** | $\frac{1}{1 + 10 \cdot \text{Var}(\{a_{i,k}\}_{k=1}^K)}$ |
| $P_i$ | **Overconfidence** | $[\max(0, \, c_i - A_i)]^2$ |

Default weights: $\alpha = 0.40, \; \beta = 0.25, \; \gamma = 0.20, \; \delta = 0.15$

### 4.2 Distribution Shift Model

At epoch $t$, the shift engine applies:

$$\mathcal{D}_t = \mathcal{T}_t \circ \mathcal{N}_t \circ \mathcal{D}_0$$

where:

- $\mathcal{T}_t$ — Template rotation: $\text{idx} = t \mod 6$
- $\mathcal{N}_t$ — Gaussian noise: $y' = y + \mathcal{N}(0, \sigma_t^2)$, $\sigma_t = 0.05 + 0.02\sqrt{t}$
- Mutation probability: $p_t = \min(0.3 + 0.05t, \; 0.9)$

### 4.3 Diversity Factor

$$D_i = 1 - \lambda \cdot \frac{\max(0, \; \text{sim}_{\max}^{(i)} - \tau)}{1 - \tau}$$

where $\text{sim}_{\max}^{(i)} = \max_{j \neq i} \cos(\mathbf{e}_i, \mathbf{e}_j)$ and $\lambda = 0.30$, $\tau = 0.85$.

### 4.4 Reward Distribution

$$\text{Reward}_i = \underbrace{s_i}_{\text{stake}} \times \underbrace{\frac{S_i}{\sum_j S_j}}_{\text{norm. score}} \times \underbrace{D_i}_{\text{diversity}} \times \underbrace{(1 - \phi_i)}_{\text{slash adj.}}$$

### 4.5 Slashing Conditions

| Condition | Trigger | Penalty |
|---|---|---|
| **Collapse** | $S_i^{(t-1)} - S_i^{(t)} > \mu + k\sigma$ (rolling historical volatility-adjusted threshold) | 50% of pending reward |
| **Collusion** | $\cos(\mathbf{e}_i, \mathbf{e}_j) > 0.92$ | 50% of pending reward |
| **Exploit** | $\text{Var}(S_i^{(t-k:t)}) < 10^{-4}$ for $k=3$ consecutive high-score epochs | 50% of pending reward |

---

## 5. Game Theory & Incentive Design

### 5.1 Nash Equilibrium Analysis

TAU is designed such that **honest participation approximates a Nash equilibrium** under bounded rationality assumptions.

**Theorem (Informal):** Under TAU's scoring and slashing rules, for any bounded-rational miner $i$, the approximately dominant strategy is:

$$\theta_i^* = \arg\max_\theta \; \mathbb{E}_t \left[ S_i^{(t)}(\theta) \right]$$

which converges to a model that maximises *expected generalisation* rather than *in-distribution accuracy*.

### 5.2 Why Cheating Doesn't Pay

| Strategy | Short-term Gain | Long-term Outcome |
|---|---|---|
| **Memorise distribution** | High accuracy at $t$ | Collapse at $t+1$ → slashing |
| **Inflate confidence** | — | $P_i$ penalty reduces score |
| **Copy another miner** | Match top score | Collusion detection → slash |
| **Register Sybils** | Multiple reward slots | Diversity penalty + collusion slash |
| **Game the seed** | Predict tasks | Epoch seed is hash-derived and not miner-controllable, eliminating strategic seed exploitation |

### 5.3 Incentive Compatibility

The mechanism *aligns incentives in the spirit of* Myerson (1981): truth-telling (honest inference) weakly dominates all other strategies for every miner, regardless of what other miners do.

The key properties:

1. **Strict monotonicity** — Higher genuine skill → higher expected reward
2. **Anti-collusion** — Copying reduces diversity factor multiplicatively
3. **Anti-fragility** — Distribution shift ensures past performance doesn't guarantee future reward
4. **Stake alignment** — Higher stake miners have more to lose from slashing

---

## 6. Modules

| Module | File | Description |
|---|---|---|
| **Config** | `tau/config.py` | All hyperparameters, centralised and frozen |
| **Task Generator** | `tau/task_generator.py` | Deterministic, seeded task creation |
| **Distribution Shift** | `tau/distribution_shift.py` | Adversarial epoch-to-epoch shift engine |
| **Miner** | `tau/miner.py` | 5 miner archetypes (honest, lazy, overconfident, collusion, collapsing) |
| **Scoring** | `tau/scoring.py` | Pure-function composite scorer |
| **Diversity** | `tau/diversity.py` | Cosine-similarity-based output diversity |
| **Slashing** | `tau/slashing.py` | Collapse, collusion, and exploit detection |
| **Economics** | `tau/economics.py` | Stake-weighted reward distribution with EMA smoothing |
| **Validator** | `tau/validator.py` | Orchestrates the full epoch pipeline |
| **API Server** | `api/server.py` | FastAPI endpoints for task serving |
| **Simulation** | `simulation/simulate_epoch.py` | 5-miner, 10-epoch deterministic simulation |

---

## 7. Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/your-org/tau-subnet.git
cd tau-subnet

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Quick Start

```bash
# Run the full simulation (5 miners, 10 epochs)
python main.py simulate

# Or directly:
python -m simulation.simulate_epoch
```

---

## 8. Simulation

The simulation demonstrates:

- **Honest miners** earning consistently high rewards
- **Lazy miners** receiving lower rewards due to reduced accuracy
- **Overconfident miners** being penalised by the $P_i$ term
- **Collusion miners** being detected and slashed every epoch via diversity analysis
- **Collapsing miners** showing visible accuracy degradation after epoch 5 (from ~0.89 → ~0.65)

```bash
python main.py simulate
```

Expected output includes per-epoch score tables, cumulative reward distribution, and a slashing log.

---

## 9. API Server

Start the FastAPI task server for external miner integration:

```bash
python main.py serve
```

Endpoints:

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/epoch/{epoch}` | Fetch tasks for epoch |
| `POST` | `/submit` | Submit miner response |
| `GET` | `/scores/{epoch}` | Get epoch scores |
| `GET` | `/state` | Current server state |

Interactive docs: `http://localhost:8000/docs`

---

## 10. Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run scoring tests only
python -m pytest tests/test_scoring.py -v
```

---

## 11. Roadmap

### Phase 1: Prototype (Current)
- [x] Deterministic scoring engine
- [x] Distribution shift framework
- [x] 5 miner archetypes
- [x] Slashing engine
- [x] Simulation script
- [x] FastAPI task server

### Phase 2: Bittensor Integration
- [ ] Bittensor SDK neuron wrappers
- [ ] Metagraph registration
- [ ] Axon/Dendrite communication
- [ ] On-chain weight setting
- [ ] Subtensor state sync

### Phase 3: Production ML
- [ ] Replace mock models with real LLM evaluation
- [ ] Implement embedding-based diversity (sentence-transformers)
- [ ] Add NLP task types (QA, summarisation, reasoning)
- [ ] GPU-optimised inference pipeline

### Phase 4: Advanced Game Theory
- [ ] Adaptive slashing thresholds (Bayesian)
- [ ] Multi-round mechanism design
- [ ] Reputation system with exponential decay
- [ ] Cross-subnet generalization benchmarks

### Phase 5: Governance
- [ ] DAO-controlled hyperparameter updates
- [ ] Miner appeals process
- [ ] Validator rotation and selection
- [ ] Audit trail and transparency reports

---

## 12. References

1. Bittensor Foundation. *Bittensor: A Peer-to-Peer Intelligence Market.* White Paper, 2021.
2. Myerson, R.B. *Optimal Auction Design.* Mathematics of Operations Research, 6(1), 1981.
3. Ben-David, S. et al. *A Theory of Learning from Different Domains.* Machine Learning, 79, 2010.
4. Goodfellow, I. et al. *Generative Adversarial Nets.* NeurIPS, 2014.
5. Hendrycks, D. & Dietterich, T. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR, 2019.

---

<p align="center">
  <img src="assets/tau-logo.png" alt="TAU" width="80" /><br/>
  <strong>TAU Subnet</strong> — Proof of Generalization<br/>
  <em>Because intelligence is not memorization.</em>
</p>
