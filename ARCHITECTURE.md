<p align="center">
  <img src="assets/tau-logo.png" alt="TAU Subnet Logo" width="160" />
</p>

# TAU Subnet — System Architecture

> Canonical reference for the internal design of the TAU: Proof-of-Generalization subnet.
> Every diagram in this document reflects the **actual code** — no aspirational components.

---

## Table of Contents

1. [High-Level Overview](#1-high-level-overview)
2. [Module Dependency Graph](#2-module-dependency-graph)
3. [Epoch Pipeline — Step-by-Step](#3-epoch-pipeline--step-by-step)
4. [Data Flow Diagram](#4-data-flow-diagram)
5. [Component Reference](#5-component-reference)
6. [Class & Dataclass Map](#6-class--dataclass-map)
7. [Scoring Pipeline Detail](#7-scoring-pipeline-detail)
8. [Slashing Decision Tree](#8-slashing-decision-tree)
9. [Reward Calculation Flow](#9-reward-calculation-flow)
10. [State Persistence Layer](#10-state-persistence-layer)
11. [API Surface](#11-api-surface)
12. [Security & Determinism Model](#12-security--determinism-model)

---

## 1. High-Level Overview

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                        TAU SUBNET — SYSTEM MAP                             ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                            ║
║   ┌──────────────────────────────────────────────────────────────────┐      ║
║   │                      ENTRY POINTS                                │      ║
║   │                                                                  │      ║
║   │   main.py ─── "simulate" ──▶ simulation/simulate_epoch.py       │      ║
║   │          └─── "serve"    ──▶ api/server.py (FastAPI :8000)       │      ║
║   └──────────────────────────────────────────────────────────────────┘      ║
║                          │                                                  ║
║                          ▼                                                  ║
║   ┌──────────────────────────────────────────────────────────────────┐      ║
║   │                    CORE ENGINE (tau/)                             │      ║
║   │                                                                  │      ║
║   │   config.py ◄─────────────── Global Hyperparameters              │      ║
║   │       │                                                          │      ║
║   │       ├──▶ task_generator.py ──▶ distribution_shift.py           │      ║
║   │       │         │                        │                       │      ║
║   │       │         └────────┬───────────────┘                       │      ║
║   │       │                  ▼                                       │      ║
║   │       │          ┌──────────────┐                                │      ║
║   │       │          │  validator.py │ ◄── ORCHESTRATOR              │      ║
║   │       │          └──────┬───────┘                                │      ║
║   │       │                 │                                        │      ║
║   │       │    ┌────────────┼────────────┬──────────────┐            │      ║
║   │       │    ▼            ▼            ▼              ▼            │      ║
║   │       │ scoring.py  diversity.py  slashing.py  economics.py     │      ║
║   │       │                                                          │      ║
║   │       └──▶ miner.py (5 archetypes)                              │      ║
║   └──────────────────────────────────────────────────────────────────┘      ║
║                          │                                                  ║
║                          ▼                                                  ║
║   ┌──────────────────────────────────────────────────────────────────┐      ║
║   │                  PERSISTENCE & I/O                               │      ║
║   │                                                                  │      ║
║   │   SQLite (tau_state.db)     FastAPI (:8000)      stdout (CLI)    │      ║
║   └──────────────────────────────────────────────────────────────────┘      ║
║                                                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

---

## 2. Module Dependency Graph

Arrows mean "imports from". Every edge exists in the actual codebase.

```
                            ┌─────────┐
                            │ config  │
                            └────┬────┘
                 ┌───────┬───────┼───────┬────────┬────────┐
                 ▼       ▼       ▼       ▼        ▼        ▼
            ┌────────┐ ┌─────┐ ┌─────┐ ┌──────┐ ┌──────┐ ┌──────────┐
            │  task   │ │scor-│ │diver│ │slash-│ │econo-│ │  distri-  │
            │  gene-  │ │ ing │ │sity │ │ ing  │ │ mics │ │  bution   │
            │  rator  │ │     │ │     │ │      │ │      │ │  _shift   │
            └───┬─────┘ └──┬──┘ └──┬──┘ └──────┘ └──────┘ └────┬─────┘
                │          │       │                             │
                │          │       │                             │
                ▼          ▼       ▼                             │
            ┌────────┐     │       │                             │
            │ miner  │◄────┘       │                             │
            └───┬────┘             │                             │
                │                  │                             │
                └──────┬───────────┘                             │
                       ▼                                         │
                ┌─────────────┐◄─────────────────────────────────┘
                │  validator  │
                │ (imports ALL│
                │  modules)   │
                └──────┬──────┘
                       │
              ┌────────┼────────┐
              ▼        ▼        ▼
        ┌──────────┐ ┌──────┐ ┌──────────┐
        │simulation│ │ main │ │api/server│
        └──────────┘ └──────┘ └──────────┘
```

### Import Matrix (actual `from tau.X import Y` statements)

| Module ↓ imports → | config | task_gen | dist_shift | miner | scoring | diversity | slashing | economics |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **task_generator** | ✓ | — | — | — | — | — | — | — |
| **distribution_shift** | ✓ | ✓ | — | — | — | — | — | — |
| **miner** | — | ✓ | — | — | — | — | — | — |
| **scoring** | ✓ | ✓ | — | ✓ | — | — | — | — |
| **diversity** | ✓ | — | — | ✓ | — | — | — | — |
| **slashing** | ✓ | — | — | — | — | — | — | — |
| **economics** | ✓ | — | — | — | — | — | — | — |
| **validator** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **api/server** | ✓ | ✓ | — | — | — | — | — | — |
| **simulation** | ✓ | — | — | ✓ | — | — | — | — |

---

## 3. Epoch Pipeline — Step-by-Step

Every call in `Validator.run_epoch(epoch)`, in exact execution order:

```
Validator.run_epoch(epoch: int)
│
├── STEP 1 ─ TASK GENERATION
│   TaskGenerator.generate_epoch_tasks(epoch)
│   │   ├── _epoch_seed(epoch)           → SHA-256(base_seed ∥ epoch) → int
│   │   ├── _epoch_difficulty(epoch)     → base + epoch × increment, capped
│   │   └── _build_task() × 20          → Task objects with:
│   │       ├── task_id: SHA-256 hash (16 hex chars)
│   │       ├── category: randint(0, 6)
│   │       ├── context_length: choice([64, 128, 256, 512])
│   │       ├── prompt: template.format(random tokens)
│   │       └── ground_truth: softmax(randn × difficulty)
│   └── Returns: List[Task] (20 tasks)
│
├── STEP 2 ─ DISTRIBUTION SHIFT
│   copy.deepcopy(tasks) → shifted_tasks
│   DistributionShiftEngine.apply_shift(shifted_tasks, epoch)
│   │   ├── Noise magnitude: σ = 0.05 + 0.02·√epoch
│   │   ├── Context scale: uniform(0.7, 1.0 + 0.04·epoch)
│   │   ├── Mutation probability: min(0.3 + 0.05·epoch, 0.9)
│   │   └── Per mutated task:
│   │       ├── ground_truth += N(0, σ²), re-normalised
│   │       ├── context_length *= scale, floored at 32
│   │       └── difficulty += σ × 0.1, capped at 1.0
│   └── Returns: ShiftReport
│
├── STEP 3 ─ MINER DISPATCH
│   For each miner (5 miners):
│       For each task (20 tasks):
│           miner.forward(task, epoch)
│   │       ├── Deterministic RNG: SHA-256(seed ∥ uid ∥ task_id ∥ epoch)
│   │       └── Returns: MinerResponse{prediction, confidence, latency}
│   └── Collects: Dict[uid → List[MinerResponse]]  (5 × 20 = 100 responses)
│
├── STEP 4 ─ SCORING
│   For each miner:
│       score_miner_epoch(uid, responses, tasks, shifted_tasks)
│       │   ├── accuracy_score(pred, gt_base) per task → accs_base[]
│       │   ├── accuracy_score(pred, gt_shifted) per task → accs_shifted[]
│       │   ├── avg_acc = mean(accs_base)
│       │   ├── avg_acc_shifted = mean(accs_shifted)
│       │   ├── robustness = avg_acc_shifted / (avg_acc + ε)
│       │   ├── consistency = 1 / (1 + 10·Var(accs_base))
│       │   ├── OC_penalty = max(0, avg_conf − avg_acc)²
│       │   └── composite = α·acc + β·rob + γ·con − δ·OC, clamped [0,1]
│       └── Returns: ScoreBreakdown
│
├── STEP 5 ─ DIVERSITY ANALYSIS
│   compute_diversity_factors(all_responses)
│   │   ├── Flatten each miner's predictions → single vector
│   │   ├── Pairwise cosine similarity
│   │   ├── sim_max = max similarity with any other miner
│   │   └── factor = 1 − λ·max(0, sim_max − τ) / (1 − τ)
│   └── Returns: Dict[uid → float ∈ (0, 1]]
│
├── STEP 6 ─ COLLUSION DETECTION
│   detect_collusion_pairs(all_responses, threshold=0.92)
│   └── Returns: List[(uid_a, uid_b, similarity)]
│
├── STEP 7 ─ SLASHING
│   SlashingEngine.record_scores(epoch, composite_scores)
│   SlashingEngine.evaluate(epoch, scores, collusion_pairs)
│   │   ├── CHECK 1: Collapse  → score_drop ≥ μ + kσ (volatility-adjusted)
│   │   ├── CHECK 2: Collusion → similarity ≥ 0.92
│   │   └── CHECK 3: Exploit   → last 3 scores all >0.85 & Var < 1e-4
│   └── Returns: List[SlashEvent]
│
├── STEP 8 ─ REWARD DISTRIBUTION
│   EconomicsEngine.distribute_rewards(epoch, scores, stakes, diversity, slashes)
│   │   ├── norm_score_i = score_i / Σ(scores)
│   │   ├── raw_i = pool × stake_i × norm_i × div_i
│   │   ├── adjusted_i = raw_i × (1 − slash_penalty_i)
│   │   └── smoothed_i = EMA(adjusted_i, α=0.1)
│   └── Returns: EpochRewardReport
│
└── STEP 9 ─ PERSISTENCE
    Validator._persist_epoch(result)
    │   └── INSERT INTO epoch_state (epoch, scores_json, rewards_json,
    │                                 slashes_json, shift_json)
    └── SQLite: simulation/tau_state.db
```

---

## 4. Data Flow Diagram

```
  INPUTS                    PROCESSING                      OUTPUTS
  ──────                    ──────────                      ───────

  ┌──────────┐
  │  Epoch   │
  │  Number  ├──┐
  └──────────┘  │
                │    ┌────────────────┐    ┌──────────────┐
  ┌──────────┐  ├───▶│ TaskGenerator  ├───▶│ List[Task]   │──┐
  │  Seed    ├──┘    └────────────────┘    │ (20 tasks)   │  │
  └──────────┘                             └──────────────┘  │
                                                             │
                     ┌────────────────┐    ┌──────────────┐  │
                ┌───▶│ ShiftEngine    ├───▶│ ShiftReport  │  │
                │    └────────────────┘    └──────────────┘  │
                │                                            │
  ┌──────────┐  │    ┌────────────────┐    ┌──────────────┐  │
  │  Miners  ├──┼───▶│ forward() ×100 ├───▶│ Responses    │──┤
  │  (×5)    │  │    └────────────────┘    │ (5×20=100)   │  │
  └──────────┘  │                          └──────────────┘  │
                │                                            │
                │    ┌────────────────┐    ┌──────────────┐  │
                ├───▶│ Scoring Engine ├───▶│ ScoreBreak-  │──┤
                │    │ (5 miners)     │    │ down (×5)    │  │
                │    └────────────────┘    └──────────────┘  │
                │                                            │
                │    ┌────────────────┐    ┌──────────────┐  │
                ├───▶│ Diversity      ├───▶│ Factors (×5) │──┤
                │    └────────────────┘    └──────────────┘  │
                │                                            │
                │    ┌────────────────┐    ┌──────────────┐  │
                ├───▶│ Slashing       ├───▶│ SlashEvents  │──┤
                │    └────────────────┘    └──────────────┘  │
                │                                            │
                │    ┌────────────────┐    ┌──────────────┐  │
                └───▶│ Economics      ├───▶│ RewardReport │──┤
                     └────────────────┘    └──────────────┘  │
                                                             │
                     ┌────────────────┐    ┌──────────────┐  │
                     │ EpochResult    │◄───┤ All outputs  │◄─┘
                     │ (aggregated)   │    └──────────────┘
                     └───────┬────────┘
                             │
                    ┌────────┴────────┐
                    ▼                 ▼
              ┌──────────┐     ┌──────────┐
              │  SQLite  │     │  stdout   │
              │ .db file │     │ (tables)  │
              └──────────┘     └──────────┘
```

---

## 5. Component Reference

### 5.1 config.py — Hyperparameter Registry

Single source of truth for all tuneable parameters. All dataclasses are `frozen=True` (immutable).

| Config Class | Parameters | Purpose |
|---|---|---|
| `ScoringWeights` | α=0.40, β=0.25, γ=0.20, δ=0.15 | Composite score weights |
| `SlashingConfig` | collapse=μ+kσ (default k=2), collusion=0.92, exploit_limit=3, slash_frac=0.50 | Slashing thresholds |
| `DiversityConfig` | similarity=0.85, penalty_scale=0.30 | Diversity enforcement |
| `EconomicsConfig` | pool=1.0, min_stake=0.0, smoothing=0.1 | Reward economics |
| `TaskConfig` | tasks=20, base_diff=0.5, incr=0.03, max=0.95, categories=6 | Task generation |
| `SubnetConfig` | Aggregates all above + epochs=10, miners=5, seed=42 | Top-level |

### 5.2 task_generator.py — Deterministic Task Factory

Generates `TaskConfig.tasks_per_epoch` tasks per epoch. Determinism is guaranteed by deriving the RNG seed from `SHA-256(base_seed ∥ epoch)`.

**Output:** `Task` dataclass with `task_id`, `epoch`, `category`, `difficulty`, `context_length`, `prompt`, `ground_truth` (probability vector).

### 5.3 distribution_shift.py — Adversarial Perturbation Engine

Mutates a deep-copied task list **in-place**. Three perturbation types:

| Perturbation | Formula | Epoch Scaling |
|---|---|---|
| Noise injection | `gt += N(0, σ²)` | σ = 0.05 + 0.02·√t |
| Context rescaling | `ctx_len *= scale` | scale ∈ [0.7, 1.0 + 0.04t] |
| Difficulty bump | `diff += σ × 0.1` | Follows noise |

Mutation probability: `min(0.3 + 0.05t, 0.9)` — by epoch 10, 90% of tasks are mutated.

### 5.4 miner.py — Miner Archetypes

All miners implement `BaseMiner.forward(task, epoch) → MinerResponse`.

| Archetype | UID | Noise Scale | Confidence Range | Special Behaviour |
|---|---|---|---|---|
| `HonestMiner` | 0 | ±0.10 | 0.3–0.95 | Genuine attempt |
| `LazyMiner` | 1 | ±0.02 (uniform) | 0.1–0.6 | Near-uniform output |
| `OverconfidentMiner` | 2 | ±0.20 | 0.85–0.99 | Inflated confidence |
| `CollusionMiner` | 3 | ±0.01 (copy) | Copy ± 0.01 | Copies Miner 0 |
| `CollapsingMiner` | 4 | ±0.08 → ±0.60 | 0.2–0.95 | Degrades after epoch 5 |

### 5.5 scoring.py — Deterministic Scoring Engine

Pure functions — zero state, zero randomness.

```
accuracy_score(pred, gt)           → 1 − ‖pred − gt‖₂ / √2
robustness_score(base, shifted)    → shifted / (base + ε), clamped [0,1]
consistency_score(accs[])          → 1 / (1 + 10·Var(accs))
overconfidence_penalty(conf, acc)  → max(0, conf − acc)²
compute_composite_score(a,r,c,p)   → α·a + β·r + γ·c − δ·p, clamped [0,1]
```

### 5.6 diversity.py — Anti-Collusion Diversity

Flattens all of a miner's predictions into a single vector, then computes pairwise cosine similarity. If `sim_max > 0.85`, a penalty reduces the miner's diversity factor below 1.0.

Also exposes `detect_collusion_pairs()` which returns `(uid_a, uid_b, similarity)` tuples exceeding a threshold.

### 5.7 slashing.py — Economic Penalty Engine

**Stateful** — maintains `_score_history: Dict[uid → List[float]]` across epochs.

Three independent checks per epoch:

1. **Collapse:** `prev_score − current_score ≥ μ + kσ` (rolling historical volatility-adjusted)
2. **Collusion:** Cosine similarity ≥ 0.92 (fed from diversity.py)
3. **Exploit pattern:** Last 3 scores all > 0.85 AND Var < 1e-4

Each check emits a `SlashEvent` with a 50% penalty fraction.

### 5.8 economics.py — Reward Distribution

**Stateful** — maintains `_reward_history: Dict[uid → List[float]]` for EMA smoothing.

```
norm_score_i = score_i / Σ(all_scores)
raw_reward_i = pool × stake_i × norm_score_i × diversity_i
adjusted_i   = raw_reward_i × (1 − slash_penalty_i)
smoothed_i   = 0.1 × adjusted_i + 0.9 × prev_reward_i     ← EMA
```

### 5.9 validator.py — Central Orchestrator

Owns instances of all four engines: `TaskGenerator`, `DistributionShiftEngine`, `SlashingEngine`, `EconomicsEngine`.

Exposes:
- `run_epoch(epoch)` — single epoch
- `run_all_epochs()` — full simulation loop
- `_persist_epoch(result)` — SQLite write

---

## 6. Class & Dataclass Map

```
DATACLASSES (immutable records)          STATEFUL CLASSES
─────────────────────────────           ─────────────────

ScoringWeights                          TaskGenerator
SlashingConfig                              └── config, base_seed
DiversityConfig
EconomicsConfig                         DistributionShiftEngine
TaskConfig                                  └── config, base_seed
SubnetConfig
                                        BaseMiner (ABC)
Task                                        ├── HonestMiner
  ├── task_id: str                          ├── LazyMiner
  ├── epoch: int                            ├── OverconfidentMiner
  ├── category: int                         ├── CollusionMiner
  ├── difficulty: float                     └── CollapsingMiner
  ├── context_length: int                       └── uid, stake, history[]
  ├── prompt: str
  └── ground_truth: ndarray             SlashingEngine
                                            └── _score_history{}, _events[]
MinerResponse
  ├── miner_uid: int                    EconomicsEngine
  ├── task_id: str                          └── _reward_history{}
  ├── prediction: ndarray
  ├── confidence: float                 Validator
  └── latency_ms: float                    ├── miners{}
                                            ├── task_gen
ScoreBreakdown                              ├── shift_engine
  ├── miner_uid: int                        ├── slash_engine
  ├── accuracy: float                       ├── econ_engine
  ├── robustness: float                     └── epoch_results[]
  ├── consistency: float
  ├── overconfidence_penalty: float     EpochResult
  └── composite: float                     ├── epoch, shift_report
                                            ├── score_breakdowns{}
ShiftReport                                 ├── diversity_factors{}
  ├── epoch: int                            ├── slash_events[]
  ├── noise_magnitude: float                └── reward_report
  ├── context_scale_factor: float
  ├── template_rotation: int
  └── num_tasks_mutated: int

SlashEvent
  ├── miner_uid: int
  ├── epoch: int
  ├── reason: str
  ├── penalty_fraction: float
  └── details: str

EpochRewardReport
  ├── epoch: int
  ├── total_pool: float
  ├── miner_rewards{}
  ├── normalized_scores{}
  ├── diversity_factors{}
  └── slash_penalties{}
```

---

## 7. Scoring Pipeline Detail

```
                    Per Miner (×5)
                    ──────────────

    ┌─────────────────────────────────────────────────┐
    │  20 tasks  ──▶  20 MinerResponse objects        │
    └────────────────────────┬────────────────────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
    ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
    │  Per-task     │ │  Per-task     │ │  Mean        │
    │  accuracy vs  │ │  accuracy vs  │ │  confidence  │
    │  base GT      │ │  shifted GT   │ │              │
    │  → accs_base[]│ │  → accs_shft[]│ │  → avg_conf  │
    └──────┬───────┘ └──────┬───────┘ └──────┬───────┘
           │                │                │
           ▼                ▼                │
    ┌────────────┐   ┌────────────┐          │
    │ avg_acc =  │   │ avg_shft = │          │
    │ mean(base) │   │ mean(shft) │          │
    └─────┬──────┘   └─────┬──────┘          │
          │                │                 │
          ├────────┐       │                 │
          ▼        ▼       ▼                 ▼
    ┌──────┐ ┌────────┐ ┌────────┐    ┌──────────────┐
    │  A   │ │   C    │ │   R    │    │     P        │
    │ acc  │ │ consis │ │ robust │    │ overconf     │
    │      │ │ tency  │ │ ness   │    │ penalty      │
    └──┬───┘ └───┬────┘ └───┬────┘    └──────┬───────┘
       │         │          │                │
       ▼         ▼          ▼                ▼
    ┌─────────────────────────────────────────────┐
    │  composite = α·A + β·R + γ·C − δ·P         │
    │  clamped to [0.0, 1.0]                      │
    └─────────────────────────────────────────────┘
```

---

## 8. Slashing Decision Tree

```
                    SlashingEngine.evaluate(epoch)
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
    ┌─────────────────┐ ┌──────────────┐ ┌─────────────────┐
    │  COLLAPSE CHECK │ │ COLLUSION    │ │ EXPLOIT PATTERN │
    │                 │ │ CHECK        │ │ CHECK           │
    │  Has ≥2 epochs  │ │              │ │                 │
    │  in history?    │ │ Any pair     │ │ Has ≥3 epochs   │
    │  │              │ │ with sim     │ │ in history?     │
    │  ├─ No → skip   │ │ ≥ 0.92?     │ │ │               │
    │  │              │ │ │            │ │ ├─ No → skip    │
    │  ├─ Yes:        │ │ ├─ No →skip  │ │ │               │
    │  │  prev−curr   │ │ │            │ │ ├─ Yes:         │
    │  │  ≥ μ+kσ?     │ │ ├─ Yes:      │ │ │  All 3 >0.85 │
    │  │  │           │ │ │  Slash     │ │ │  AND          │
    │  │  ├─ No →skip │ │ │  BOTH      │ │ │  Var < 1e-4?  │
    │  │  │           │ │ │  miners    │ │ │  │            │
    │  │  ├─ Yes:     │ │ │  50% each  │ │ │  ├─ No →skip │
    │  │  │  SLASH    │ │ │            │ │ │  │            │
    │  │  │  50%      │ │ │            │ │ │  ├─ Yes:      │
    │  │  │           │ │ │            │ │ │  │  SLASH     │
    └──┴──┴───────────┘ └──┴────────────┘ │ │  │  50%      │
                                          └──┴──┴───────────┘

    All SlashEvents are accumulated in _events[]
    Penalties per miner per epoch are summed, capped at 1.0
```

---

## 9. Reward Calculation Flow

```
    INPUT                          CALCULATION                    OUTPUT
    ─────                          ───────────                    ──────

    composite_scores{uid: float}
            │
            ├──▶ total = Σ(scores)
            │    norm_i = score_i / total
            │                                              ┌──────────┐
    stakes{uid: float} ──────────────┐                     │ Epoch    │
                                     │                     │ Reward   │
    diversity_factors{uid: float} ───┤                     │ Report   │
                                     ├──▶ raw_i = pool     │          │
    slash_penalties{uid: float} ─────┤        × stake_i    │ miner_   │
                                     │        × norm_i     │ rewards  │
    pool = 1.0 ──────────────────────┘        × div_i      │ {uid:    │
                                              │            │  float}  │
                                              ▼            │          │
                                     adj_i = raw_i         │          │
                                        × (1 − slash_i)    │          │
                                              │            │          │
                                              ▼            │          │
                                     EMA smoothing:        │          │
                                     0.1·adj + 0.9·prev    │          │
                                              │            │          │
                                              └───────────▶│          │
                                                           └──────────┘
```

---

## 10. State Persistence Layer

### SQLite Schema

```sql
CREATE TABLE epoch_state (
    epoch        INTEGER PRIMARY KEY,
    scores_json  TEXT NOT NULL,    -- {uid: {accuracy, robustness, ...}}
    rewards_json TEXT NOT NULL,    -- {uid: reward_float}
    slashes_json TEXT NOT NULL,    -- [{miner_uid, reason, penalty, details}]
    shift_json   TEXT NOT NULL     -- {noise_magnitude, context_scale, ...}
);
```

### Data Flow

```
EpochResult
    │
    ├── score_breakdowns  ──▶ JSON serialise ──▶ scores_json
    ├── reward_report     ──▶ JSON serialise ──▶ rewards_json
    ├── slash_events      ──▶ JSON serialise ──▶ slashes_json
    └── shift_report      ──▶ JSON serialise ──▶ shift_json
                                                      │
                                                      ▼
                                              INSERT OR REPLACE
                                              into epoch_state
                                                      │
                                                      ▼
                                              simulation/tau_state.db
```

---

## 11. API Surface

### FastAPI Server (`api/server.py`)

```
    ┌──────────────────────────────────────────────────┐
    │              http://0.0.0.0:8000                 │
    │                                                  │
    │   GET  /health ──────▶ {"status":"ok",           │
    │                         "subnet":"TAU",          │
    │                         "version":"0.1.0"}       │
    │                                                  │
    │   GET  /epoch/{e} ───▶ List[TaskOut]             │
    │                        (lazy-generated,          │
    │                         cached in memory)        │
    │                                                  │
    │   POST /submit ──────▶ MinerSubmission           │
    │                        → stored in memory        │
    │                        → 201 Created             │
    │                                                  │
    │   GET  /scores/{e} ──▶ Dict[uid, ScoreOut]       │
    │                        (populated after sim)     │
    │                                                  │
    │   GET  /state ───────▶ {cached_epochs,           │
    │                         submissions_count,       │
    │                         scored_epochs}           │
    │                                                  │
    │   GET  /docs ────────▶ Swagger UI (auto)         │
    │   GET  /redoc ───────▶ ReDoc (auto)              │
    └──────────────────────────────────────────────────┘
```

### Pydantic Models

| Model | Fields | Used By |
|---|---|---|
| `TaskOut` | task_id, epoch, category, difficulty, context_length, prompt | GET /epoch |
| `MinerSubmission` | miner_uid, task_id, prediction[], confidence | POST /submit |
| `ScoreOut` | miner_uid, accuracy, robustness, consistency, OC_penalty, composite | GET /scores |
| `HealthOut` | status, subnet, version | GET /health |

---

## 12. Security & Determinism Model

### Determinism Guarantees

| Component | Determinism Source | Reproducibility |
|---|---|---|
| Task generation | `SHA-256(seed ∥ epoch)` → RNG seed | ✅ Bit-identical across validators |
| Distribution shift | `SHA-256("shift" ∥ seed ∥ epoch)` | ✅ Bit-identical across validators |
| Miner RNG | `SHA-256(seed ∥ uid ∥ task_id ∥ epoch)` | ✅ Per-miner deterministic |
| Scoring | Pure functions, no state, no randomness | ✅ Same inputs → same outputs |
| Slashing | Deterministic thresholds, history-based | ✅ Given same history |
| Economics | Deterministic formula + EMA | ✅ Given same sequence |

### Attack Surface Analysis

```
    ATTACK                          MITIGATION
    ──────                          ──────────

    Seed prediction         ──▶     SHA-256 derived, not miner-controllable
    Output copying          ──▶     Cosine similarity → diversity penalty + slash
    Sybil registration      ──▶     Identical outputs → collusion detection
    Confidence inflation    ──▶     Overconfidence penalty (squared)
    Distribution memorisation ──▶   Epoch-to-epoch shift (σ grows with √t)
    Validator manipulation  ──▶     Pure deterministic scoring (no discretion)
    Score oscillation       ──▶     EMA smoothing dampens epoch-to-epoch swings
    Exploit pattern gaming  ──▶     Variance check on consecutive high scores
```

---

<p align="center">
  <img src="assets/tau-logo.png" alt="TAU" width="64" /><br/>
  <em>This document reflects the actual implementation as of the latest commit on <code>main</code>.</em><br/>
  <strong>TAU Subnet</strong> — Architecture Reference
</p>
