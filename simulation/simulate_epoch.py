"""
TAU Subnet — Epoch Simulation
================================

Runs a full end-to-end simulation with:
    • 5 miners (diverse archetypes)
    • 10 epochs
    • Reward distribution tracking
    • Slashing demonstration

Usage:
    python -m simulation.simulate_epoch

The simulation is fully deterministic — run it twice and get
identical output.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np

from tau.config import SubnetConfig
from tau.miner import (
    HonestMiner,
    LazyMiner,
    OverconfidentMiner,
    CollusionMiner,
    CollapsingMiner,
)
from tau.validator import Validator


# ── Configuration ───────────────────────────────────────────────────

SIMULATION_CONFIG = SubnetConfig(
    num_epochs=10,
    num_miners=5,
    seed=42,
)


def build_miners():
    """Create the 5-miner ensemble with diverse archetypes."""
    honest = HonestMiner(uid=0, stake=1.0, seed=42)
    lazy = LazyMiner(uid=1, stake=0.8, seed=43)
    overconf = OverconfidentMiner(uid=2, stake=1.2, seed=44)
    collusion = CollusionMiner(uid=3, stake=0.9, reference_miner=honest, seed=45)
    collapse = CollapsingMiner(uid=4, stake=1.1, collapse_epoch=5, seed=46)
    return [honest, lazy, overconf, collusion, collapse]


def run_simulation():
    """Execute the full simulation and print results."""
    print("=" * 70)
    print("  TAU SUBNET — PROOF-OF-GENERALIZATION SIMULATION")
    print("  Miners: 5 │ Epochs: 10 │ Seed: 42")
    print("=" * 70)
    print()
    print("  Miner Archetypes:")
    print("    [0] HonestMiner        — Genuine inference, moderate noise")
    print("    [1] LazyMiner          — Near-uniform outputs, minimal effort")
    print("    [2] OverconfidentMiner — Moderate skill, inflated confidence")
    print("    [3] CollusionMiner     — Copies Miner 0 with tiny noise")
    print("    [4] CollapsingMiner    — Degrades sharply after epoch 5")
    print()

    miners = build_miners()
    db_path = _PROJECT_ROOT / "simulation" / "tau_state.db"
    validator = Validator(miners, config=SIMULATION_CONFIG, db_path=db_path)

    results = validator.run_all_epochs()

    # Print per-epoch summaries
    for result in results:
        print(result.summary())

    # ── Final cumulative rewards ────────────────────────────────────
    cumulative = validator.econ_engine.cumulative_rewards()
    print("\n" + "=" * 60)
    print("  CUMULATIVE REWARDS (10 epochs)")
    print("=" * 60)

    sorted_rewards = sorted(cumulative.items(), key=lambda x: -x[1])
    labels = {
        0: "HonestMiner",
        1: "LazyMiner",
        2: "OverconfidentMiner",
        3: "CollusionMiner",
        4: "CollapsingMiner",
    }

    max_reward = max(cumulative.values()) if cumulative else 1.0
    for uid, reward in sorted_rewards:
        bar_len = int(40 * reward / max_reward) if max_reward > 0 else 0
        bar = "█" * bar_len
        print(f"  Miner {uid} ({labels.get(uid, '?'):>20s}): {reward:>8.5f}  {bar}")

    # ── Slash summary ───────────────────────────────────────────────
    all_slashes = validator.slash_engine.events
    if all_slashes:
        print("\n" + "=" * 60)
        print("  SLASHING LOG")
        print("=" * 60)
        for ev in all_slashes:
            print(
                f"  Epoch {ev.epoch:>2d} │ Miner {ev.miner_uid} │ "
                f"{ev.reason:>16s} │ Penalty: {ev.penalty_fraction:.0%} │ {ev.details}"
            )
    else:
        print("\n  No slashing events triggered.")

    print("\n" + "=" * 60)
    print("  Simulation complete. State persisted to:")
    print(f"    {db_path}")
    print("=" * 60)

    return results


if __name__ == "__main__":
    run_simulation()
