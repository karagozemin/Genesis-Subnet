"""
TAU: Proof-of-Generalization Subnet
====================================

A Bittensor-native subnet that measures model generalization under
distribution shift using adaptive adversarial task generation and
deterministic economic scoring.

Modules:
    - config: Global hyperparameters and subnet configuration
    - task_generator: Seeded, deterministic task generation engine
    - distribution_shift: Adversarial distribution shift controller
    - miner: Miner node with mock model inference
    - validator: Validator node with full scoring pipeline
    - scoring: Deterministic multi-factor scoring formula
    - diversity: Embedding-based output diversity enforcement
    - slashing: Economic slashing conditions and triggers
    - economics: Reward distribution and stake-weighted economics
"""

__version__ = "0.1.0"
__subnet_name__ = "TAU"
__subnet_id__ = 0  # Placeholder — assigned on registration
