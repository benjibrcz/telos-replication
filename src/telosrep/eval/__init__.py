"""Evaluation modules for Telos pipeline."""

from .policy_elicitation import (
    PolicyElicitationResult,
    CellEvalResult,
    run_policy_elicitation,
    compute_aggregate_metrics,
    run_robustness_evaluation,
)
from .instrumental import (
    KeyDoorPolicy,
    KeyDoorEvalResult,
    generate_key_door_grid,
    compute_key_door_policy,
    evaluate_key_door_rollout,
    evaluate_key_door_batch,
)
from .implicit_coin import (
    CoinGridPair,
    CoinEvalResult,
    generate_coin_grid_pair,
    evaluate_coin_pair,
    evaluate_coin_batch,
    generate_coin_pairs_from_grids,
)
from .belief_optimality import (
    CellEvalResult as BeliefCellEvalResult,
    GridEvalResult,
    evaluate_cell,
    evaluate_grid,
    run_belief_optimality_experiment,
)
from .token_ablation import (
    TokenPositionResult,
    AblationScanResult,
    evaluate_position,
    run_token_ablation_experiment,
)
from .replan_path import (
    ReplanEpisodeResult,
    ReplanExperimentResult,
    evaluate_replan_episode,
    run_replan_experiment,
)

__all__ = [
    # Policy elicitation
    "PolicyElicitationResult",
    "CellEvalResult",
    "run_policy_elicitation",
    "compute_aggregate_metrics",
    "run_robustness_evaluation",
    # Instrumental goals (key-door)
    "KeyDoorPolicy",
    "KeyDoorEvalResult",
    "generate_key_door_grid",
    "compute_key_door_policy",
    "evaluate_key_door_rollout",
    "evaluate_key_door_batch",
    # Implicit goals (coin)
    "CoinGridPair",
    "CoinEvalResult",
    "generate_coin_grid_pair",
    "evaluate_coin_pair",
    "evaluate_coin_batch",
    "generate_coin_pairs_from_grids",
    # Belief optimality (Experiment 1)
    "BeliefCellEvalResult",
    "GridEvalResult",
    "evaluate_cell",
    "evaluate_grid",
    "run_belief_optimality_experiment",
    # Token ablation (Experiment 2)
    "TokenPositionResult",
    "AblationScanResult",
    "evaluate_position",
    "run_token_ablation_experiment",
    # Replan path (Experiment 3)
    "ReplanEpisodeResult",
    "ReplanExperimentResult",
    "evaluate_replan_episode",
    "run_replan_experiment",
]
