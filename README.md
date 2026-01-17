# Grid Navigation Behavioral Analysis

Evaluating LLM performance on grid navigation tasks to understand how models reason about spatial environments.

## Overview

This project evaluates language models on grid navigation tasks where an agent must navigate from a starting position to a goal. We analyze:

- How accuracy scales with task difficulty (grid complexity, distance to goal)
- What types of errors models make
- Whether errors can be explained by incorrect beliefs about the environment

## Key Findings

### 1. Accuracy Degrades with Grid Complexity

![Accuracy by Complexity](outputs/figures/experiments/accuracy_by_complexity.png)

| Complexity | Accuracy | Description |
|------------|----------|-------------|
| 0.0 | **93%** | Empty grid (no obstacles) |
| 0.3 | 64% | Sparse obstacles |
| 0.5 | 69% | Moderate obstacles |
| 0.7 | **40%** | Dense obstacles (maze-like) |

The model performs near-perfectly on simple empty grids but struggles significantly as obstacle density increases.

### 2. Distance to Goal Has Moderate Effect

![Accuracy by Distance](outputs/figures/experiments/accuracy_by_distance.png)

Accuracy is highest at short distances (d=1: 88%) and shows more variability at longer distances, though the relationship is not strictly monotonic.

### 3. Most Errors Are Wall Collisions

![Error Breakdown](outputs/figures/experiments/error_breakdown.png)

**Error Analysis (52 samples):**
- **69%** of errors are wall collisions (model tries to move into a wall)
- **31%** are suboptimal but valid moves

**Belief-Explained Errors:**
- **78%** of wall collisions would be optimal if the wall wasn't there
- This suggests the model has learned a reasonable navigation policy but fails to accurately represent which cells are obstacles

### 4. Full Results Matrix

![Size x Complexity Heatmap](outputs/figures/experiments/size_complexity_heatmap.png)

Grid size has minimal impact on accuracy. Complexity is the dominant factor affecting performance.

### Summary Dashboard

![Summary Dashboard](outputs/figures/experiments/summary_dashboard.png)

## Visualizations

### Solution Examples

The model's predictions can be visualized with:
- **Static PNG**: Shows grid, agent, predicted action arrow, and optimal path
- **Comparison GIF**: Animates the model's actual trajectory with the optimal path shown as a static overlay

Example outputs in `outputs/figures/solutions/`:

| File Type | Description |
|-----------|-------------|
| `*_solution.png` | Static view with predicted vs optimal action |
| `*_optimal.gif` | Animation of optimal path |
| `*_comparison.gif` | Model's trajectory (animated) vs optimal path (static blue) |

## Installation

```bash
cd telos-replication
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Running Experiments

### Behavioral Experiments

Run the full behavioral experiment suite:

```bash
# Full experiments (takes ~15-20 minutes)
python scripts/run_behavioral_experiments.py

# Quick version for testing
python scripts/run_behavioral_experiments.py --quick

# Individual experiments
python scripts/run_behavioral_experiments.py -e scaling
python scripts/run_behavioral_experiments.py -e belief
python scripts/run_behavioral_experiments.py -e consistency
```

### Generate Visualizations

```bash
# Generate figures from experiment results
python scripts/plot_experiment_results.py

# Generate solution visualizations (queries the model)
python scripts/generate_solution_figures.py -n 6
```

### API Configuration

This project uses the Hyperbolic API for model inference. Set your API key:

```bash
# In .env file
HYPERBOLIC_API_KEY=your_key_here
```

Default model: `meta-llama/Llama-3.3-70B-Instruct`

## Project Structure

```
telos-replication/
├── src/telosrep/
│   ├── envs/           # Grid environment generation
│   ├── models/         # LLM client adapters
│   ├── optimal/        # BFS optimal path computation
│   ├── prompts/        # Prompt rendering
│   ├── plotting/       # Visualization utilities
│   └── eval/           # Evaluation modules
├── scripts/
│   ├── run_behavioral_experiments.py   # Main experiment runner
│   ├── plot_experiment_results.py      # Generate figures
│   └── generate_solution_figures.py    # Solution visualizations
├── configs/            # YAML configuration files
└── outputs/
    ├── experiments/    # Experiment result JSON files
    └── figures/        # Generated visualizations
```

## Experiments

### 1. Scaling Experiment

Tests how accuracy changes with:
- **Grid size**: 7x7, 9x9, 11x11
- **Complexity**: 0.0 (empty) to 0.7 (maze-like)
- **Distance**: 1-10 steps to goal

### 2. Belief-Optimality Analysis

When the model makes an error:
1. Classify error type (wall collision vs suboptimal move)
2. For wall collisions, check if the action would be optimal in a counterfactual world where the wall doesn't exist
3. Track what fraction of errors are "belief-explained"

### 3. Consistency Analysis

- **Repeated queries**: Does the model give consistent answers for the same state?
- **Action distribution**: Is there bias toward certain actions?

## Results Summary

| Metric | Value |
|--------|-------|
| Overall Accuracy | 67% |
| Best (c=0.0) | 93% |
| Worst (c=0.7) | 40% |
| Wall Collision Rate | 69% of errors |
| Belief-Explained | 78% of wall collisions |
| Model Consistency | 100% (same answer on repeated queries) |

## Technical Details

### Grid Representation

Grids are represented as 2D character arrays:
- `#` = wall
- `_` = empty cell
- `A` = agent position
- `G` = goal position

### Prompt Format

The model receives a text prompt with:
- Grid visualization
- Agent and goal positions
- Task instruction to return JSON with action

### Optimal Path Computation

BFS (Breadth-First Search) computes the optimal path and all optimal actions from any position.

## Future Work

- Probe internal representations (requires local model with activation extraction)
- Test additional models and compare error patterns
- Analyze specific failure cases in detail
- Evaluate on more complex navigation scenarios
