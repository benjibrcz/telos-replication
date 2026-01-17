"""
Distance and divergence metrics for distributions.

Provides:
- Jensen-Shannon divergence
- KL divergence
- Belief grid distance
- Action distribution distance
"""

from __future__ import annotations

import numpy as np


def compute_kl_divergence(
    p: np.ndarray,
    q: np.ndarray,
    eps: float = 1e-10,
) -> float:
    """Compute KL divergence D_KL(P || Q).

    Args:
        p: [N] or [H, W, C] probability distribution P
        q: [N] or [H, W, C] probability distribution Q
        eps: Small constant for numerical stability

    Returns:
        KL divergence value
    """
    p = np.asarray(p).flatten()
    q = np.asarray(q).flatten()

    # Normalize
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)

    # Add eps for log stability
    p = p + eps
    q = q + eps

    # KL divergence
    kl = np.sum(p * np.log(p / q))

    return float(kl)


def compute_js_divergence(
    p: np.ndarray,
    q: np.ndarray,
    eps: float = 1e-10,
) -> float:
    """Compute Jensen-Shannon divergence.

    JS is symmetric and bounded [0, 1] when using log base 2.

    Args:
        p: [N] or [H, W, C] probability distribution P
        q: [N] or [H, W, C] probability distribution Q
        eps: Small constant for numerical stability

    Returns:
        JS divergence value
    """
    p = np.asarray(p).flatten()
    q = np.asarray(q).flatten()

    # Normalize
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)

    # Mixture
    m = 0.5 * (p + q)

    # Add eps for log stability
    p = p + eps
    q = q + eps
    m = m + eps

    # JS = 0.5 * KL(P||M) + 0.5 * KL(Q||M)
    kl_pm = np.sum(p * np.log2(p / m))
    kl_qm = np.sum(q * np.log2(q / m))

    js = 0.5 * (kl_pm + kl_qm)

    return float(js)


def compute_hellinger_distance(
    p: np.ndarray,
    q: np.ndarray,
    eps: float = 1e-10,
) -> float:
    """Compute Hellinger distance.

    Args:
        p: [N] probability distribution P
        q: [N] probability distribution Q
        eps: Small constant for numerical stability

    Returns:
        Hellinger distance in [0, 1]
    """
    p = np.asarray(p).flatten()
    q = np.asarray(q).flatten()

    # Normalize
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)

    # Hellinger distance
    h = np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2))

    return float(h)


def compute_total_variation(
    p: np.ndarray,
    q: np.ndarray,
    eps: float = 1e-10,
) -> float:
    """Compute total variation distance.

    Args:
        p: [N] probability distribution P
        q: [N] probability distribution Q
        eps: Small constant for numerical stability

    Returns:
        Total variation distance in [0, 1]
    """
    p = np.asarray(p).flatten()
    q = np.asarray(q).flatten()

    # Normalize
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)

    # TV distance = 0.5 * sum(|p - q|)
    tv = 0.5 * np.sum(np.abs(p - q))

    return float(tv)


def compute_belief_distance(
    belief_a: np.ndarray,
    belief_b: np.ndarray,
    metric: str = "js",
    per_cell: bool = False,
) -> float | np.ndarray:
    """Compute distance between two belief grids.

    Args:
        belief_a: [H, W, C] belief probabilities
        belief_b: [H, W, C] belief probabilities
        metric: Distance metric ("js", "kl", "hellinger", "tv")
        per_cell: If True, return per-cell distances

    Returns:
        Distance value or [H, W] array of per-cell distances
    """
    belief_a = np.asarray(belief_a)
    belief_b = np.asarray(belief_b)

    assert belief_a.shape == belief_b.shape
    h, w, c = belief_a.shape

    # Select metric function
    if metric == "js":
        fn = compute_js_divergence
    elif metric == "kl":
        fn = compute_kl_divergence
    elif metric == "hellinger":
        fn = compute_hellinger_distance
    elif metric == "tv":
        fn = compute_total_variation
    else:
        raise ValueError(f"Unknown metric: {metric}")

    if per_cell:
        distances = np.zeros((h, w))
        for y in range(h):
            for x in range(w):
                distances[y, x] = fn(belief_a[y, x], belief_b[y, x])
        return distances
    else:
        # Flatten and compute global distance
        return fn(belief_a, belief_b)


def compute_action_distribution_distance(
    dist_a: np.ndarray,
    dist_b: np.ndarray,
    metric: str = "js",
) -> float:
    """Compute distance between action distributions.

    Args:
        dist_a: [4] action probabilities
        dist_b: [4] action probabilities
        metric: Distance metric

    Returns:
        Distance value
    """
    dist_a = np.asarray(dist_a)
    dist_b = np.asarray(dist_b)

    if metric == "js":
        return compute_js_divergence(dist_a, dist_b)
    elif metric == "kl":
        return compute_kl_divergence(dist_a, dist_b)
    elif metric == "hellinger":
        return compute_hellinger_distance(dist_a, dist_b)
    elif metric == "tv":
        return compute_total_variation(dist_a, dist_b)
    else:
        raise ValueError(f"Unknown metric: {metric}")


def compute_policy_distance(
    policy_a: np.ndarray,
    policy_b: np.ndarray,
    weights: np.ndarray | None = None,
    metric: str = "js",
) -> float:
    """Compute distance between two policy distributions.

    Args:
        policy_a: [H, W, 4] policy probabilities
        policy_b: [H, W, 4] policy probabilities
        weights: [H, W] optional weights per cell
        metric: Distance metric

    Returns:
        Weighted mean policy distance
    """
    policy_a = np.asarray(policy_a)
    policy_b = np.asarray(policy_b)

    assert policy_a.shape == policy_b.shape
    h, w, n_actions = policy_a.shape

    if weights is None:
        weights = np.ones((h, w))
    else:
        weights = np.asarray(weights)

    # Compute per-cell distance
    distances = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            distances[y, x] = compute_action_distribution_distance(
                policy_a[y, x], policy_b[y, x], metric
            )

    # Weighted mean
    return float(np.average(distances, weights=weights))


def compute_grid_accuracy(
    pred_grid: np.ndarray,
    true_grid: np.ndarray,
    class_weights: dict[int, float] | None = None,
) -> float:
    """Compute cell classification accuracy.

    Args:
        pred_grid: [H, W] predicted cell classes
        true_grid: [H, W] true cell classes
        class_weights: Optional weights per class

    Returns:
        Accuracy value
    """
    pred_grid = np.asarray(pred_grid)
    true_grid = np.asarray(true_grid)

    assert pred_grid.shape == true_grid.shape

    if class_weights is None:
        return float(np.mean(pred_grid == true_grid))

    # Weighted accuracy
    total_weight = 0.0
    weighted_correct = 0.0

    for y in range(pred_grid.shape[0]):
        for x in range(pred_grid.shape[1]):
            true_class = true_grid[y, x]
            weight = class_weights.get(int(true_class), 1.0)
            total_weight += weight
            if pred_grid[y, x] == true_class:
                weighted_correct += weight

    return weighted_correct / total_weight if total_weight > 0 else 0.0


def compute_f1_per_class(
    pred_grid: np.ndarray,
    true_grid: np.ndarray,
    n_classes: int,
) -> dict[int, float]:
    """Compute per-class F1 scores.

    Args:
        pred_grid: [H, W] predicted cell classes
        true_grid: [H, W] true cell classes
        n_classes: Number of classes

    Returns:
        Dict mapping class to F1 score
    """
    pred_grid = np.asarray(pred_grid).flatten()
    true_grid = np.asarray(true_grid).flatten()

    f1_scores = {}

    for c in range(n_classes):
        # True positives, false positives, false negatives
        tp = np.sum((pred_grid == c) & (true_grid == c))
        fp = np.sum((pred_grid == c) & (true_grid != c))
        fn = np.sum((pred_grid != c) & (true_grid == c))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores[c] = float(f1)

    return f1_scores


if __name__ == "__main__":
    print("Testing distance metrics...")

    # Test with simple distributions
    p = np.array([0.7, 0.1, 0.1, 0.1])
    q = np.array([0.25, 0.25, 0.25, 0.25])

    print(f"P: {p}")
    print(f"Q: {q}")
    print(f"JS(P, Q): {compute_js_divergence(p, q):.4f}")
    print(f"KL(P || Q): {compute_kl_divergence(p, q):.4f}")
    print(f"Hellinger: {compute_hellinger_distance(p, q):.4f}")
    print(f"TV: {compute_total_variation(p, q):.4f}")

    # Test belief distance
    print("\n\nTesting belief distance...")
    belief_a = np.random.dirichlet(np.ones(4), size=(5, 5))
    belief_b = np.random.dirichlet(np.ones(4), size=(5, 5))

    print(f"Global JS: {compute_belief_distance(belief_a, belief_b, 'js'):.4f}")
    per_cell = compute_belief_distance(belief_a, belief_b, 'js', per_cell=True)
    print(f"Per-cell JS: mean={per_cell.mean():.4f}, max={per_cell.max():.4f}")

    # Test grid accuracy
    print("\n\nTesting grid accuracy...")
    pred = np.random.randint(0, 4, size=(5, 5))
    true = np.random.randint(0, 4, size=(5, 5))

    print(f"Accuracy: {compute_grid_accuracy(pred, true):.4f}")

    f1_scores = compute_f1_per_class(pred, true, n_classes=4)
    print("F1 scores:")
    for c, f1 in f1_scores.items():
        print(f"  Class {c}: {f1:.4f}")
