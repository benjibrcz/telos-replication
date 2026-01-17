"""
Calibration metrics for evaluating model confidence.

Provides:
- Expected Calibration Error (ECE)
- Maximum Calibration Error (MCE)
- Reliability diagrams
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class CalibrationResult:
    """Result of calibration analysis."""

    ece: float  # Expected Calibration Error
    mce: float  # Maximum Calibration Error

    # Per-bin statistics
    bin_confidences: np.ndarray  # Mean confidence per bin
    bin_accuracies: np.ndarray  # Mean accuracy per bin
    bin_counts: np.ndarray  # Sample counts per bin

    n_bins: int
    n_samples: int

    def get_reliability_gap(self) -> np.ndarray:
        """Get gap between confidence and accuracy per bin."""
        return np.abs(self.bin_confidences - self.bin_accuracies)


def compute_ece(
    confidences: np.ndarray,
    correctness: np.ndarray,
    n_bins: int = 10,
) -> CalibrationResult:
    """Compute Expected Calibration Error.

    ECE measures the average gap between predicted confidence
    and actual accuracy across confidence bins.

    Args:
        confidences: [N] array of model confidences (0-1)
        correctness: [N] array of binary correctness (0 or 1)
        n_bins: Number of bins for binning confidences

    Returns:
        CalibrationResult with ECE and per-bin statistics
    """
    confidences = np.asarray(confidences)
    correctness = np.asarray(correctness)

    assert len(confidences) == len(correctness)
    n_samples = len(confidences)

    # Initialize bins
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_confidences = np.zeros(n_bins)
    bin_accuracies = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins, dtype=np.int32)

    # Assign samples to bins
    for conf, corr in zip(confidences, correctness):
        # Find bin index
        bin_idx = min(int(conf * n_bins), n_bins - 1)

        bin_counts[bin_idx] += 1
        bin_confidences[bin_idx] += conf
        bin_accuracies[bin_idx] += corr

    # Compute bin means
    for i in range(n_bins):
        if bin_counts[i] > 0:
            bin_confidences[i] /= bin_counts[i]
            bin_accuracies[i] /= bin_counts[i]

    # Compute ECE (weighted average of gaps)
    ece = 0.0
    for i in range(n_bins):
        if bin_counts[i] > 0:
            gap = abs(bin_accuracies[i] - bin_confidences[i])
            ece += (bin_counts[i] / n_samples) * gap

    # Compute MCE (maximum gap)
    gaps = np.abs(bin_accuracies - bin_confidences)
    gaps[bin_counts == 0] = 0  # Ignore empty bins
    mce = float(np.max(gaps))

    return CalibrationResult(
        ece=float(ece),
        mce=mce,
        bin_confidences=bin_confidences,
        bin_accuracies=bin_accuracies,
        bin_counts=bin_counts,
        n_bins=n_bins,
        n_samples=n_samples,
    )


def compute_mce(
    confidences: np.ndarray,
    correctness: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Maximum Calibration Error.

    Args:
        confidences: [N] array of model confidences
        correctness: [N] array of binary correctness
        n_bins: Number of bins

    Returns:
        MCE value
    """
    result = compute_ece(confidences, correctness, n_bins)
    return result.mce


def compute_reliability_diagram(
    confidences: np.ndarray,
    correctness: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute data for reliability diagram.

    Args:
        confidences: [N] array of model confidences
        correctness: [N] array of binary correctness
        n_bins: Number of bins

    Returns:
        Tuple of (bin_centers, accuracies, counts)
    """
    result = compute_ece(confidences, correctness, n_bins)

    bin_centers = np.linspace(1 / (2 * n_bins), 1 - 1 / (2 * n_bins), n_bins)

    return bin_centers, result.bin_accuracies, result.bin_counts


def compute_class_calibration(
    predictions: np.ndarray,
    targets: np.ndarray,
    n_classes: int,
    n_bins: int = 10,
) -> dict[int, CalibrationResult]:
    """Compute per-class calibration.

    Args:
        predictions: [N, C] array of class probabilities
        targets: [N] array of true class indices
        n_classes: Number of classes
        n_bins: Number of bins

    Returns:
        Dict mapping class index to CalibrationResult
    """
    predictions = np.asarray(predictions)
    targets = np.asarray(targets)

    results = {}
    for c in range(n_classes):
        # For class c, confidence is P(class=c)
        confidences = predictions[:, c]
        correctness = (targets == c).astype(float)

        results[c] = compute_ece(confidences, correctness, n_bins)

    return results


def compute_topk_calibration(
    predictions: np.ndarray,
    targets: np.ndarray,
    k: int = 1,
    n_bins: int = 10,
) -> CalibrationResult:
    """Compute top-k calibration.

    Args:
        predictions: [N, C] array of class probabilities
        targets: [N] array of true class indices
        k: Top-k to consider
        n_bins: Number of bins

    Returns:
        CalibrationResult for top-k accuracy
    """
    predictions = np.asarray(predictions)
    targets = np.asarray(targets)

    n_samples = len(targets)

    # Get top-k predictions and their confidences
    topk_indices = np.argsort(predictions, axis=1)[:, -k:]
    topk_confidences = np.sum(
        np.take_along_axis(predictions, topk_indices, axis=1),
        axis=1
    )

    # Check if true class is in top-k
    correctness = np.array([
        targets[i] in topk_indices[i]
        for i in range(n_samples)
    ]).astype(float)

    return compute_ece(topk_confidences, correctness, n_bins)


if __name__ == "__main__":
    print("Testing calibration metrics...")

    # Generate synthetic data
    np.random.seed(42)
    n_samples = 1000

    # Create slightly overconfident predictions
    true_probs = np.random.uniform(0.3, 0.9, n_samples)
    correctness = (np.random.uniform(0, 1, n_samples) < true_probs).astype(float)

    # Model is overconfident: predicted > true
    confidences = np.clip(true_probs + 0.1, 0, 1)

    # Compute ECE
    result = compute_ece(confidences, correctness, n_bins=10)

    print(f"ECE: {result.ece:.4f}")
    print(f"MCE: {result.mce:.4f}")
    print(f"N samples: {result.n_samples}")

    print("\nPer-bin statistics:")
    for i in range(result.n_bins):
        if result.bin_counts[i] > 0:
            print(f"  Bin {i}: conf={result.bin_confidences[i]:.3f}, "
                  f"acc={result.bin_accuracies[i]:.3f}, "
                  f"n={result.bin_counts[i]}")

    # Test multi-class calibration
    print("\n\nTesting multi-class calibration...")
    n_classes = 4
    predictions = np.random.dirichlet(np.ones(n_classes), n_samples)
    targets = np.random.randint(0, n_classes, n_samples)

    class_results = compute_class_calibration(predictions, targets, n_classes)
    print(f"Per-class ECE:")
    for c, res in class_results.items():
        print(f"  Class {c}: ECE={res.ece:.4f}")

    # Test top-k calibration
    topk_result = compute_topk_calibration(predictions, targets, k=2)
    print(f"\nTop-2 ECE: {topk_result.ece:.4f}")
