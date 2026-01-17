"""Probing modules for cognitive map and plan extraction."""

from .activations import ActivationExtractor, ActivationCache
from .cogmap_probe import (
    LinearProbe,
    MLPProbe,
    CogMapDataset,
    ProbeConfig,
    ProbeMetrics,
    train_probe,
    evaluate_probe,
    build_probe_dataset_from_grids,
)
from .decoder_probe import (
    DecoderProbe,
    ActionDataset,
    DecoderConfig,
    DecoderMetrics,
    train_decoder_probe,
    evaluate_decoder_probe,
    evaluate_multi_horizon,
)

__all__ = [
    # Activations
    "ActivationExtractor",
    "ActivationCache",
    # Cognitive map probes
    "LinearProbe",
    "MLPProbe",
    "CogMapDataset",
    "ProbeConfig",
    "ProbeMetrics",
    "train_probe",
    "evaluate_probe",
    "build_probe_dataset_from_grids",
    # Decoder probe
    "DecoderProbe",
    "ActionDataset",
    "DecoderConfig",
    "DecoderMetrics",
    "train_decoder_probe",
    "evaluate_decoder_probe",
    "evaluate_multi_horizon",
]
