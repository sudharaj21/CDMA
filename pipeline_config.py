"""Shared configuration for the BioCLIP-to-MedSAM2 spleen segmentation pipeline.

All spatial tuples follow MONAI's native (X, Y, Z) = (H, W, D) order, i.e. the
slice axis (depth) is LAST. The model permutes internally to (D, H, W).
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "Task09_Spleen")
EXPORT_DIR = os.path.join(BASE_DIR, "exported_models")

NAS_RESULTS_PATH = os.path.join(EXPORT_DIR, "nas_search_results.json")
BEST_CKPT_PATH = os.path.join(EXPORT_DIR, "best_trained_nas_model.pt")
LAST_CKPT_PATH = os.path.join(EXPORT_DIR, "last_trained_nas_model.pt")
TRAIN_LOG_PATH = os.path.join(EXPORT_DIR, "training_log.csv")
EVAL_RESULTS_PATH = os.path.join(EXPORT_DIR, "evaluation_results.txt")

# CT preprocessing (MSD Spleen standard)
PIXDIM = (1.5, 1.5, 2.0)
HU_MIN, HU_MAX = -57.0, 164.0

# Training patch (H, W, D). H and W must be multiples of the ViT patch size (16).
# Sized for a 4 GB GTX 1650 Ti with FP16 AMP + gradient checkpointing.
ROI_SIZE = (160, 160, 32)
NUM_SAMPLES = 2  # random patches drawn per volume per iteration (effective batch)

# Default chromosome used when no NAS result is available
DEFAULT_ADAPTER_MASK = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
DEFAULT_DECODER_DEPTH = 3
