# Project handoff summary

## What this project does

This repository implements a research pipeline for 3D spleen segmentation from CT scans. It adapts the pretrained BioCLIP vision transformer to volumetric inputs, adds searchable 3D adapters and a segmentation decoder, ranks candidate architectures with a zero-cost score, fine-tunes a selected model, and evaluates/exports it.

Although the code names the custom model “BioCLIP-to-MedSAM2,” the decoder is implemented in this repository; the scripts do not import the official MedSAM2 implementation.

## Pipeline and source files

The numbered scripts form a six-step pipeline:

1. **Load BioCLIP and adapt its patch embedding to 3D** — `load_bioclip_1.py` loads `hf-hub:imageomics/bioclip` through `open_clip`. It replaces the ViT-B/16 2D patch projection with a 3D convolution using central-slice initialization, preserving the pretrained 2D weights. It also selects CUDA when available and otherwise falls back to CPU.

2. **Build the searchable segmentation model** — `supernet_assembling_2.py` defines:
   - `Adapter3D`: a bottleneck adapter with depthwise 3D convolution, inserted after selected transformer blocks.
   - `SearchableMaskDecoder`: a transformer-based decoder followed by 3D upsampling layers that produce one-channel mask logits.
   - `RealBioCLIP2MedSAM2Supernet`: combines the inflated BioCLIP visual backbone, adapters, and decoder. The pretrained visual backbone is frozen except for the 3D patch projection.

3. **Score candidate architectures without training** — `synflow_evaluator_3.py` implements a SynFlow-style score. It temporarily makes trainable weights positive, runs an all-ones input through the model, backpropagates the sum of logits, and aggregates weight-gradient products. It also loads and preprocesses a real Spleen CT volume for calibration.

4. **Search adapter placement and decoder depth** — `ea_nas_loop_4.py` uses an evolutionary algorithm. A candidate is a 12-bit adapter mask plus decoder depth from 1–6. Fitness is SynFlow divided by trainable parameter count raised to `0.35`. The configured run uses population size 10 for 8 generations and writes results to `exported_models/nas_search_results.json`.

5. **Prune and fine-tune the chosen model** — `monai_datapipeline_5.py` defines `ExtractedMedSAM2`, which copies only selected adapters and decoder layers. It also creates MONAI training/validation loaders with CT preprocessing and augmentation, then fine-tunes using Dice-plus-cross-entropy loss, AdamW, cosine learning-rate scheduling, and gradient accumulation. FP16 automatic mixed precision is enabled on CUDA. The best validation checkpoint is saved as `exported_models/best_trained_nas_model.pt`.

6. **Evaluate and export** — `evaluation_and_export_6.py` is intended to compare model efficiency, measure Dice, HD95, and inference latency using sliding-window inference, and export a PyTorch state dict and optionally TorchScript.

The common model input used in verification is `[batch, 3, depth, height, width]`, typically `[1, 3, 8, 224, 224]`. The model returns one-channel 3D segmentation logits.

## Data and files on disk

- `Task09_Spleen` contains the Medical Segmentation Decathlon Spleen CT dataset. Its metadata describes 41 training cases, 20 test scans, CT modality, and background/spleen labels. The folder contains a roughly 1.54 GB archive and extracted NIfTI data.
- `dataset.json` documents the dataset. The test entries list images but no labels.
- `exported_models` contains:
  - `nas_search_results.json`: the saved search result.
  - `best_trained_nas_model.pt`: fine-tuning checkpoint, about 350 MB.
  - `bioclip_medsam2_nas_optimal.pt`: exported state dict, about 467 MB.
  - `evaluation_results.txt`: existing evaluation report.
- `check_gpu.ipynb` checks `torch.cuda.is_available()`. Its saved output is `False`.
- There is no top-level README, `requirements.txt`, or `pyproject.toml` in the current directory.

The two local Python environments are not tracked: `thesis_env` uses Python 3.11.9, while `.venv` uses Python 3.14.3. The notebook kernel is configured for `thesis_env`. The GPU notebook result means CUDA was unavailable when that cell was last run; the pipeline can fall back to CPU, but its GTX 1650 Ti performance assumptions would not apply then.

## Existing NAS and evaluation results

The saved NAS JSON reports a best architecture with adapters active at zero-based indices 5 and 10 (the sixth and eleventh blocks), decoder depth 5, fitness `1,217,947.74`, raw SynFlow `2,312,588.32`, estimated trainable parameters `6.246M`, and search time `66.21 seconds`.

The existing `evaluation_results.txt` reports Dice `0.0096`, HD95 `147.6605 mm`, latency `7389.27 ms/scan`, and `1.62%` trainable-parameter savings. Treat these numbers cautiously until the evaluation is rerun from the current source.

## Important consistency issues to check

- The current evaluation script imports `get_monai_3d_dataloader`, but the data pipeline defines `get_monai_3d_dataloaders` (plural). As written, this import is likely to fail.
- The evaluation script hard-codes a six-adapter, depth-4 architecture. That differs from the saved NAS result (two adapters, depth 5).
- The evaluation script builds a new model but does not load `best_trained_nas_model.pt` before evaluating it. The existing report therefore cannot be assumed to reflect the fine-tuned checkpoint.
- The evaluation report and exported weights may come from a different source revision or run, since the current evaluation script appears inconsistent with the current data-pipeline API.
- No TorchScript file is present in the exported directory, even though the script attempts to create one.

