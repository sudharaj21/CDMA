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


## Performance overhaul (current source)

The pipeline was reworked because the previous run scored Dice 0.0096. Root causes and fixes:

| Problem in previous version | Fix |
|---|---|
| MONAI tensors are `[C, X, Y, Z]` (depth last) but the model treated axis X as depth | Models take MONAI layout `[B, 1, H, W, D]` and permute internally; all ROI tuples are `(H, W, D)` |
| Train crops `(32,160,160)` and whole validation volumes were resized to `(8,224,224)`; train and val scales differed and metrics used distorted volumes | Train on random native-resolution patches (1.5×1.5×2.0 mm, default `(160,160,32)`); validate and evaluate full volumes with sliding-window inference |
| 2D-pretrained ViT attended over 1,569 mixed 3D tokens; no CLIP normalisation | ViT runs **per slice** (in-distribution 2D sequences, interpolated pos-embeds, CLIP mean/std); `Adapter3D` mixes slices with depthwise 3D convs (MA-SAM style) |
| Decoder upsampled 16× from ViT tokens with no skip connections | Hybrid UNETR-style decoder: searchable transformer bottleneck (SDPA, 3D conv positional encoding) + ViT skips from blocks 3/6/9 + lightweight CNN detail branch at 1, 1/2, 1/4, 1/8 resolution |
| Zero-initialised adapters always had SynFlow saliency 0, so NAS just picked the minimum adapter count; FP32 SynFlow overflowed to NaN | Scoring-only Kaiming init for zero adapters; SynFlow runs in float64 (as in the reference implementation) |
| Evaluation never loaded the checkpoint, used a non-existent import and a hard-coded architecture | Step 6 rebuilds the architecture stored in the checkpoint, loads it, inverts predictions to the original image space, keeps the largest connected component, reports Dice and HD95 in mm per case |

GPU usage (GTX 1650 Ti, 4 GB): FP16 AMP, gradient checkpointing of the frozen ViT blocks and bottleneck layers, memory-efficient SDPA attention, cuDNN benchmark, RAM-cached dataset with thread workers (no Windows process spawning). The default configuration is estimated to peak at about 2.5 GB of VRAM. If you run out of memory, use `--num-samples 1` or `--roi 160 160 16`.

Checkpoints now store only trainable weights (~30–60 MB). The frozen BioCLIP weights are reloaded from the hub. Old checkpoints are **not** compatible with the new architecture.

### Environment

Tested with Python 3.11–3.13, `torch==2.6` (CUDA build for the GPU: `pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124`), `monai==1.5.2` (MONAI 1.6+ requires torch>=2.8), `open_clip_torch==4.3.0`, `nibabel`, `scipy`, and `scikit-image` (needed for largest-connected-component post-processing). Very new torch builds are incompatible with MONAI 1.6 (`torch.jit.interface` was removed).

### How to run (from the `CDMA` folder)

```
python ea_nas_loop_4.py                      # re-run NAS (SynFlow now scores adapters)
python monai_datapipeline_5.py               # 300 epochs; add --resume to continue after interruption
python evaluation_and_export_6.py            # metrics -> exported_models/evaluation_results.txt
```

Paths are resolved relative to the scripts (`pipeline_config.py`): data in `data/Task09_Spleen`, outputs in `exported_models/` (including `training_log.csv`). The 41 labelled cases are split 33 train / 8 held-out (MONAI `DecathlonDataset`, `val_frac=0.2`, `seed=0`).

For reference, published MSD-Spleen Dice scores are roughly 0.95–0.97 (MONAI 3D U-Net tutorial ~0.95, UNETR / Swin-UNETR ~0.96, nnU-Net ~0.97).
