# BCTC — Reference implementation for MethodsX peer review

**Manuscript:** *Branch-Caliber Topology Curriculum for Structure-Preserving Retinal Vessel Segmentation*  
**Program:** `1.0.0-reviewer-supplement` (controlled follow-up, 2026)  
**Experimental scope:** 95 training jobs: 65 CHASE_DB1 and 30 DRIVE.

## What to run

**Google Colab (recommended):** Open `notebooks/BCTC_Reviewers_ETAPES_A100.ipynb`. Choose a GPU runtime. Run **Cell 0**, then **Stages 1–7 in order**. Stage 7 produces summary tables and plots. Completed folds are skipped when their saved `DONE.json` and predictions are available. This is the easiest way to inspect individual stages.

**Single script:** `src/BCTC_Reviewers_Colab_FULL.py` is the integrated reference training/evaluation program. It automatically mounts Google Drive in Colab, discovers or downloads the public dataset, runs the controlled experiments, and writes new outputs under `MyDrive/BCTC_REVIEWERS_2026/NEW_EXPERIMENTS` without modifying the original article experiments. To run it from a Colab cell after uploading it to `/content/`, use:

```python
%run /content/BCTC_Reviewers_Colab_FULL.py
```

**Alternative staged script:** `src/BCTC_Reviewers_ETAPES_A100.py` offers the same experiment functions plus stage helpers. `notebooks/BCTC_Reviewers_Colab.ipynb` is another Colab wrapper; the recommended staged notebook is above.

**Historical code:** `legacy_original/notebook1.ipynb` is retained only for traceability to the earlier manuscript. It is **not** a substitute for the controlled 95-job replication and should not be reported as an independently validated follow-up.

**Installation:** `protocol/requirements.txt` records the versions observed during the experiment; `protocol/PYTHON_VERSION.txt` records Python 3.13.16. In a compatible Colab environment, install missing dependencies from that requirements file as appropriate. The exact historic runtime is not guaranteed by an arbitrary new Colab instance; differences may affect hardware and numerical reproducibility. The code downloads model weights and the public dataset on first use and therefore requires internet access.

## Dataset and experimental design

Data originate from the public KaggleHub dataset `ipythonx/retinal-vessel-segmentation` (CHASE_DB1 and DRIVE). Datasets are **not redistributed** in this package. Check the rights and licensing of each dataset before reuse. The script auto-detects the expected folder structures or downloads with KaggleHub.

- **CHASE_DB1:** 28 eye images from 14 subjects. The two eyes of each subject remain in the same group; 5 outer folds. Variants on seed 42: B0-FT, CLDICE, STATIC, BCTC-FULL, NO-THIN, NO-JUNCTION, NO-CLDICE (35 runs). Repeat B0-FT, STATIC and BCTC-FULL for seeds 123 and 2026 (30 runs). Total 65.
- **DRIVE:** The **20 labelled training images** (not the separate official test set). For each of 5 outer folds, 12 fitting, 4 inner-validation and 4 outer-test images; B0-FT and BCTC-FULL on seeds 42, 123 and 2026. Total 30.
- Architecture: EfficientNetB2-based encoder/decoder; 11,055,122 inference parameters; 384x384 patches; tiled 384x384 inference with stride 192; stage 1 (frozen encoder) for 10 epochs, followed by 10 fine-tuning epochs; batch size 1 for controlled follow-up.
- Checkpoint and operating-threshold selection use only **inner validation**; the held-out outer fold is not used for model selection.

## Mapping of Reviewer 2 comments to executable functions

1. **Curriculum isolation / ablations:** `VARIANTS`, `create_bctc_target`, `soft_cldice`, `make_ablation_loss`, `ScheduleCallback`, `fit_single`, `train_all`; compare STATIC with BCTC-FULL and CLDICE with B0-FT.
2. **DRIVE checkpoint/threshold selection:** `make_splits`, `fit_single`, `choose_threshold`, `predict_full`; fixed fold definitions and selected thresholds in `results/`.
3. **CHASE paired uncertainty:** `load_oof`, `subject_bootstrap_delta`, `make_pair_table`; subject groups and per-eye results in `results/`.
4. **Connectivity / false bridges / FOV:** `create_roi`, `hard_topology`, `branch_break_rate`, `excess_centerline`, `save_qualitative_crops`; hard-thresholded/skeletonized evaluation is **separate** from differentiable soft skeleton loss used for training.
5. **Executable protocol and training cost:** `branch_candidates`, `branch_centers`, `create_bctc_target`, `soft_skeleton`, `predict_full`, `RuntimeMemory`, `radius_target_coverage`, `summarize_results`; time/memory, radius-target sensitivity and environment settings in `results/`.

The main code file defines two helpers named `create_bctc_target`; the later definition wraps/replaces the earlier function after the original implementation is captured. Consult the source before refactoring; this matches the executed reference implementation.

## Output files supplied

`results/all_per_eye_or_image_metrics.csv`, `results/summary_means_std.csv`, `results/CHASE_full_vs_baseline_paired_CI.csv`, `results/CHASE_cosine_vs_static_paired_CI.csv`, `results/DRIVE_full_vs_baseline_paired_CI.csv`, `results/SELECTED_THRESHOLDS_ALL_95.csv`, `results/CHASE_fold_assignments.json`, `results/DRIVE_fold_assignments.json`, `results/fold_training_time_peak_memory.csv`, `results/radius_target_map_sensitivity_NOT_PERFORMANCE.csv`, plus related tables. Qualitative crops and learning-curve figures are in `figures/`.

## Critical limitations

- Structural improvements are **not** evidence that the cosine schedule outperforms STATIC. In the adjusted comparison there was no statistically significant superiority of cosine.
- Global Dice differences were not statistically significant in the main controlled comparisons.
- This DRIVE nested five-fold follow-up **does not test** the official separate DRIVE test split.
- The thin-vessel and junction radius scan concerns *target-map geometry*, **not** segmentation accuracy after retraining with changed hyperparameters.
- The defined BreakRate is a corridor-based branch-continuity proxy; it is **not** a complete anatomical graph-topology validation or proof that no false bridges exist.
- Peak memory was recorded across sequential folds; don't claim an isolated memory overhead without clean-process benchmark runs.
- This archive contains per-eye metrics and qualitative crops, **not all original `.npz` probability arrays or model checkpoints**. Such raw files would need to be provided separately from the experiment Drive folder if required by the journal or third-party audit.
- Do **not** claim a public repository URL until the code is actually deposited and versioned. Before submission, publish this code at a permanent URL, add a tag/release identifier and update the manuscript's Code availability section.

## Reproducibility check

The code files passed `python -m py_compile` syntax checks. The models were not re-trained in preparing this transfer package; identical numeric results on a different TensorFlow/hardware platform have not been guaranteed.
