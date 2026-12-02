BCTC supplementary reviewer analyses - new experiments only.
* NO files in the original notebook or original experiment folders are modified.
* CHASE: 14 subject-grouped pairs, five outer folds, held-out test eyes untouched.
* DRIVE: new nested inner checkpoint/threshold validation; estimates can differ from paper.
* All thresholds are selected from inner validation. The matched-specificity threshold
  is estimated from a deterministic subsample of inner validation background pixels.
* Evaluation uses hard binary masks and hard skeletons AFTER applying ROI/FOV.
* clDice training uses soft 10-iteration skeletonization; it differs from hard evaluation.
* BreakRate is an explicitly defined branch-corridor connectivity measure and depends
  on a 2-px matching tolerance, branch length cutoff of 10 pixels, and branch splitting.
* ExcessCenterline measures skeleton outside dilated GT, NOT a validated bridge rate.
* Radius sensitivity table covers generated target maps, NOT segmentation performance.
* This script uses the original Code33 architecture/training and morphology generator,
  plus guard for empty masks. Runtime, TensorFlow version, stochasticity may affect
  exact reproducibility of original article values.
* The exact target generator uses skimage skeletonize, SciPy Euclidean distance,
  8-neighbor crossing number, 8-connected candidate clustering, and Python
  round() to nearest integer (ties-to-even) for junction centroid coordinates.
  Morphology targets are recomputed AFTER crop/augmentation: pixels outside a
  384x384 crop are absent; there is no context halo or artificial extrapolation.
  Empty vessel crops use all-zero morphology targets.
* CHASE ROI: mean RGB >10, scipy.ndimage.binary_closing(iterations=5,
  default cross-shaped connectivity-1 footprint), then binary_fill_holes.
* If images are isotropically resized by factor s, a reasonable STARTING
  scale conversion is r_ref'=4*s, r_j'=round(5*s), but this is NOT a validated
  hyperparameter optimum. Select any new values solely on training/inner val.
  Whether historical radii were finalized before CHASE evaluation must be
  checked against the actual original experiment logs.
* Missing/incomplete runs must not be reported as successful experiments.
* CHASE old zipped predictions, if found, are analyzed separately from newly
  controlled ablations. If no archive is present, published paired CI cannot be
  reconstructed without saved per-eye predictions.
