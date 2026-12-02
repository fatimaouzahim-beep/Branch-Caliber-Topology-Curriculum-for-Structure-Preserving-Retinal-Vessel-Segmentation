# BCTC — Colab supplementary reviewer experiments (standalone, no original notebook edits)
# Derived from notebook1.ipynb, Code 33, retaining its EfficientNetB2,
# morphology targets, losses, patch sampler, and streaming inference.
# Outputs ONLY to a new Google Drive folder; original notebook/checkpoints untouched.
# This code trains NEW experiments and never asserts that their values equal the paper.

import os, sys, gc, time, json, zipfile, math, re, csv, platform, warnings
from pathlib import Path
from collections import defaultdict
import subprocess

# Colab: install missing dependencies without upgrading TensorFlow/Keras unnecessarily.
try:
    import kagglehub
except ImportError:
    subprocess.check_call([sys.executable,'-m','pip','install','-q','kagglehub'])
    import kagglehub

import numpy as np
import pandas as pd
import tensorflow as tf
import psutil
from PIL import Image
from scipy.ndimage import (distance_transform_edt, label, center_of_mass,
    binary_dilation, binary_fill_holes, binary_closing, convolve)
from skimage.morphology import skeletonize, disk
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from tensorflow.keras import layers, Model
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy, skimage, sklearn
SCRIPT_VERSION = '1.0.0-reviewer-supplement'

# ======================== COLAB / GOOGLE DRIVE ========================
if 'google.colab' in sys.modules:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    BASE_OUT = Path('/content/drive/MyDrive/BCTC_REVIEWERS_2026')
else:
    BASE_OUT = Path('/content/BCTC_REVIEWERS_2026')
BASE_OUT.mkdir(parents=True, exist_ok=True)
OUT = BASE_OUT / 'NEW_EXPERIMENTS'
OUT.mkdir(parents=True, exist_ok=True)

# Do not edit any code paths to run: dataset auto-detected or downloaded publicly.
def find_dataset_root():
    candidates = [Path('/content/retinal-vessel-segmentation'),
        Path('/content/drive/MyDrive/retinal-vessel-segmentation'),
        Path('/content/drive/MyDrive/BCTC/retinal-vessel-segmentation'),
        Path('/kaggle/input/datasets/ipythonx/retinal-vessel-segmentation')]
    for c in candidates:
        if (c/'CHASE_DB1'/'Images').is_dir() and (c/'DRIVE'/'training'/'images').is_dir():
            return c
    print('Dataset not found locally; downloading the public dataset with kagglehub...')
    try:
        downloaded = Path(kagglehub.dataset_download('ipythonx/retinal-vessel-segmentation'))
    except Exception as exc:
        raise RuntimeError('Dataset not found. Place the Kaggle dataset in Google Drive as '
          'MyDrive/retinal-vessel-segmentation (with DRIVE/ and CHASE_DB1/) '
          'or enable Kagglehub access. Original notebooks are unchanged.') from exc
    if (downloaded/'DRIVE'/'training'/'images').is_dir() and (downloaded/'CHASE_DB1'/'Images').is_dir():
        return downloaded
    for c in downloaded.rglob('Images'):
        root = c.parent.parent
        if (root/'DRIVE'/'training'/'images').is_dir():
            return root
    raise FileNotFoundError(f'Unexpected Kaggle directory structure: {downloaded}')

ROOT = find_dataset_root()
print('Dataset:', ROOT)

# Exact primary protocol parameters from notebook1 Code 33.
PATCH_SIZE=384
STRIDE=192
TRAIN_PATCHES_PER_IMAGE=24
VAL_PATCHES_PER_IMAGE=12
BATCH_SIZE=1
STAGE1_EPOCHS=10
TOTAL_EPOCHS=20
STAGE1_LR=1e-3
STAGE2_LR=2e-5
FINE_TUNE_LAYERS=60
BASE_SEED=42
THIN_RADIUS_REF=4.0
BRANCH_RADIUS=5
LAMBDA_THIN=0.15
LAMBDA_BRANCH=0.10
LAMBDA_TOPOLOGY=0.15

# Primary ablations: original baseline, clDice alone, constant terms, full BCTC,
# and leave-one-term-out. All 7 methods use identical folds, budgets, and initial seeds.
VARIANTS = {
  'B0-FT':       (0.0, 0.0, 0.0, 'off'),
  'CLDICE':      (0.0, 0.0, 0.15, 'constant'),
  'STATIC':      (0.15, 0.10, 0.15, 'constant'),
  'BCTC-FULL':   (0.15, 0.10, 0.15, 'cosine'),
  'NO-THIN':     (0.0, 0.10, 0.15, 'cosine'),
  'NO-JUNCTION': (0.15, 0.0, 0.15, 'cosine'),
  'NO-CLDICE':   (0.15, 0.10, 0.0, 'cosine'),
}
# Robustness repeats for the 3 key comparisons (all 5 folds). Resume-safe.
MAIN_SEEDS = [42]
REPEAT_SEEDS = [123, 2026]
REPEAT_VARIANTS = ['B0-FT','STATIC','BCTC-FULL']
# Two leakage-free DRIVE variants (retrained; do NOT overwrite paper results).
DRIVE_VARIANTS = ['B0-FT','BCTC-FULL']
DRIVE_SEEDS = [42,123,2026]
N_BOOT=5000
MATCHED_SPECIFICITY=0.972
BREAK_TOLERANCE_PX=2
MIN_BRANCH_PIXELS=10

# Use native full resolution; crop and stride preserved from notebook1.
# This may take multiple Colab sessions. Completed run/fold combinations are skipped.
RUN_CHASE_ABLATIONS = True
RUN_DRIVE_CLEAN = True
RUN_PAIRED_ANALYSIS = True
RUN_FIGURES = True

try:
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu,True)
except RuntimeError:
    pass
if not tf.config.list_physical_devices('GPU'):
    print('WARNING: No GPU detected; set Colab > Runtime > Change runtime type > GPU.')

manifest = {
 'dataset_root': str(ROOT),'created':time.strftime('%Y-%m-%d %H:%M:%S'),
 'tensorflow': tf.__version__, 'python': sys.version, 'numpy':np.__version__,
 'scipy': scipy.__version__, 'scikit_image': skimage.__version__,
 'scikit_learn': sklearn.__version__, 'script_version': SCRIPT_VERSION,
 'hardware': [str(g) for g in tf.config.list_physical_devices('GPU')],
 'settings': {'patch':384,'stride':192,'batch':1,'train_patches_per_image':24,
     'val_patches_per_image':12,'stage1_epochs':10,'total_epochs':20,
     'stage1_lr':1e-3,'stage2_lr':2e-5,'fine_tune_layers':60,
     'new_ablation_fixed_training_budget':True,
     'thin_radius':4,'junction_radius':5,'soft_skel_iterations':10,
     'weights':[.15,.10,.15], 'fov_closing_iterations':5,
     'base_seed':42,'matched_specificity':MATCHED_SPECIFICITY},
 'variants':VARIANTS,'main_seeds':MAIN_SEEDS,'repeat_seeds':REPEAT_SEEDS,
 'remarks': ['New experiments, not replacements for published results',
 'Ours is a soft-clDice training loss; hard binary skeleton at evaluation',
 'DRIVE outer-test split separate from inner checkpoint/threshold validation']
}
(OUT/'environment_and_settings.json').write_text(json.dumps(manifest,indent=2,default=str))

# Loaders and components below originate from notebook1, Code 33 (verbatim unless noted).



# Original Code 33: conv_block
def conv_block(
    x,
    filters,
    name
):

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False,
        name=f"{name}_conv1"
    )(x)

    x = layers.BatchNormalization(
        name=f"{name}_bn1"
    )(x)

    x = layers.ReLU(
        name=f"{name}_relu1"
    )(x)

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False,
        name=f"{name}_conv2"
    )(x)

    x = layers.BatchNormalization(
        name=f"{name}_bn2"
    )(x)

    x = layers.ReLU(
        name=f"{name}_relu2"
    )(x)

    return x



# Original Code 33: decoder_block
def decoder_block(
    x,
    skip,
    filters,
    name
):

    x = layers.UpSampling2D(
        (2, 2),
        interpolation="bilinear"
    )(x)

    x = layers.Concatenate()(
        [x, skip]
    )

    return conv_block(
        x,
        filters,
        name
    )



# Original Code 33: build_model
def build_model():

    inputs = layers.Input(
        (384, 384, 3)
    )

    encoder = (
        tf.keras.applications.EfficientNetB2(
            include_top=False,
            weights="imagenet",
            input_tensor=inputs
        )
    )

    encoder.trainable = False


    s1 = encoder.get_layer(
        "block2a_expand_activation"
    ).output

    s2 = encoder.get_layer(
        "block3a_expand_activation"
    ).output

    s3 = encoder.get_layer(
        "block4a_expand_activation"
    ).output

    s4 = encoder.get_layer(
        "block6a_expand_activation"
    ).output


    x = encoder.output

    x = decoder_block(
        x, s4, 128, "decoder4"
    )

    x = decoder_block(
        x, s3, 96, "decoder3"
    )

    x = decoder_block(
        x, s2, 64, "decoder2"
    )

    x = decoder_block(
        x, s1, 32, "decoder1"
    )

    x = layers.UpSampling2D(
        (2, 2),
        interpolation="bilinear"
    )(x)

    x = conv_block(
        x,
        24,
        "final"
    )

    output = layers.Conv2D(
        1,
        1,
        activation="sigmoid",
        dtype="float32"
    )(x)

    model = Model(
        inputs,
        output
    )

    return model, encoder



# Original Code 33: enable_finetuning
def enable_finetuning(
    encoder
):

    encoder.trainable = True

    for layer in encoder.layers:

        layer.trainable = False


    for layer in encoder.layers[
        -FINE_TUNE_LAYERS:
    ]:

        if not isinstance(
            layer,
            layers.BatchNormalization
        ):

            layer.trainable = True



# Original Code 33: soft_dice
def soft_dice(
    y_true,
    y_pred
):

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    y_pred = tf.cast(
        y_pred,
        tf.float32
    )

    intersection = tf.reduce_sum(
        y_true * y_pred
    )

    return (
        2.0 * intersection + 1e-6
    ) / (
        tf.reduce_sum(y_true)
        +
        tf.reduce_sum(y_pred)
        +
        1e-6
    )



# Original Code 33: branch_candidates
def branch_candidates(
    skeleton
):

    s = (
        skeleton > 0
    ).astype(np.uint8)

    p = np.pad(
        s,
        1
    )

    n = [
        p[:-2, 1:-1],
        p[:-2, 2:],
        p[1:-1, 2:],
        p[2:, 2:],
        p[2:, 1:-1],
        p[2:, :-2],
        p[1:-1, :-2],
        p[:-2, :-2]
    ]

    transitions = np.zeros_like(
        s,
        dtype=np.float32
    )

    for i in range(8):

        transitions += np.abs(
            n[i].astype(np.int16)
            -
            n[(i + 1) % 8].astype(
                np.int16
            )
        )

    cn = transitions / 2.0

    return (
        (s == 1)
        &
        (cn >= 3)
    ).astype(np.uint8)



# Original Code 33: branch_centers
def branch_centers(
    skeleton
):

    candidates = branch_candidates(
        skeleton
    )

    components, n = label(
        candidates,
        structure=np.ones(
            (3, 3),
            dtype=np.uint8
        )
    )

    centers = np.zeros_like(
        candidates
    )

    if n == 0:

        return centers


    locations = center_of_mass(
        candidates,
        components,
        range(1, n + 1)
    )


    for loc in locations:

        if np.isnan(loc[0]):
            continue

        y = np.clip(
            int(round(loc[0])),
            0,
            centers.shape[0] - 1
        )

        x = np.clip(
            int(round(loc[1])),
            0,
            centers.shape[1] - 1
        )

        centers[y, x] = 1


    return centers



# Original Code 33: create_bctc_target
def create_bctc_target(
    mask
):

    vessel = (
        mask > 0
    ).astype(np.float32)

    skeleton = skeletonize(
        vessel > 0
    )


    # --------------------------------------------------------
    # CALIBER / THIN-VESSEL MAP
    # --------------------------------------------------------

    radius = distance_transform_edt(
        vessel > 0
    )

    skeleton_radius = (
        radius
        *
        skeleton.astype(np.float32)
    )


    _, indices = distance_transform_edt(
        ~skeleton,
        return_indices=True
    )


    local_radius = skeleton_radius[
        indices[0],
        indices[1]
    ]

    local_radius *= vessel


    thin = (
        1.0
        -
        np.clip(
            local_radius
            /
            THIN_RADIUS_REF,
            0,
            1
        )
    )

    thin *= vessel


    # --------------------------------------------------------
    # BRANCH MAP
    # --------------------------------------------------------

    centers = branch_centers(
        skeleton
    )

    branch = binary_dilation(
        centers > 0,
        structure=disk(
            BRANCH_RADIUS
        )
    ).astype(np.float32)

    branch *= vessel


    return np.stack(
        [
            vessel,
            thin.astype(np.float32),
            branch
        ],
        axis=-1
    ).astype(np.float32)



# Original Code 33: soft_erode
def soft_erode(x):

    p1 = -tf.nn.max_pool2d(
        -x,
        (3, 1),
        1,
        "SAME"
    )

    p2 = -tf.nn.max_pool2d(
        -x,
        (1, 3),
        1,
        "SAME"
    )

    return tf.minimum(
        p1,
        p2
    )



# Original Code 33: soft_dilate
def soft_dilate(x):

    return tf.nn.max_pool2d(
        x,
        3,
        1,
        "SAME"
    )



# Original Code 33: soft_open
def soft_open(x):

    return soft_dilate(
        soft_erode(x)
    )



# Original Code 33: soft_skeleton
def soft_skeleton(
    x,
    iterations=10
):

    opened = soft_open(x)

    skeleton = tf.nn.relu(
        x - opened
    )


    for _ in range(
        iterations
    ):

        x = soft_erode(x)

        opened = soft_open(x)

        delta = tf.nn.relu(
            x - opened
        )

        skeleton += tf.nn.relu(
            delta
            -
            skeleton * delta
        )


    return skeleton



# Original Code 33: soft_cldice
def soft_cldice(
    y_true,
    y_pred
):

    s_true = soft_skeleton(
        y_true
    )

    s_pred = soft_skeleton(
        y_pred
    )


    tprec = (
        tf.reduce_sum(
            s_pred * y_true
        )
        + 1e-6
    ) / (
        tf.reduce_sum(
            s_pred
        )
        + 1e-6
    )


    tsens = (
        tf.reduce_sum(
            s_true * y_pred
        )
        + 1e-6
    ) / (
        tf.reduce_sum(
            s_true
        )
        + 1e-6
    )


    return (
        2.0
        *
        tprec
        *
        tsens
        + 1e-6
    ) / (
        tprec
        +
        tsens
        + 1e-6
    )



# Original Code 33: create_roi
def create_roi(image):

    brightness = (
        image.astype(np.float32)
        .mean(axis=-1)
    )

    roi = brightness > 10.0

    roi = binary_closing(
        roi,
        iterations=5
    )

    roi = binary_fill_holes(
        roi
    )

    return roi.astype(np.uint8)



# Original Code 33: load_image
def load_image(path):

    return np.asarray(
        Image.open(path).convert("RGB"),
        dtype=np.uint8
    )



# Original Code 33: load_mask
def load_mask(path):

    mask = np.asarray(
        Image.open(path)
    )

    if mask.ndim == 3:
        mask = mask[..., 0]

    return (
        mask > 0
    ).astype(np.uint8)



# Original Code 33: build_cache
def build_cache(
    samples
):

    cache = {}

    for sample in samples:

        image = load_image(
            sample["image"]
        )

        mask = load_mask(
            sample["gt"]
        )

        roi = create_roi(
            image
        )

        cache[
            sample["id"]
        ] = (
            image,
            mask,
            roi
        )

    return cache



# Original Code 33: make_patch_plan
def make_patch_plan(
    samples,
    cache,
    n_per_image,
    seed
):

    rng = np.random.default_rng(
        seed
    )

    plan = []


    for sample in samples:

        image, mask, roi = (
            cache[
                sample["id"]
            ]
        )

        h, w = mask.shape

        n = 0

        attempts = 0


        while n < n_per_image:

            attempts += 1

            if attempts > 50000:

                raise RuntimeError(
                    "Patch sampling failed: "
                    + sample["id"]
                )


            y = int(
                rng.integers(
                    0,
                    h - PATCH_SIZE + 1
                )
            )

            x = int(
                rng.integers(
                    0,
                    w - PATCH_SIZE + 1
                )
            )


            roi_patch = roi[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]


            if roi_patch.mean() < 0.65:
                continue


            plan.append(
                (
                    sample["id"],
                    y,
                    x
                )
            )

            n += 1


    return plan



# Original Code 33: PatchSequence
class PatchSequence(
    tf.keras.utils.Sequence
):

    def __init__(
        self,
        cache,
        plan,
        method,
        augment,
        seed,
        shuffle
    ):

        super().__init__()

        self.cache = cache

        self.plan = list(
            plan
        )

        self.method = method

        self.augment = augment

        self.seed = seed

        self.shuffle = shuffle

        self.epoch = 0

        self.order = np.arange(
            len(self.plan)
        )

        self.on_epoch_end()


    def __len__(self):

        return int(
            np.ceil(
                len(self.plan)
                /
                BATCH_SIZE
            )
        )


    def __getitem__(
        self,
        batch_index
    ):

        start = (
            batch_index
            *
            BATCH_SIZE
        )

        end = min(
            start + BATCH_SIZE,
            len(self.plan)
        )


        indices = self.order[
            start:end
        ]


        X = []

        Y = []


        for j, idx in enumerate(
            indices
        ):

            image_id, y, x = (
                self.plan[idx]
            )


            image, mask, _ = (
                self.cache[
                    image_id
                ]
            )


            image_patch = (
                image[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ]
                .copy()
            )


            mask_patch = (
                mask[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ]
                .copy()
            )


            # --------------------------------------------
            # Deterministic augmentation
            # --------------------------------------------

            if self.augment:

                rng = np.random.default_rng(
                    self.seed
                    +
                    self.epoch
                    * 100000
                    +
                    batch_index
                    * 100
                    +
                    j
                )


                if rng.random() > 0.5:

                    image_patch = np.fliplr(
                        image_patch
                    )

                    mask_patch = np.fliplr(
                        mask_patch
                    )


                if rng.random() > 0.5:

                    image_patch = np.flipud(
                        image_patch
                    )

                    mask_patch = np.flipud(
                        mask_patch
                    )


                k = int(
                    rng.integers(
                        0,
                        4
                    )
                )


                image_patch = np.rot90(
                    image_patch,
                    k
                ).copy()


                mask_patch = np.rot90(
                    mask_patch,
                    k
                ).copy()


            X.append(
                image_patch.astype(
                    np.float32
                )
            )


            if self.method == "B8":

                # Generated ONLY for this current patch
                target = (
                    create_bctc_target(
                        mask_patch
                    )
                )

            else:

                target = (
                    mask_patch[
                        ...,
                        None
                    ]
                    .astype(
                        np.float32
                    )
                )


            Y.append(
                target
            )


        return (
            np.asarray(
                X,
                dtype=np.float32
            ),
            np.asarray(
                Y,
                dtype=np.float32
            )
        )


    def on_epoch_end(self):

        if self.shuffle:

            rng = np.random.default_rng(
                self.seed
                +
                self.epoch
            )

            rng.shuffle(
                self.order
            )

        self.epoch += 1



# Original Code 33: positions
def positions(length):

    p = list(
        range(
            0,
            length - PATCH_SIZE + 1,
            STRIDE
        )
    )

    last = length - PATCH_SIZE

    if p[-1] != last:

        p.append(last)

    return p



# Original Code 33: predict_full
def predict_full(
    image,
    model
):

    h, w, _ = image.shape

    ys = positions(h)
    xs = positions(w)


    prob_sum = np.zeros(
        (h, w),
        dtype=np.float32
    )

    counter = np.zeros(
        (h, w),
        dtype=np.float32
    )


    for y in ys:

        for x in xs:

            patch = (
                image[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ]
                .astype(np.float32)
            )


            pred = model(
                patch[
                    None,
                    ...
                ],
                training=False
            ).numpy()[
                0,
                ...,
                0
            ]


            prob_sum[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] += pred


            counter[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] += 1


    return (
        prob_sum
        /
        np.maximum(
            counter,
            1e-8
        )
    )



# Original Code 33: choose_threshold
def choose_threshold(
    records
):

    gt_all = []

    prob_all = []


    for r in records:

        roi = r["roi"] > 0

        gt_all.append(
            r["gt"][roi]
        )

        prob_all.append(
            r["prob"][roi]
        )


    gt = np.concatenate(
        gt_all
    )

    prob = np.concatenate(
        prob_all
    )


    def score(t):

        pred = prob >= t

        intersection = np.sum(
            (gt == 1)
            &
            pred
        )

        return (
            2 * intersection
            /
            (
                np.sum(gt == 1)
                +
                np.sum(pred)
                +
                1e-8
            )
        )


    coarse = np.arange(
        0.20,
        0.801,
        0.01
    )

    c = np.asarray([
        score(t)
        for t in coarse
    ])


    best = coarse[
        np.argmax(c)
    ]


    fine = np.arange(
        max(
            0.01,
            best - 0.02
        ),
        min(
            0.99,
            best + 0.02
        )
        + 0.0001,
        0.001
    )


    f = np.asarray([
        score(t)
        for t in fine
    ])


    return float(
        fine[
            np.argmax(f)
        ]
    )

# ====================== SAFETY / REFERENCE TARGETS ======================
_original_create_bctc_target = create_bctc_target
def create_bctc_target(mask):
    """Original target generator, with explicit empty-foreground guard."""
    if not np.any(mask):
        return np.zeros((mask.shape[0],mask.shape[1],3),dtype=np.float32)
    return _original_create_bctc_target(mask)

# ============================== DATASETS ===============================
def chase_samples():
    image_dir=ROOT/'CHASE_DB1'/'Images'
    mask_dir=ROOT/'CHASE_DB1'/'Masks'
    rows=[]
    for img in sorted(image_dir.glob('*.jpg')):
        gt=mask_dir/f'{img.stem}_1stHO.png'
        if not gt.exists(): raise FileNotFoundError(gt)
        rows.append(dict(id=img.stem,subject=re.sub(r'[LR]$','',img.stem,flags=re.I),image=img,gt=gt))
    if len(rows)!=28 or len(set(r['subject'] for r in rows))!=14:
        raise RuntimeError(f'CHASE must contain 28 eyes/14 subjects, found {len(rows)} eyes')
    return rows

def drive_samples():
    root=ROOT/'DRIVE'/'training'; rows=[]
    for img in sorted((root/'images').glob('*_training.tif')):
        i=img.name.replace('_training.tif','')
        gt=root/'1st_manual'/f'{i}_manual1.gif'
        fov=root/'mask'/f'{i}_training_mask.gif'
        if not gt.exists() or not fov.exists(): raise FileNotFoundError(f'{gt} or {fov}')
        rows.append(dict(id=i,subject=i,image=img,gt=gt,fov=fov))
    if len(rows)!=20: raise RuntimeError(f'DRIVE must contain 20 training images, found {len(rows)}')
    return rows

ALL_DATA={'CHASE':chase_samples(), 'DRIVE':drive_samples()}

# Code 33: CHASE GroupKFold(5), GroupShuffleSplit test_size=0.20, random_state=1000+fold.
# For DRIVE ONLY, we create a new inner validation from the 16 images in each
# KFold outer-training partition. The 4 held-out outer-test images are not used
# for checkpoint selection or threshold tuning (unlike the original experiment).
def make_splits(dataset,samples):
    samples_array=np.asarray(samples,dtype=object)
    splits=[]
    if dataset=='CHASE':
        groups=np.asarray([r['subject'] for r in samples])
        outer_iter=GroupKFold(n_splits=5).split(samples_array,groups=groups)
    else:
        outer_iter=KFold(n_splits=5,shuffle=True,random_state=42).split(samples_array)
    for fold,(outer_train,test) in enumerate(outer_iter,start=1):
        if dataset=='CHASE':
            inner=GroupShuffleSplit(n_splits=1,test_size=0.20,random_state=1000+fold)
            fit_local,val_local=next(inner.split(outer_train,groups=groups[outer_train]))
            fit,val=outer_train[fit_local],outer_train[val_local]
        else:
            fit,val=train_test_split(outer_train,test_size=.25,random_state=1000+fold,shuffle=True)
        assert set(fit).isdisjoint(val) and set(fit).isdisjoint(test) and set(val).isdisjoint(test)
        if dataset=='CHASE':
            assert set(samples[i]['subject'] for i in fit).isdisjoint(samples[i]['subject'] for i in val)
            assert set(samples[i]['subject'] for i in test).isdisjoint(samples[i]['subject'] for i in val)
        splits.append(dict(fold=fold,fit=np.asarray(fit),val=np.asarray(val),test=np.asarray(test)))
    return splits

SPLITS_BY_DATA={d:make_splits(d,rows) for d,rows in ALL_DATA.items()}
for dataset,folds in SPLITS_BY_DATA.items():
    contents=[]
    for s in folds:
        contents.append({ 'fold':s['fold'],**{key:[ALL_DATA[dataset][int(i)]['id'] for i in s[key]]
                                                for key in ['fit','val','test']}})
    (OUT/f'{dataset}_fold_assignments.json').write_text(json.dumps(contents,indent=2))
    print(dataset,'folds:',[(s['fold'],len(s['fit']),len(s['val']),len(s['test'])) for s in folds])

# ========================== LOSS ABLATIONS =============================
def validation_dice(y_true,y_pred):
    return soft_dice(tf.cast(y_true[...,:1],tf.float32),tf.cast(y_pred,tf.float32))

def make_ablation_loss(variant, alpha_var):
    """Same equations and weights as notebook1 Code33; only a term/schedule changes."""
    thin_w,branch_w,top_w,_ = VARIANTS[variant]
    def loss(packed,pred):
        packed=tf.cast(packed,tf.float32)
        pred=tf.cast(pred,tf.float32)
        gt=packed[...,:1]
        p=tf.clip_by_value(pred,1e-6,1.-1e-6)
        bce=tf.reduce_mean(-(gt*tf.math.log(p)+(1.-gt)*tf.math.log(1.-p)))
        dice_loss=1.0-soft_dice(gt,pred)
        term=tf.constant(0.,tf.float32)
        if thin_w:
            thin=packed[...,1:2]*gt
            term=term+thin_w*(tf.reduce_sum(thin*(1.-pred))/(tf.reduce_sum(thin)+1e-6))
        if branch_w:
            branch=packed[...,2:3]*gt
            term=term+branch_w*(tf.reduce_sum(branch*(1.-pred))/(tf.reduce_sum(branch)+1e-6))
        if top_w:
            term=term+top_w*(1.0-soft_cldice(gt,pred))
        return bce+dice_loss+alpha_var*term
    return loss

class ScheduleCallback(tf.keras.callbacks.Callback):
    def __init__(self,alpha_var,schedule):
        super().__init__()
        self.alpha_var=alpha_var
        self.schedule=schedule
    def on_epoch_begin(self,epoch,logs=None):
        if self.schedule=='cosine':
            alpha=.5*(1.-np.cos(np.pi*(epoch+1)/TOTAL_EPOCHS))
        elif self.schedule=='constant': alpha=1.
        else: alpha=0.
        self.alpha_var.assign(float(alpha))

class RuntimeMemory(tf.keras.callbacks.Callback):
    """Process RSS and TensorFlow allocator high-water mark; peak memory is approximate."""
    def __init__(self):
        super().__init__()
        self.max_rss_gib=0.; self.max_gpu_gib=None; self.t0=None
    def on_train_begin(self,logs=None): self.t0=time.monotonic()
    def on_epoch_end(self,epoch,logs=None):
        rss=psutil.Process(os.getpid()).memory_info().rss/1024**3
        self.max_rss_gib=max(self.max_rss_gib,rss)
        try:
            peak=tf.config.experimental.get_memory_info('GPU:0')['peak']/1024**3
            self.max_gpu_gib=max(self.max_gpu_gib or 0.,peak)
        except (ValueError,RuntimeError): pass

# Save full-resolution probability maps, checkpoints, training histories in NEW folder.
def work_dir(dataset,variant,seed,fold):
    return OUT/dataset/variant/f'seed_{seed}'/f'fold_{fold}'

def trained_done(dataset,variant,seed,fold,ids):
    wd=work_dir(dataset,variant,seed,fold)
    return (wd/'DONE.json').exists() and all((wd/f'{i}.npz').exists() for i in ids)

# Code 33's patch sampler reads PATCH_SIZE, BATCH_SIZE, and
# create_bctc_target from this independent script.
def fit_single(dataset,variant,seed,split):
    samples=ALL_DATA[dataset]; fold=int(split['fold'])
    wd=work_dir(dataset,variant,seed,fold); wd.mkdir(parents=True,exist_ok=True)
    test_ids=[samples[int(i)]['id'] for i in split['test']]
    if trained_done(dataset,variant,seed,fold,test_ids):
        print('SKIP (already saved):',dataset,variant,seed,fold)
        return
    print('\n'+'='*80+'\nTRAIN',dataset,variant,'seed',seed,'fold',fold,'\n'+'='*80)
    tf.keras.backend.clear_session(); gc.collect()
    try: tf.config.experimental.reset_memory_stats('GPU:0')
    except (ValueError,RuntimeError): pass
    fold_seed=int(seed)+fold*100
    tf.keras.utils.set_random_seed(fold_seed)
    np.random.seed(fold_seed)
    fit_samples=[samples[int(i)] for i in split['fit']]
    val_samples=[samples[int(i)] for i in split['val']]
    test_samples=[samples[int(i)] for i in split['test']]
    cache=build_cache(fit_samples+val_samples)
    if dataset=='DRIVE':
        # DRIVE official FOV is evaluation mask, not a patch rejection criterion.
        # Use ROI=1 for sampling to avoid introducing CHASE-only selection bias.
        for item in fit_samples+val_samples:
            img,mask,_=cache[item['id']]
            cache[item['id']]=(img,mask,np.ones_like(mask,dtype=np.uint8))
    fit_plan=make_patch_plan(fit_samples,cache,TRAIN_PATCHES_PER_IMAGE,1000+fold)
    val_plan=make_patch_plan(val_samples,cache,VAL_PATCHES_PER_IMAGE,2000+fold)
    packed='B0' if variant=='B0-FT' else 'B8'
    train_seq=PatchSequence(cache,fit_plan,packed,True,fold_seed,True)
    val_seq=PatchSequence(cache,val_plan,packed,False,fold_seed+1,False)
    model,encoder=build_model()
    nparams=model.count_params()
    if nparams!=11055122: print('WARNING: parameter count differs from paper:',nparams)
    alpha_var=tf.Variable(0.,trainable=False,dtype=tf.float32)
    sched=VARIANTS[variant][3]
    loss=make_ablation_loss(variant,alpha_var)
    start=time.monotonic(); mem=RuntimeMemory()

    stage1=wd/'stage1.weights.h5'
    stage2=wd/'stage2.weights.h5'
    def callbacks(stage,checkpoint):
        c=[ScheduleCallback(alpha_var,sched),mem,
           tf.keras.callbacks.ModelCheckpoint(str(checkpoint),monitor='val_validation_dice',
                                mode='max',save_best_only=True,save_weights_only=True),
           tf.keras.callbacks.ReduceLROnPlateau(monitor='val_validation_dice',mode='max',
                                      factor=.5,patience=3,min_lr=1e-6 if stage==1 else 1e-7),
           tf.keras.callbacks.CSVLogger(str(wd/f'learning_stage{stage}.csv'))]
        # No early stopping in NEW ablations: exactly 10+10 epochs for all methods.
        return c

    model.compile(optimizer=tf.keras.optimizers.Adam(STAGE1_LR),loss=loss,metrics=[validation_dice])
    model.fit(train_seq,validation_data=val_seq,epochs=STAGE1_EPOCHS,
              callbacks=callbacks(1,stage1),verbose=2)
    model.load_weights(stage1)
    enable_finetuning(encoder)
    model.compile(optimizer=tf.keras.optimizers.Adam(STAGE2_LR),loss=loss,metrics=[validation_dice])
    model.fit(train_seq,validation_data=val_seq,initial_epoch=STAGE1_EPOCHS,
              epochs=TOTAL_EPOCHS,callbacks=callbacks(2,stage2),verbose=2)
    model.load_weights(stage2)
    train_seconds=time.monotonic()-start

    # Inner validation only determines the threshold (same procedure as Code 33).
    inner=[]
    for sample in val_samples:
        img,gt,_=cache[sample['id']]
        roi = load_mask(sample['fov']).astype(bool) if dataset=='DRIVE' else create_roi(img).astype(bool)
        inner.append(dict(gt=gt,roi=roi,prob=predict_full(img,model)))
    threshold=choose_threshold(inner)
    print('Selected threshold (inner only):',round(threshold,3))
    del inner

    # A separate inner threshold targets comparable specificity across methods.
    inner_pixels_gt=[]; inner_pixels_prob=[]
    for sample in val_samples:
        img,gt,_=cache[sample['id']]
        roi = load_mask(sample['fov']).astype(bool) if dataset=='DRIVE' else create_roi(img).astype(bool)
        prob=predict_full(img,model)
        # To reduce memory: sample a fixed grid of FOV pixels, uniformly per image.
        yy,xx=np.where(roi)
        take=np.arange(0,len(yy),max(1,int(np.ceil(len(yy)/120000))))
        inner_pixels_gt.append(gt[yy[take],xx[take]])
        inner_pixels_prob.append(prob[yy[take],xx[take]])
    inner_gt=np.concatenate(inner_pixels_gt).astype(bool)
    inner_prob=np.concatenate(inner_pixels_prob)
    bg=inner_prob[~inner_gt]
    spec_threshold=float(np.quantile(bg,MATCHED_SPECIFICITY)) if len(bg) else threshold
    del inner_gt,inner_prob,inner_pixels_gt,inner_pixels_prob,bg

    # Retain all outer-test predictions; no access to test labels in selection.
    for sample in test_samples:
        image=load_image(sample['image'])
        prob=predict_full(image,model)
        np.savez_compressed(wd/f'{sample["id"]}.npz',probability=prob.astype(np.float16),
                   threshold=np.float32(threshold),spec_threshold=np.float32(spec_threshold),
                   fold=np.int32(fold),seed=np.int32(seed))
        del image,prob
        gc.collect()
    report=dict(dataset=dataset,variant=variant,seed=seed,fold=fold,
           training_seconds=round(train_seconds,2),
           peak_process_rss_gib=round(mem.max_rss_gib,3),
           peak_tf_gpu_alloc_gib=round(mem.max_gpu_gib,3) if mem.max_gpu_gib is not None else None,
           threshold=threshold,matched_specificity_threshold=spec_threshold,
           fit_ids=[r['id'] for r in fit_samples],val_ids=[r['id'] for r in val_samples],
           test_ids=test_ids,model_parameters=nparams)
    (wd/'DONE.json').write_text(json.dumps(report,indent=2))
    del model,encoder,train_seq,val_seq,cache,fit_plan,val_plan
    tf.keras.backend.clear_session(); gc.collect()

# ============================ TRAINING PLAN ===========================
def train_all():
    # Each experiment saves independently, so Colab can be restarted safely.
    if RUN_CHASE_ABLATIONS:
        tasks=[(v,s) for v in VARIANTS for s in MAIN_SEEDS]
        tasks += [(v,s) for v in REPEAT_VARIANTS for s in REPEAT_SEEDS]
        for variant,seed in tasks:
            for split in SPLITS_BY_DATA['CHASE']:
                fit_single('CHASE',variant,seed,split)
    if RUN_DRIVE_CLEAN:
        for variant in DRIVE_VARIANTS:
            for seed in DRIVE_SEEDS:
                for split in SPLITS_BY_DATA['DRIVE']:
                    fit_single('DRIVE',variant,seed,split)

# ================== EVALUATION: HARD SKELETONS ========================
def calc_metrics(gt,prob,threshold,roi):
    """Pixel-level metrics strictly inside FOV/ROI; threshold from inner validation."""
    g=np.asarray(gt[roi],dtype=bool)
    p=np.asarray(prob[roi],dtype=np.float32)
    pred=p>=threshold
    tp=int(np.count_nonzero(g & pred)); tn=int(np.count_nonzero(~g & ~pred))
    fp=int(np.count_nonzero(~g & pred)); fn=int(np.count_nonzero(g & ~pred))
    d=2*tp+fp+fn; union=tp+fp+fn
    result={'Dice':2*tp/d if d else 1., 'IoU':tp/union if union else 1.,
        'Sensitivity':tp/(tp+fn) if tp+fn else np.nan,
        'Specificity':tn/(tn+fp) if tn+fp else np.nan,
        'Precision':tp/(tp+fp) if tp+fp else np.nan,
        'Accuracy':(tp+tn)/(tp+tn+fp+fn) if tp+tn+fp+fn else np.nan}
    result['ROC_AUC']=roc_auc_score(g,p) if np.unique(g).size>1 else np.nan
    result['PR_AUC']=average_precision_score(g,p) if np.unique(g).size>1 else np.nan
    return result

def hard_topology(gt,pred,roi):
    """Binary masks are clipped by FOV BEFORE skeletonization; no soft skeleton in scoring."""
    g=np.asarray(gt,dtype=bool)&roi
    p=np.asarray(pred,dtype=bool)&roi
    sgt=skeletonize(g)
    sp=skeletonize(p)
    tprec=np.count_nonzero(sp&g)/(np.count_nonzero(sp)+1e-8)
    tsens=np.count_nonzero(sgt&p)/(np.count_nonzero(sgt)+1e-8)
    cd=2*tprec*tsens/(tprec+tsens+1e-8)
    return {'clDice':cd,'TopologyPrecision':tprec,'TopologySensitivity':tsens}

def branch_break_rate(gt,pred,roi,tolerance=2,min_length=10):
    """Operational reference-branch break rate (not a graph-edit-distance score).
    Extract 8-connected reference skeleton segments after removing degree>=3
    junction pixels. A branch counts as connected when one 8-connected predicted
    vessel component, restricted to a tolerance-wide corridor, touches both end
    neighborhoods. Branches shorter than min_length and loops are excluded.
    This directly tests continuity ALONG reference branches, unlike Tsens.
    """
    g=np.asarray(gt,dtype=bool)&roi
    p=np.asarray(pred,dtype=bool)&roi
    sg=skeletonize(g)
    neighborhood=np.ones((3,3),dtype=np.int16);neighborhood[1,1]=0
    degree=convolve(sg.astype(np.int16),neighborhood,mode='constant',cval=0)
    sections=sg&(degree<3)
    marked,n=label(sections,structure=np.ones((3,3),dtype=np.uint8))
    bboxes=__import__('scipy').ndimage.find_objects(marked)
    eligible=0; broken=0; covered=[]
    for nidx,bbox in enumerate(bboxes,start=1):
        if bbox is None: continue
        local=(marked[bbox]==nidx)
        yy,xx=np.where(local)
        if len(yy)<min_length: continue
        deg_local=convolve(local.astype(np.int16),neighborhood,mode='constant',cval=0)
        ends=np.column_stack(np.where(local&(deg_local<=1)))
        if len(ends)<2: continue
        # choose pair of farthest endpoints (handles noisy multi-tip branch regions)
        if len(ends)>64: ends=ends[::max(1,len(ends)//64)][:64]
        distances=((ends[:,None,:]-ends[None,:,:])**2).sum(axis=-1)
        a,b=np.unravel_index(np.argmax(distances),distances.shape)
        e1,e2=ends[a],ends[b]
        if np.array_equal(e1,e2): continue
        eligible+=1
        y0=max(0,bbox[0].start-tolerance-2);y1=min(g.shape[0],bbox[0].stop+tolerance+2)
        x0=max(0,bbox[1].start-tolerance-2);x1=min(g.shape[1],bbox[1].stop+tolerance+2)
        ref_patch=(marked[y0:y1,x0:x1]==nidx)
        corridor=binary_dilation(ref_patch,structure=disk(tolerance))
        predicted_inside=p[y0:y1,x0:x1]&corridor
        comps,_=label(predicted_inside,structure=np.ones((3,3),dtype=np.uint8))
        yoff=bbox[0].start-y0; xoff=bbox[1].start-x0
        ay,ax=map(int,e1+[yoff,xoff]); by,bx=map(int,e2+[yoff,xoff])
        def neighboring_labels(y,x):
            e=np.zeros(predicted_inside.shape,dtype=bool)
            e[y,x]=True
            e=binary_dilation(e,structure=disk(tolerance))
            return set(np.unique(comps[e]))-{0}
        connected=bool(neighboring_labels(ay,ax)&neighboring_labels(by,bx))
        if not connected: broken+=1
        covered.append(float(np.count_nonzero(ref_patch&predicted_inside))/max(1,int(ref_patch.sum())))
    return dict(BreakRate=broken/eligible if eligible else np.nan,
                NBranches=eligible,NBroken=broken,
                BranchCoverage=np.mean(covered) if covered else np.nan)

def excess_centerline(gt,pred,roi,tolerance=2):
    """Proxy for off-reference centerline; do NOT call it false-bridge rate."""
    g=gt.astype(bool)&roi; p=pred.astype(bool)&roi
    sp=skeletonize(p)
    allowed=binary_dilation(g,structure=disk(tolerance))
    return float(np.count_nonzero(sp&~allowed)/(np.count_nonzero(sp)+1e-8))

def structural_region_recovery(gt,pred,roi):
    """Sensitivity on full-resolution morphology-derived thin/junction target pixels."""
    clean=(gt.astype(bool)&roi).astype(np.uint8)
    packed=create_bctc_target(clean)
    thin=packed[...,1]>.5
    junction=packed[...,2]>.5
    return {'ThinRecovery':float(np.count_nonzero(pred&thin)/(np.count_nonzero(thin)+1e-8)),
            'JunctionRecovery':float(np.count_nonzero(pred&junction)/(np.count_nonzero(junction)+1e-8)),
            'ThinPixels':int(thin.sum()),'JunctionPixels':int(junction.sum())}

def load_oof(dataset,variant,seed):
    samples=ALL_DATA[dataset]; rows=[]
    for split in SPLITS_BY_DATA[dataset]:
        fold=split['fold']; wd=work_dir(dataset,variant,seed,fold)
        if not (wd/'DONE.json').exists(): return []
        for i in split['test']:
            sample=samples[int(i)]; pf=wd/f'{sample["id"]}.npz'
            if not pf.exists():return []
            with np.load(pf) as raw:
                prob=raw['probability'].astype(np.float32)
                threshold=float(raw['threshold'])
                matched_t=float(raw['spec_threshold'])
            image=load_image(sample['image'])
            gt=load_mask(sample['gt'])
            roi=(load_mask(sample['fov']).astype(bool) if dataset=='DRIVE'
                 else create_roi(image).astype(bool))
            if prob.shape!=gt.shape: raise ValueError(f'Shape mismatch {sample["id"]}')
            pred=(prob>=threshold)&roi
            m=calc_metrics(gt,prob,threshold,roi)
            m.update(hard_topology(gt,pred,roi))
            m.update(structural_region_recovery(gt,pred,roi))
            m.update(branch_break_rate(gt,pred,roi,BREAK_TOLERANCE_PX,MIN_BRANCH_PIXELS))
            m['ExcessCenterline']=excess_centerline(gt,pred,roi)
            m['MatchedSensitivity']=calc_metrics(gt,prob,matched_t,roi)['Sensitivity']
            m['MatchedSpecificity']=calc_metrics(gt,prob,matched_t,roi)['Specificity']
            m.update(dict(dataset=dataset,variant=variant,seed=seed,fold=fold,
                         id=sample['id'],subject=sample['subject'],threshold=threshold,
                         matched_threshold=matched_t))
            rows.append(m)
            del image,gt,roi,prob,pred
    return rows

# Historical CHASE zip is READ-ONLY and is ONLY an additional analysis;
# it must never be mixed into controlled NEW ablation comparisons.
def locate_historical_chase():
    locations=[Path('/content/drive/MyDrive/CHASE_B0FT_B8_COMPLETE.zip'),
              Path('/content/drive/MyDrive/BCTC/CHASE_B0FT_B8_COMPLETE.zip'),
              Path('/content/drive/MyDrive/CHASE_B0FT_B8_MEMORY_SAFE'),
              Path('/content/CHASE_B0FT_B8_MEMORY_SAFE')]
    # Also check user-created Drive subfolders, without altering them.
    drive_root=Path('/content/drive/MyDrive')
    if drive_root.exists() and not any(x.exists() for x in locations):
        for found in drive_root.glob('*/CHASE_B0FT_B8_COMPLETE.zip'):
            locations.append(found)
        for found in drive_root.glob('*/*/CHASE_B0FT_B8_COMPLETE.zip'):
            locations.append(found)
    for p in locations:
        if p.exists():
            if p.is_file():
                extract_to=OUT/'HISTORICAL_CHASE_READONLY_COPY'
                marker=extract_to/'.unpacked'
                if not marker.exists():
                    extract_to.mkdir(parents=True,exist_ok=True)
                    with zipfile.ZipFile(p) as zipf:
                        for member in zipf.infolist():
                            target=(extract_to/member.filename).resolve()
                            if not str(target).startswith(str(extract_to.resolve())+os.sep):
                                raise ValueError('Invalid ZIP member path')
                        zipf.extractall(extract_to)
                    marker.write_text('Historical archive copy; untouched original.')
                candidates=list(extract_to.rglob('B0-FT/fold_1/DONE.npz'))
                if candidates:return candidates[0].parent.parent.parent
            else:
                return p
    return None

def historical_chase_analysis():
    root=locate_historical_chase()
    if root is None:
        print('No historical CHASE archive in standard Drive folders: skipping historical analysis.')
        return
    print('Historical CHASE outputs:',root)
    rows=[]
    for variant in ['B0-FT','B8-BCTC']:
        for fold in range(1,6):
            folder=root/variant/f'fold_{fold}'
            if not (folder/'DONE.npz').exists():
                print('Incomplete historical outputs; skipping:',folder);return
            with np.load(folder/'DONE.npz') as d: ids=[str(x) for x in d['test_ids']]
            for sid in ids:
                match=[x for x in ALL_DATA['CHASE'] if x['id']==sid]
                if len(match)!=1:raise ValueError(f'Unrecognized historic ID {sid}')
                sample=match[0]
                with np.load(folder/f'{sid}.npz') as d:
                    prob=d['probability'].astype(np.float32)
                    t=float(d['threshold'])
                im=load_image(sample['image']);gt=load_mask(sample['gt']);roi=create_roi(im).astype(bool)
                pred=(prob>=t)&roi
                m=calc_metrics(gt,prob,t,roi)
                m.update(hard_topology(gt,pred,roi))
                m.update(structural_region_recovery(gt,pred,roi))
                m.update(branch_break_rate(gt,pred,roi,BREAK_TOLERANCE_PX,MIN_BRANCH_PIXELS))
                m['ExcessCenterline']=excess_centerline(gt,pred,roi)
                m.update(id=sid,subject=sample['subject'],variant=variant,fold=fold,threshold=t)
                rows.append(m)
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'historical_chase_per_eye.csv',index=False)
    make_pair_table(tab,'B0-FT','B8-BCTC',OUT/'historical_chase_paired_CI.csv')

# ===================== PAIRED SUBJECT UNCERTAINTY =====================
def subject_bootstrap_delta(frame, a, b, metric, n_boot=N_BOOT):
    left=frame[frame.variant==a][['id','subject',metric]].rename(columns={metric:'a'})
    right=frame[frame.variant==b][['id','subject',metric]].rename(columns={metric:'b'})
    merged=left.merge(right,on=['id','subject'],validate='one_to_one')
    d=merged['b'].to_numpy(float)-merged['a'].to_numpy(float)
    valid=np.isfinite(d)
    merged=merged.loc[valid].copy(); d=d[valid]
    if not len(d):return dict(delta=np.nan,ci_low=np.nan,ci_high=np.nan,p=np.nan,n_subject=0,n_eyes=0)
    groups=sorted(merged.subject.unique())
    means=np.array([np.mean((merged.b-merged.a)[merged.subject==s]) for s in groups])
    n=len(groups)
    rng=np.random.default_rng(442)
    indices=rng.integers(0,n,size=(n_boot,n))
    boot=means[indices].mean(axis=1)
    # Cluster bootstrap: resample subjects, keeping both eyes within each subject.
    ci=np.quantile(boot,[.025,.975])
    # Paired sign-flip permutation performed at subject level.
    # Exact enumeration for 14 CHASE subjects, otherwise Monte Carlo.
    if n<=16:
        signs=2*((np.arange(2**n)[:,None]>>np.arange(n))&1)-1
    else:
        signs=rng.choice([-1,1],size=(20000,n))
    null=(signs*means[None,:]).mean(axis=1)
    p=(np.count_nonzero(np.abs(null)>=abs(means.mean())-1e-12)+1)/(len(null)+1)
    return dict(delta=float(d.mean()),ci_low=float(ci[0]),ci_high=float(ci[1]),
                p=float(p),n_subject=n,n_eyes=len(d),n_improved=int(np.sum(d>0)),
                n_worse=int(np.sum(d<0)),n_tied=int(np.sum(d==0)))

REPORT_COLUMNS=['Dice','IoU','Sensitivity','Specificity','Precision','Accuracy',
 'ROC_AUC','PR_AUC','clDice','TopologyPrecision','TopologySensitivity',
 'BreakRate','BranchCoverage','ExcessCenterline','ThinRecovery','JunctionRecovery',
 'MatchedSensitivity','MatchedSpecificity']

def make_pair_table(frame,a,b,to_file):
    rows=[]
    for metric in REPORT_COLUMNS:
        if metric not in frame.columns:continue
        x=frame[frame.variant==a][metric]
        y=frame[frame.variant==b][metric]
        if x.empty or y.empty:continue
        result=subject_bootstrap_delta(frame,a,b,metric)
        result.update(metric=metric,baseline=a,method=b,
            baseline_mean=float(x.mean()),method_mean=float(y.mean()))
        rows.append(result)
    result_table=pd.DataFrame(rows)
    if not result_table.empty:
        # Holm family-wise adjustment across metrics within this one comparison.
        p=result_table['p'].to_numpy(dtype=float)
        valid=np.where(np.isfinite(p))[0]
        if len(valid):
            order=valid[np.argsort(p[valid])]
            adjusted=np.full(len(p),np.nan)
            prev=0.
            for rank,index in enumerate(order):
                prev=max(prev,min(1.,(len(order)-rank)*p[index]))
                adjusted[index]=prev
            result_table['p_holm']=adjusted
    result_table.to_csv(to_file,index=False)
    return result_table

# ======================= FIGURES / EXAMPLES ===========================
def learning_curve_figures():
    for dataset in ['CHASE','DRIVE']:
        fig,ax=plt.subplots(figsize=(9,5))
        found=False
        candidates=['B0-FT','STATIC','BCTC-FULL'] if dataset=='CHASE' else ['B0-FT','BCTC-FULL']
        for variant in candidates:
            curves=[]
            for seed in ([42,123,2026] if variant in REPEAT_VARIANTS else [42]):
                for fold in range(1,6):
                    wd=work_dir(dataset,variant,seed,fold)
                    files=[wd/'learning_stage1.csv',wd/'learning_stage2.csv']
                    if not all(p.exists() for p in files):continue
                    parts=[pd.read_csv(p) for p in files]
                    key='val_validation_dice'
                    if not all(key in p.columns for p in parts):continue
                    values=pd.concat(parts)[key].values.astype(float)
                    if len(values):curves.append(values)
            if not curves:continue
            minlen=min(map(len,curves));array=np.stack([c[:minlen] for c in curves])
            xs=np.arange(1,minlen+1)
            mu=np.mean(array,axis=0); sd=np.std(array,axis=0)
            ax.plot(xs,mu,label=f'{variant} (n={len(curves)} runs)')
            ax.fill_between(xs,mu-sd,mu+sd,alpha=.15)
            found=True
        if found:
            ax.set_title(dataset+': inner validation soft Dice (mean ± SD over runs)')
            ax.set_xlabel('Training epoch'); ax.set_ylabel('Validation soft Dice')
            ax.legend();ax.grid(alpha=.25)
            fig.tight_layout();fig.savefig(OUT/f'{dataset}_learning_curves.png',dpi=180)
        plt.close(fig)

def load_prediction(dataset,variant,seed,sid):
    for split in SPLITS_BY_DATA[dataset]:
        ids=[ALL_DATA[dataset][int(i)]['id'] for i in split['test']]
        if sid in ids:
            wd=work_dir(dataset,variant,seed,split['fold'])
            pf=wd/f'{sid}.npz'
            if not pf.exists():return None
            with np.load(pf) as d:
                return d['probability'].astype(np.float32),float(d['threshold'])
    return None

def save_qualitative_crops(frame,dataset='CHASE',seed=42):
    b0=frame[frame.variant=='B0-FT'].set_index('id')
    full=frame[frame.variant=='BCTC-FULL'].set_index('id')
    paired=sorted(set(b0.index)&set(full.index))
    if not paired:return
    deltas={sid:float(b0.loc[sid,'BreakRate']-full.loc[sid,'BreakRate']) for sid in paired}
    eligible=[sid for sid in paired if np.isfinite(deltas[sid])]
    if not eligible:return
    successes=sorted(eligible,key=lambda s:deltas[s],reverse=True)[:3]
    failures=sorted(eligible,key=lambda s:deltas[s])[:3]
    idmap={s['id']:s for s in ALL_DATA[dataset]}
    folder=OUT/'figures_full_resolution_crops';folder.mkdir(exist_ok=True)
    for category,subjects in [('recovery',successes),('failure',failures)]:
        for sid in subjects:
            r0=load_prediction(dataset,'B0-FT',seed,sid)
            rf=load_prediction(dataset,'BCTC-FULL',seed,sid)
            if r0 is None or rf is None:continue
            sample=idmap[sid];img=load_image(sample['image']);gt=load_mask(sample['gt'])
            roi=load_mask(sample['fov']).astype(bool) if dataset=='DRIVE' else create_roi(img).astype(bool)
            p0=(r0[0]>=r0[1])&roi;pf=(rf[0]>=rf[1])&roi
            sgt=skeletonize(gt.astype(bool)&roi)
            interesting=(sgt&~p0&pf) if category=='recovery' else (sgt&p0&~pf)
            if not np.any(interesting):
                interesting=(sgt&np.logical_xor(p0,pf))
            if not np.any(interesting): continue
            from scipy.ndimage import uniform_filter
            score=uniform_filter(interesting.astype(float),size=127,mode='constant')
            cy,cx=np.unravel_index(int(np.argmax(score)),score.shape)
            size=min(512,img.shape[0],img.shape[1]); half=size//2
            y=int(np.clip(cy-half,0,img.shape[0]-size));x=int(np.clip(cx-half,0,img.shape[1]-size))
            sl=np.s_[y:y+size,x:x+size]
            fig,axes=plt.subplots(1,4,figsize=(14,4))
            axes[0].imshow(img[sl]);axes[0].set_title('Original RGB')
            axes[1].imshow(gt[sl],cmap='gray');axes[1].set_title('Reference mask')
            axes[2].imshow(p0[sl],cmap='gray');axes[2].set_title('B0-FT')
            axes[3].imshow(pf[sl],cmap='gray');axes[3].set_title('BCTC-FULL')
            for ax in axes:ax.axis('off')
            fig.suptitle(f'{dataset} {sid} | {category} | reference break-rate improvement: {deltas[sid]:+.3f}')
            fig.tight_layout();fig.savefig(folder/f'{dataset}_{category}_{sid}.png',dpi=180)
            plt.close(fig)

# ====================== PARAMETER SENSITIVITY ========================
def radius_target_coverage():
    """Map sensitivity analysis, NOT a trained performance-sensitivity experiment."""
    global THIN_RADIUS_REF, BRANCH_RADIUS
    original_radius,original_junction=THIN_RADIUS_REF,BRANCH_RADIUS
    rows=[]
    samples=ALL_DATA['CHASE'][:4]+ALL_DATA['DRIVE'][:4]
    try:
        for sample in samples:
            gt=load_mask(sample['gt'])
            for radius in [3.,4.,5.]:
                for junction in [4,5,6]:
                    THIN_RADIUS_REF,BRANCH_RADIUS=radius,junction
                    packed=create_bctc_target(gt)
                    rows.append(dict(id=sample['id'],thin_radius=radius,
                       branch_radius=junction,thin_mean_on_vessels=float(packed[...,1].sum()/max(gt.sum(),1)),
                       thin_pixel_count=int(np.count_nonzero(packed[...,1]>.5)),
                       branch_pixel_count=int(np.count_nonzero(packed[...,2]>.5))))
    finally:
        THIN_RADIUS_REF,BRANCH_RADIUS=original_radius,original_junction
    pd.DataFrame(rows).to_csv(OUT/'radius_target_map_sensitivity_NOT_PERFORMANCE.csv',index=False)

# ======================= SUMMARIES / RESULTS ==========================
def summarize_results():
    all_rows=[]
    for dataset in ['CHASE','DRIVE']:
        tasks=([(v,s) for v in VARIANTS for s in MAIN_SEEDS]+[
            (v,s) for v in REPEAT_VARIANTS for s in REPEAT_SEEDS]) if dataset=='CHASE' else [
            (v,s) for v in DRIVE_VARIANTS for s in DRIVE_SEEDS]
        for variant,seed in tasks:
            rows=load_oof(dataset,variant,seed)
            if rows:all_rows.extend(rows)
            else:print('NOT COMPLETE:',dataset,variant,seed,'(safe to re-run later)')
    if not all_rows:
        print('No complete newly generated OOF experiment yet.');return
    table=pd.DataFrame(all_rows)
    table.to_csv(OUT/'all_per_eye_or_image_metrics.csv',index=False)
    means=table.groupby(['dataset','variant','seed'])[REPORT_COLUMNS].agg(['mean','std'])
    means.to_csv(OUT/'summary_means_std.csv')
    for dataset in ['CHASE','DRIVE']:
        subset=table[(table.dataset==dataset)&(table.seed==42)]
        if {'B0-FT','BCTC-FULL'}.issubset(set(subset.variant)):
            make_pair_table(subset,'B0-FT','BCTC-FULL',OUT/f'{dataset}_full_vs_baseline_paired_CI.csv')
            if dataset=='CHASE':save_qualitative_crops(subset,dataset)
        if dataset=='CHASE':
            for test_variant in VARIANTS:
                if test_variant=='B0-FT':continue
                if {'B0-FT',test_variant}.issubset(set(subset.variant)):
                    make_pair_table(subset,'B0-FT',test_variant,
                            OUT/f'CHASE_{test_variant}_vs_baseline_paired_CI.csv')
            if {'STATIC','BCTC-FULL'}.issubset(set(subset.variant)):
                make_pair_table(subset,'STATIC','BCTC-FULL',OUT/'CHASE_cosine_vs_static_paired_CI.csv')
        if dataset=='DRIVE':
            sub=table[table.dataset=='DRIVE']
            # These are OUTER-test results, thresholds chosen on INNER validation.
            matched=sub.groupby(['variant','seed'])[['MatchedSpecificity','MatchedSensitivity']].mean()
            matched.to_csv(OUT/'DRIVE_inner_threshold_matched_specificity.csv')
    learn=[]
    for p in OUT.glob('*/*/seed_*/fold_*/DONE.json'):
        learn.append(json.loads(p.read_text()))
    if learn:
        pd.DataFrame(learn).to_csv(OUT/'fold_training_time_peak_memory.csv',index=False)
    if RUN_FIGURES:learning_curve_figures()
    print('Saved evaluation CSVs / figures to:',OUT)

# Explicit limitations file for honest response to reviewers.
(OUT/'READ_ME_FIRST.txt').write_text('''BCTC supplementary reviewer analyses - new experiments only.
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
''')


# === Exécution progressive : ne relance pas les folds déjà terminés ===
def etape_entrainement(nom, dataset, configurations):
    travaux = [(variant, seed, split) for variant, seed in configurations
               for split in SPLITS_BY_DATA[dataset]]
    nb_faits = sum(trained_done(dataset, variant, seed, int(split['fold']),
                    [ALL_DATA[dataset][int(i)]['id'] for i in split['test']])
                    for variant, seed, split in travaux)
    print(f"\n{nom} | {nb_faits}/{len(travaux)} entraînements déjà sauvegardés")
    for variante, graine, partition in travaux:
        fit_single(dataset, variante, graine, partition)
    print(f"\nTerminé : {nom}. Tous les nouveaux résultats sont dans {OUT}")

def etape_bilan():
    summarize_results()
    print('Les tableaux et figures disponibles se trouvent dans :', OUT)


# ================== CHOISIR UNE SEULE ÉTAPE ==================
if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in [str(i) for i in range(1,8)]:
        print('Utilisation dans Colab : %run BCTC_Reviewers_ETAPES_A100.py 1  (puis 2, 3, ..., 7)')
        raise SystemExit(2)
    etape = int(sys.argv[1])
    print('Exécution de l’étape :', etape)
    if etape == 1:
        historical_chase_analysis()
        radius_target_coverage()
    elif etape == 2:
        etape_entrainement('02 — CHASE comparaisons centrales', 'CHASE',
            [('B0-FT',42), ('STATIC',42), ('BCTC-FULL',42)])
        etape_bilan()
    elif etape == 3:
        etape_entrainement('03 — DRIVE validation propre', 'DRIVE',
            [('B0-FT',42), ('BCTC-FULL',42)])
        etape_bilan()
    elif etape == 4:
        etape_entrainement('04 — CHASE ablations complémentaires', 'CHASE',
            [('CLDICE',42), ('NO-THIN',42), ('NO-JUNCTION',42), ('NO-CLDICE',42)])
        etape_bilan()
    elif etape == 5:
        etape_entrainement('05 — CHASE robustesse / seeds', 'CHASE',
            [(v,s) for v in ['B0-FT','STATIC','BCTC-FULL'] for s in [123,2026]])
        etape_bilan()
    elif etape == 6:
        etape_entrainement('06 — DRIVE robustesse / seeds', 'DRIVE',
            [(v,s) for v in ['B0-FT','BCTC-FULL'] for s in [123,2026]])
        etape_bilan()
    elif etape == 7:
        etape_bilan()
        with zipfile.ZipFile(OUT/'BCTC_reviewer_reports_only.zip','w',zipfile.ZIP_DEFLATED) as z:
            for fp in OUT.rglob('*'):
                if fp.is_file() and fp.name != 'BCTC_reviewer_reports_only.zip' and fp.suffix.lower() in ('.csv','.json','.png','.txt'):
                    z.write(fp,fp.relative_to(OUT))
    print('Étape', etape, 'terminée. Résultats :',OUT)
