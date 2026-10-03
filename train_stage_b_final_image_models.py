from __future__ import annotations

import base64
import io
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "stage_b_results"

DATASET = RESULT_DIR / "stage_b_image_dataset.csv"
FOLD_FILE = RESULT_DIR / "stage_b_grouped_folds.csv"

SPECTRAL_RESULTS = (
    RESULT_DIR /
    "stage_b_all_spectral_models.csv"
)

SEED = 42

IMG_SIZE = 64
CNN_EPOCHS = 30
CNN_BATCH = 8
CNN_LR = 1e-3

N_QUBITS = 4
VQC_DEPTH = 2
VQC_EPOCHS = 60
VQC_LR = 0.035

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print()
print("Device:", DEVICE)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    DATASET,
    low_memory=False
)

folds = pd.read_csv(
    FOLD_FILE
)

required = [
    "site_id",
    "location_name",
    "satellite_date",
    "label",
    "tile_image",
    "sentinel_image_id",
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise RuntimeError(
        "Missing columns: "
        + ", ".join(missing)
    )


df = df[
    df["label"].isin(
        ["mining", "not_mining"]
    )
].copy()


df = df.drop_duplicates(
    subset=[
        "site_id",
        "satellite_date",
        "sentinel_image_id",
    ]
).reset_index(drop=True)


df["target"] = (
    df["label"] == "mining"
).astype(int)

y = df["target"].to_numpy(
    dtype=int
)

groups = df["site_id"].astype(
    str
).to_numpy()

N = len(df)


print("Images:", N)
print("Mining:", int(y.sum()))
print(
    "Not mining:",
    int((y == 0).sum())
)
print(
    "Unique sites:",
    len(np.unique(groups))
)


if N != 37:
    raise RuntimeError(
        f"Expected 37 exact images, found {N}"
    )


# ============================================================
# IMAGE DECODER
# ============================================================

def decode_tile(data_url):

    text = str(data_url)

    if not text.startswith(
        "data:image/"
    ):
        raise ValueError(
            "Invalid tile_image data URL"
        )

    b64 = text.split(
        ",",
        1
    )[1]

    raw = base64.b64decode(
        b64
    )

    with Image.open(
        io.BytesIO(raw)
    ) as im:

        im = im.convert("RGB")
        im = im.resize(
            (
                IMG_SIZE,
                IMG_SIZE
            )
        )

        arr = np.asarray(
            im,
            dtype=np.float32
        ) / 255.0

    # HWC -> CHW
    arr = np.transpose(
        arr,
        (2, 0, 1)
    )

    return arr


print()
print("Decoding 37 real Sentinel-2 chips...")

images = np.stack(
    [
        decode_tile(x)
        for x in df[
            "tile_image"
        ]
    ]
)

print(
    "Image tensor:",
    images.shape
)


# ============================================================
# DATASET
# ============================================================

class SatelliteDataset(Dataset):

    def __init__(
        self,
        X,
        y,
        augment=False
    ):

        self.X = X
        self.y = y
        self.augment = augment

        if augment:

            # 4 deterministic training variants:
            # original, H flip, V flip, H+V
            self.mapping = []

            for i in range(
                len(X)
            ):

                for variant in range(
                    4
                ):

                    self.mapping.append(
                        (
                            i,
                            variant
                        )
                    )

        else:

            self.mapping = [
                (
                    i,
                    0
                )
                for i in range(
                    len(X)
                )
            ]


    def __len__(self):

        return len(
            self.mapping
        )


    def __getitem__(
        self,
        index
    ):

        original_index, variant = (
            self.mapping[index]
        )

        x = self.X[
            original_index
        ].copy()

        target = self.y[
            original_index
        ]

        if self.augment:

            if variant == 1:

                x = np.flip(
                    x,
                    axis=2
                ).copy()

            elif variant == 2:

                x = np.flip(
                    x,
                    axis=1
                ).copy()

            elif variant == 3:

                x = np.flip(
                    np.flip(
                        x,
                        axis=1
                    ),
                    axis=2
                ).copy()

        return (
            torch.tensor(
                x,
                dtype=torch.float32
            ),

            torch.tensor(
                target,
                dtype=torch.float32
            )
        )


# ============================================================
# CNN
# ============================================================

class SmallCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                3,
                8,
                3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                8,
                16,
                3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                16,
                32,
                3,
                padding=1
            ),

            nn.ReLU(),

            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )

        self.fc = nn.Linear(
            32,
            1
        )


    def extract_features(
        self,
        x
    ):

        z = self.features(
            x
        )

        return z.flatten(1)


    def forward(
        self,
        x
    ):

        z = self.extract_features(
            x
        )

        return self.fc(
            z
        ).squeeze(1)


# ============================================================
# CNN TRAINING
# ============================================================

def train_cnn(
    X_train,
    y_train,
    seed
):

    torch.manual_seed(
        seed
    )

    model = SmallCNN().to(
        DEVICE
    )

    negatives = max(
        1,
        int(
            (y_train == 0).sum()
        )
    )

    positives = max(
        1,
        int(
            (y_train == 1).sum()
        )
    )

    pos_weight = torch.tensor(
        [
            negatives
            /
            positives
        ],
        dtype=torch.float32,
        device=DEVICE
    )

    loss_fn = (
        nn.BCEWithLogitsLoss(
            pos_weight=pos_weight
        )
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=CNN_LR,
        weight_decay=1e-4
    )

    train_ds = SatelliteDataset(
        X_train,
        y_train,
        augment=True
    )

    generator = torch.Generator()
    generator.manual_seed(
        seed
    )

    loader = DataLoader(
        train_ds,
        batch_size=CNN_BATCH,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    model.train()

    history = []

    for epoch in range(
        CNN_EPOCHS
    ):

        total_loss = 0.0
        seen = 0

        for xb, yb in loader:

            xb = xb.to(
                DEVICE
            )

            yb = yb.to(
                DEVICE
            )

            optimizer.zero_grad()

            logits = model(
                xb
            )

            loss = loss_fn(
                logits,
                yb
            )

            loss.backward()

            optimizer.step()

            total_loss += (
                float(
                    loss.item()
                )
                *
                len(xb)
            )

            seen += len(
                xb
            )

        history.append(
            total_loss
            /
            max(
                1,
                seen
            )
        )

    return model, history


# ============================================================
# CNN INFERENCE
# ============================================================

def cnn_predict(
    model,
    Xv
):

    model.eval()

    tensor = torch.tensor(
        Xv,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():

        logits = model(
            tensor
        )

        probabilities = (
            torch.sigmoid(
                logits
            )
            .cpu()
            .numpy()
        )

    return probabilities


def cnn_latent(
    model,
    Xv
):

    model.eval()

    tensor = torch.tensor(
        Xv,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():

        z = model.extract_features(
            tensor
        )

    return (
        z.cpu()
        .numpy()
    )


# ============================================================
# 4-QUBIT STATE VECTOR
# ============================================================

DIM = 2 ** N_QUBITS


def zero_state():

    state = np.zeros(
        DIM,
        dtype=float
    )

    state[0] = 1.0

    return state


def apply_ry(
    state,
    qubit,
    angle
):

    state = state.copy()

    c = np.cos(
        angle / 2.0
    )

    s = np.sin(
        angle / 2.0
    )

    bit = 1 << qubit

    for i in range(
        DIM
    ):

        if i & bit:
            continue

        j = i | bit

        a = state[i]
        b = state[j]

        state[i] = (
            c * a - s * b
        )

        state[j] = (
            s * a + c * b
        )

    return state


def apply_cnot(
    state,
    control,
    target
):

    state = state.copy()

    cbit = 1 << control
    tbit = 1 << target

    for i in range(
        DIM
    ):

        if (
            (i & cbit)
            and
            not (i & tbit)
        ):

            j = i | tbit

            state[i], state[j] = (
                state[j],
                state[i]
            )

    return state


def entangle(
    state
):

    state = apply_cnot(
        state,
        0,
        1
    )

    state = apply_cnot(
        state,
        1,
        2
    )

    state = apply_cnot(
        state,
        2,
        3
    )

    state = apply_cnot(
        state,
        3,
        0
    )

    return state


# ============================================================
# VQC FOR HQ-CNN
# ============================================================

PARAM_COUNT = (
    VQC_DEPTH
    *
    N_QUBITS
)


def vqc_probability(
    x,
    theta
):

    x = np.clip(
        np.asarray(
            x,
            dtype=float
        ),
        0.0,
        1.0
    )

    state = zero_state()

    for q in range(
        N_QUBITS
    ):

        state = apply_ry(
            state,
            q,
            np.pi * x[q]
        )

    state = entangle(
        state
    )

    params = theta.reshape(
        VQC_DEPTH,
        N_QUBITS
    )

    for layer in range(
        VQC_DEPTH
    ):

        for q in range(
            N_QUBITS
        ):

            state = apply_ry(
                state,
                q,
                params[
                    layer,
                    q
                ]
            )

        state = entangle(
            state
        )

    probability = 0.0

    for i, amp in enumerate(
        state
    ):

        if i & 1:

            probability += (
                amp * amp
            )

    return float(
        np.clip(
            probability,
            1e-6,
            1 - 1e-6
        )
    )


def vqc_predict(
    Xv,
    theta
):

    return np.asarray(
        [
            vqc_probability(
                x,
                theta
            )
            for x in Xv
        ]
    )


def train_vqc(
    Xv,
    yv,
    seed
):

    rng = np.random.default_rng(
        seed
    )

    theta = rng.normal(
        0.0,
        0.15,
        PARAM_COUNT
    )

    yv = np.asarray(
        yv,
        dtype=float
    )

    positives = max(
        1,
        int(
            (yv == 1).sum()
        )
    )

    negatives = max(
        1,
        int(
            (yv == 0).sum()
        )
    )

    weights = np.where(

        yv == 1,

        len(yv)
        /
        (
            2.0
            *
            positives
        ),

        len(yv)
        /
        (
            2.0
            *
            negatives
        )
    )

    best_theta = (
        theta.copy()
    )

    best_loss = np.inf

    for epoch in range(
        VQC_EPOCHS
    ):

        probs = vqc_predict(
            Xv,
            theta
        )

        probs = np.clip(
            probs,
            1e-6,
            1 - 1e-6
        )

        loss_each = -(
            yv
            *
            np.log(
                probs
            )
            +
            (
                1 - yv
            )
            *
            np.log(
                1 - probs
            )
        )

        loss = float(
            np.average(
                loss_each,
                weights=weights
            )
        )

        if loss < best_loss:

            best_loss = loss

            best_theta = (
                theta.copy()
            )

        gradient = np.zeros_like(
            theta
        )

        for j in range(
            len(theta)
        ):

            plus = theta.copy()
            minus = theta.copy()

            plus[j] += (
                np.pi / 2
            )

            minus[j] -= (
                np.pi / 2
            )

            p_plus = vqc_predict(
                Xv,
                plus
            )

            p_minus = vqc_predict(
                Xv,
                minus
            )

            dp = 0.5 * (
                p_plus
                -
                p_minus
            )

            dloss_dp = (
                probs - yv
            ) / (
                probs
                *
                (
                    1 - probs
                )
            )

            gradient[j] = np.average(
                dloss_dp
                *
                dp,
                weights=weights
            )

        gradient = np.clip(
            gradient,
            -5.0,
            5.0
        )

        theta -= (
            VQC_LR
            *
            gradient
        )

    return best_theta


# ============================================================
# CNN LATENT -> 4 QUBITS
# ============================================================

def latent_to_quantum(
    train_latent,
    test_latent,
    seed
):

    pca = PCA(
        n_components=4,
        random_state=seed
    )

    train4 = pca.fit_transform(
        train_latent
    )

    test4 = pca.transform(
        test_latent
    )

    minimum = train4.min(
        axis=0
    )

    maximum = train4.max(
        axis=0
    )

    span = maximum - minimum

    span = np.where(
        span < 1e-9,
        1.0,
        span
    )

    train4 = (
        train4
        -
        minimum
    ) / span

    test4 = (
        test4
        -
        minimum
    ) / span

    return (
        np.clip(
            train4,
            0,
            1
        ),

        np.clip(
            test4,
            0,
            1
        )
    )


# ============================================================
# METRICS
# ============================================================

def metrics(
    name,
    true,
    probability
):

    probability = np.asarray(
        probability,
        dtype=float
    )

    prediction = (
        probability >= 0.5
    ).astype(int)

    tn, fp, fn, tp = (
        confusion_matrix(
            true,
            prediction,
            labels=[0, 1]
        ).ravel()
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else 0
    )

    try:

        auc = roc_auc_score(
            true,
            probability
        )

    except Exception:

        auc = np.nan

    return {

        "model":
            name,

        "accuracy":
            100
            *
            accuracy_score(
                true,
                prediction
            ),

        "precision":
            100
            *
            precision_score(
                true,
                prediction,
                zero_division=0
            ),

        "recall":
            100
            *
            recall_score(
                true,
                prediction,
                zero_division=0
            ),

        "specificity":
            100
            *
            specificity,

        "f1":
            100
            *
            f1_score(
                true,
                prediction,
                zero_division=0
            ),

        "auc":
            100
            *
            auc,

        "tn":
            int(tn),

        "fp":
            int(fp),

        "fn":
            int(fn),

        "tp":
            int(tp)
    }


# ============================================================
# EXACT SAME SITE FOLDS
# ============================================================

cnn_oof = np.full(
    N,
    np.nan
)

hqcnn_oof = np.full(
    N,
    np.nan
)

fold_results = []

training_history = {}


for _, fold_row in folds.iterrows():

    fold = int(
        fold_row[
            "fold"
        ]
    )

    test_sites = [
        x
        for x in str(
            fold_row[
                "test_sites"
            ]
        ).split(";")
        if x
    ]

    test_mask = np.isin(
        groups,
        test_sites
    )

    train_mask = (
        ~test_mask
    )

    train_idx = np.where(
        train_mask
    )[0]

    test_idx = np.where(
        test_mask
    )[0]

    train_sites = set(
        groups[
            train_idx
        ]
    )

    actual_test_sites = set(
        groups[
            test_idx
        ]
    )

    overlap = (
        train_sites
        &
        actual_test_sites
    )

    if overlap:

        raise RuntimeError(
            f"SITE LEAKAGE: {overlap}"
        )


    print()
    print(
        "=" * 72
    )

    print(
        f"IMAGE FOLD {fold}"
    )

    print(
        "=" * 72
    )

    print(
        "TRAIN SITES:",
        sorted(
            train_sites
        )
    )

    print(
        "TEST SITES:",
        sorted(
            actual_test_sites
        )
    )

    print(
        "TRAIN:",
        len(
            train_idx
        ),
        "TEST:",
        len(
            test_idx
        )
    )


    X_train = images[
        train_idx
    ]

    X_test = images[
        test_idx
    ]

    y_train = y[
        train_idx
    ]

    y_test = y[
        test_idx
    ]


    # ========================================================
    # CNN
    # ========================================================

    cnn, history = train_cnn(
        X_train,
        y_train,
        SEED + fold
    )

    training_history[
        str(fold)
    ] = history

    cnn_probability = cnn_predict(
        cnn,
        X_test
    )

    cnn_oof[
        test_idx
    ] = cnn_probability


    cnn_fold = metrics(
        "CNN",
        y_test,
        cnn_probability
    )

    fold_results.append({
        "fold": fold,
        **cnn_fold
    })


    # ========================================================
    # HYBRID QUANTUM CNN
    #
    # Frozen CNN latent representation
    # -> train-only PCA
    # -> 4-dimensional quantum encoding
    # -> VQC head
    # ========================================================

    train_latent = cnn_latent(
        cnn,
        X_train
    )

    test_latent = cnn_latent(
        cnn,
        X_test
    )

    q_train, q_test = (
        latent_to_quantum(
            train_latent,
            test_latent,
            SEED + fold
        )
    )

    theta = train_vqc(
        q_train,
        y_train,
        SEED + 100 + fold
    )

    hq_probability = (
        vqc_predict(
            q_test,
            theta
        )
    )

    hqcnn_oof[
        test_idx
    ] = hq_probability


    hq_fold = metrics(
        "Hybrid Quantum CNN",
        y_test,
        hq_probability
    )

    fold_results.append({
        "fold": fold,
        **hq_fold
    })


# ============================================================
# COVERAGE CHECK
# ============================================================

if np.isnan(
    cnn_oof
).any():

    raise RuntimeError(
        "CNN missing OOF predictions"
    )


if np.isnan(
    hqcnn_oof
).any():

    raise RuntimeError(
        "HQ-CNN missing OOF predictions"
    )


# ============================================================
# OVERALL IMAGE RESULTS
# ============================================================

image_results = pd.DataFrame(
    [
        metrics(
            "CNN",
            y,
            cnn_oof
        ),

        metrics(
            "Hybrid Quantum CNN",
            y,
            hqcnn_oof
        )
    ]
)


image_results.to_csv(
    RESULT_DIR /
    "stage_b_image_model_metrics.csv",
    index=False
)


pd.DataFrame(
    fold_results
).to_csv(
    RESULT_DIR /
    "stage_b_image_fold_metrics.csv",
    index=False
)


# ============================================================
# PREDICTIONS
# ============================================================

pred = df[
    [
        "site_id",
        "location_name",
        "satellite_date",
        "label",
        "sentinel_image_id"
    ]
].copy()

pred[
    "cnn_probability"
] = cnn_oof

pred[
    "hybrid_quantum_cnn_probability"
] = hqcnn_oof

pred.to_csv(
    RESULT_DIR /
    "stage_b_image_oof_predictions.csv",
    index=False
)


# ============================================================
# COMBINE ALL MODELS
# ============================================================

spectral = pd.read_csv(
    SPECTRAL_RESULTS
)

combined = pd.concat(
    [
        spectral,
        image_results
    ],
    ignore_index=True,
    sort=False
)

combined = combined[
    [
        "model",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "auc",
        "tn",
        "fp",
        "fn",
        "tp"
    ]
]

combined = combined.sort_values(
    [
        "f1",
        "auc"
    ],
    ascending=False
).reset_index(
    drop=True
)

combined.to_csv(
    RESULT_DIR /
    "stage_b_FINAL_all_models.csv",
    index=False
)


# ============================================================
# METADATA
# ============================================================

metadata = {

    "experiment":
        "QGIF Stage-B final image evaluation",

    "observations":
        int(N),

    "mining":
        int(
            y.sum()
        ),

    "not_mining":
        int(
            (y == 0).sum()
        ),

    "unique_sites":
        int(
            len(
                np.unique(
                    groups
                )
            )
        ),

    "image_source":
        "Real Sentinel-2 SR Harmonized imagery through Google Earth Engine",

    "image_representation":
        "64x64 rendered false-colour chips",

    "channels":
        [
            "B11 SWIR1",
            "B8 NIR",
            "B4 Red"
        ],

    "exact_image_matches":
        37,

    "image_hashes":
        int(
            df[
                "tile_image_sha256"
            ].nunique()
        )
        if
        "tile_image_sha256"
        in
        df.columns
        else None,

    "split":
        "Exact same site-disjoint folds used by classical and spectral quantum experiments",

    "cnn_architecture":
        "Conv3-8 -> Conv8-16 -> Conv16-32 -> Global Average Pool -> sigmoid classifier",

    "training_augmentation":
        "Training-only deterministic horizontal and vertical flips",

    "hqcnn":
        "CNN 32-dimensional latent representation -> train-only PCA to 4 dimensions -> 4-qubit VQC",

    "quantum_hardware":
        False,

    "quantum_simulation":
        "Classical state-vector simulation",

    "quantum_speedup_claim":
        False,

    "site_leakage":
        "PASSED",

    "limitations": [
        "Only nine spatial sites are represented.",
        "Temporal observations from one site are not independent sites.",
        "The chips are rendered Sentinel-2 false-colour imagery rather than raw multispectral tensors.",
        "Known-location negative controls still require stronger external provenance documentation.",
        "No physical quantum computer was used."
    ]
}


with open(
    RESULT_DIR /
    "stage_b_image_metadata.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=2
    )


with open(
    RESULT_DIR /
    "stage_b_cnn_training_history.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        training_history,
        f,
        indent=2
    )


# ============================================================
# DISPLAY FINAL RESULTS
# ============================================================

print()
print(
    "=" * 100
)

print(
    "QGIF STAGE-B FINAL — CLASSICAL + QUANTUM + CNN + HYBRID QUANTUM CNN"
)

print(
    "=" * 100
)

print(
    combined.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.2f}"
    )
)

print()
print(
    "Observations:",
    N
)

print(
    "Mining:",
    int(
        y.sum()
    )
)

print(
    "Not mining:",
    int(
        (y == 0).sum()
    )
)

print(
    "Unique sites:",
    len(
        np.unique(
            groups
        )
    )
)

print(
    "Real exact Sentinel-2 chips:",
    N
)

print(
    "Site leakage check: PASSED"
)

print(
    "Quantum hardware: NO"
)

print()
print(
    "FINAL RESULTS FILE:"
)

print(
    RESULT_DIR /
    "stage_b_FINAL_all_models.csv"
)
