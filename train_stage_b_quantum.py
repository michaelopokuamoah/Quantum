from __future__ import annotations

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "stage_b_results"

DATASET = RESULT_DIR / "stage_b_clean_dataset.csv"
FOLD_FILE = RESULT_DIR / "stage_b_grouped_folds.csv"
CLASSICAL_FILE = RESULT_DIR / "stage_b_classical_metrics.csv"

FEATURES = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]

SEED = 42

np.random.seed(SEED)


# ============================================================
# LOAD EXACT STAGE-B DATA
# ============================================================

df = pd.read_csv(DATASET)
folds = pd.read_csv(FOLD_FILE)

for c in FEATURES:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(
    subset=FEATURES + ["site_id", "label"]
).reset_index(drop=True)

df["target"] = (
    df["label"] == "mining"
).astype(int)

X = df[FEATURES].to_numpy(dtype=float)
y = df["target"].to_numpy(dtype=int)
groups = df["site_id"].astype(str).to_numpy()

N = len(df)

print()
print("Dataset observations:", N)
print("Mining:", int(y.sum()))
print("Not mining:", int((y == 0).sum()))
print("Unique sites:", len(np.unique(groups)))


# ============================================================
# 4-QUBIT REAL STATE-VECTOR SIMULATOR
# ============================================================

N_QUBITS = 4
DIM = 2 ** N_QUBITS


def zero_state():
    state = np.zeros(DIM, dtype=float)
    state[0] = 1.0
    return state


def apply_ry(state, qubit, angle):

    state = state.copy()

    c = np.cos(angle / 2.0)
    s = np.sin(angle / 2.0)

    bit = 1 << qubit

    for i in range(DIM):

        if i & bit:
            continue

        j = i | bit

        a = state[i]
        b = state[j]

        state[i] = c * a - s * b
        state[j] = s * a + c * b

    return state


def apply_cnot(state, control, target):

    state = state.copy()

    cbit = 1 << control
    tbit = 1 << target

    for i in range(DIM):

        if (i & cbit) and not (i & tbit):

            j = i | tbit

            state[i], state[j] = (
                state[j],
                state[i],
            )

    return state


def entangle_ring(state):

    state = apply_cnot(state, 0, 1)
    state = apply_cnot(state, 1, 2)
    state = apply_cnot(state, 2, 3)
    state = apply_cnot(state, 3, 0)

    return state


# ============================================================
# QUANTUM FEATURE MAP
# ============================================================

def feature_state(x):

    state = zero_state()

    x = np.clip(
        np.asarray(x, dtype=float),
        0.0,
        1.0,
    )

    # First data-encoding layer
    for q in range(4):

        state = apply_ry(
            state,
            q,
            np.pi * x[q],
        )

    state = entangle_ring(state)

    # Second nonlinear data encoding
    for q in range(4):

        nxt = x[(q + 1) % 4]

        angle = np.pi * (
            0.65 * x[q] * x[q]
            + 0.35 * x[q] * nxt
        )

        state = apply_ry(
            state,
            q,
            angle,
        )

    state = entangle_ring(state)

    norm = np.linalg.norm(state)

    if norm > 0:
        state = state / norm

    return state


def fidelity_kernel(A, B):

    states_A = [
        feature_state(x)
        for x in A
    ]

    states_B = [
        feature_state(x)
        for x in B
    ]

    K = np.zeros(
        (len(A), len(B)),
        dtype=float,
    )

    for i, sa in enumerate(states_A):

        for j, sb in enumerate(states_B):

            overlap = float(
                np.dot(sa, sb)
            )

            K[i, j] = overlap ** 2

    return K


# ============================================================
# VARIATIONAL QUANTUM CLASSIFIER
# ============================================================

DEPTH = 2
PARAMS = DEPTH * N_QUBITS


def vqc_probability(x, theta):

    state = zero_state()

    x = np.clip(
        np.asarray(x, dtype=float),
        0.0,
        1.0,
    )

    # Angle encoding
    for q in range(N_QUBITS):

        state = apply_ry(
            state,
            q,
            np.pi * x[q],
        )

    state = entangle_ring(state)

    theta = theta.reshape(
        DEPTH,
        N_QUBITS,
    )

    for layer in range(DEPTH):

        for q in range(N_QUBITS):

            state = apply_ry(
                state,
                q,
                theta[layer, q],
            )

        state = entangle_ring(state)

    # Probability qubit 0 = |1>
    p = 0.0

    for i, amp in enumerate(state):

        if i & 1:
            p += amp * amp

    return float(
        np.clip(
            p,
            1e-6,
            1 - 1e-6,
        )
    )


def vqc_predict(Xv, theta):

    return np.asarray(
        [
            vqc_probability(x, theta)
            for x in Xv
        ],
        dtype=float,
    )


def train_vqc(
    Xv,
    yv,
    seed,
    epochs=70,
    lr=0.035,
):

    rng = np.random.default_rng(seed)

    theta = rng.normal(
        0.0,
        0.15,
        PARAMS,
    )

    yv = np.asarray(
        yv,
        dtype=float,
    )

    n_pos = max(
        1,
        int((yv == 1).sum()),
    )

    n_neg = max(
        1,
        int((yv == 0).sum()),
    )

    sample_weight = np.where(
        yv == 1,
        len(yv) / (2.0 * n_pos),
        len(yv) / (2.0 * n_neg),
    )

    best_theta = theta.copy()
    best_loss = np.inf

    for epoch in range(epochs):

        probs = vqc_predict(
            Xv,
            theta,
        )

        probs = np.clip(
            probs,
            1e-6,
            1 - 1e-6,
        )

        loss_each = -(
            yv * np.log(probs)
            +
            (1 - yv)
            * np.log(1 - probs)
        )

        loss = float(
            np.average(
                loss_each,
                weights=sample_weight,
            )
        )

        if loss < best_loss:

            best_loss = loss
            best_theta = theta.copy()

        gradient = np.zeros_like(theta)

        for j in range(len(theta)):

            plus = theta.copy()
            minus = theta.copy()

            plus[j] += np.pi / 2.0
            minus[j] -= np.pi / 2.0

            p_plus = vqc_predict(
                Xv,
                plus,
            )

            p_minus = vqc_predict(
                Xv,
                minus,
            )

            # Parameter-shift derivative
            dp = 0.5 * (
                p_plus - p_minus
            )

            dloss_dp = (
                probs - yv
            ) / (
                probs
                * (1.0 - probs)
            )

            gradient[j] = np.average(
                dloss_dp * dp,
                weights=sample_weight,
            )

        gradient = np.clip(
            gradient,
            -5.0,
            5.0,
        )

        theta -= lr * gradient

    return best_theta


# ============================================================
# TRAIN-ONLY 5 -> 4 FEATURE TRANSFORMATION
# ============================================================

def fit_quantum_transform(
    X_train,
    X_test,
):

    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(
        X_train
    )

    test_scaled = scaler.transform(
        X_test
    )

    pca = PCA(
        n_components=4,
        random_state=SEED,
    )

    train4 = pca.fit_transform(
        train_scaled
    )

    test4 = pca.transform(
        test_scaled
    )

    lo = train4.min(axis=0)
    hi = train4.max(axis=0)

    span = np.where(
        (hi - lo) < 1e-9,
        1.0,
        hi - lo,
    )

    train4 = (
        train4 - lo
    ) / span

    test4 = (
        test4 - lo
    ) / span

    train4 = np.clip(
        train4,
        0.0,
        1.0,
    )

    test4 = np.clip(
        test4,
        0.0,
        1.0,
    )

    return train4, test4


# ============================================================
# HYBRID QUANTUM MLP FEATURE EXTRACTOR
# ============================================================

def hqmlp_features(
    X_train,
    y_train,
    X_test,
    seed,
):

    scaler = StandardScaler()

    tr = scaler.fit_transform(
        X_train
    )

    te = scaler.transform(
        X_test
    )

    classical = MLPClassifier(
        hidden_layer_sizes=(8,),
        activation="relu",
        solver="lbfgs",
        alpha=1e-3,
        max_iter=2000,
        random_state=seed,
    )

    classical.fit(
        tr,
        y_train
    )

    W = classical.coefs_[0]
    b = classical.intercepts_[0]

    hidden_train = np.maximum(
        0.0,
        tr @ W + b,
    )

    hidden_test = np.maximum(
        0.0,
        te @ W + b,
    )

    pca = PCA(
        n_components=4,
        random_state=seed,
    )

    train4 = pca.fit_transform(
        hidden_train
    )

    test4 = pca.transform(
        hidden_test
    )

    lo = train4.min(axis=0)
    hi = train4.max(axis=0)

    span = np.where(
        (hi - lo) < 1e-9,
        1.0,
        hi - lo,
    )

    train4 = (
        train4 - lo
    ) / span

    test4 = (
        test4 - lo
    ) / span

    return (
        np.clip(train4, 0, 1),
        np.clip(test4, 0, 1),
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    model,
    yt,
    probability,
):

    probability = np.asarray(
        probability,
        dtype=float,
    )

    prediction = (
        probability >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        yt,
        prediction,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else 0.0
    )

    try:

        auc = roc_auc_score(
            yt,
            probability,
        )

    except Exception:

        auc = np.nan

    return {
        "model": model,

        "accuracy":
            100.0
            * accuracy_score(
                yt,
                prediction,
            ),

        "precision":
            100.0
            * precision_score(
                yt,
                prediction,
                zero_division=0,
            ),

        "recall":
            100.0
            * recall_score(
                yt,
                prediction,
                zero_division=0,
            ),

        "specificity":
            100.0
            * specificity,

        "f1":
            100.0
            * f1_score(
                yt,
                prediction,
                zero_division=0,
            ),

        "auc":
            100.0 * auc,

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# EXACT SAME SITE FOLDS AS CLASSICAL EXPERIMENT
# ============================================================

MODEL_NAMES = [
    "VQC",
    "Quantum Kernel SVM",
    "Hybrid Quantum MLP",
]

oof = {
    name: np.full(
        N,
        np.nan,
        dtype=float,
    )
    for name in MODEL_NAMES
}

fold_metrics = []


for _, fold_row in folds.iterrows():

    fold = int(
        fold_row["fold"]
    )

    test_sites = [
        s
        for s in str(
            fold_row["test_sites"]
        ).split(";")
        if s
    ]

    test_mask = np.isin(
        groups,
        test_sites,
    )

    train_mask = ~test_mask

    train_idx = np.where(
        train_mask
    )[0]

    test_idx = np.where(
        test_mask
    )[0]

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    train_sites = set(
        groups[train_idx]
    )

    actual_test_sites = set(
        groups[test_idx]
    )

    overlap = (
        train_sites
        & actual_test_sites
    )

    if overlap:

        raise RuntimeError(
            f"Site leakage in fold {fold}: {overlap}"
        )

    print()
    print("=" * 70)
    print("FOLD", fold)
    print("=" * 70)

    print(
        "TRAIN SITES:",
        sorted(train_sites)
    )

    print(
        "TEST SITES:",
        sorted(actual_test_sites)
    )

    print(
        "TRAIN:",
        len(train_idx),
        "TEST:",
        len(test_idx),
    )


    # ========================================================
    # COMMON QUANTUM FEATURE TRANSFORMATION
    # ========================================================

    q_train, q_test = fit_quantum_transform(
        X_train,
        X_test,
    )


    # ========================================================
    # VQC
    # ========================================================

    theta = train_vqc(
        q_train,
        y_train,
        SEED + fold,
    )

    vqc_prob = vqc_predict(
        q_test,
        theta,
    )

    oof["VQC"][test_idx] = (
        vqc_prob
    )

    fold_metrics.append({
        "fold": fold,
        **calculate_metrics(
            "VQC",
            y_test,
            vqc_prob,
        ),
    })


    # ========================================================
    # QUANTUM KERNEL SVM
    # ========================================================

    K_train = fidelity_kernel(
        q_train,
        q_train,
    )

    K_test = fidelity_kernel(
        q_test,
        q_train,
    )

    qksvm = SVC(
        kernel="precomputed",
        C=1.0,
        class_weight="balanced",
    )

    qksvm.fit(
        K_train,
        y_train,
    )

    decision = qksvm.decision_function(
        K_test
    )

    decision = np.asarray(
        decision,
        dtype=float,
    )

    qksvm_prob = 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                decision,
                -30,
                30,
            )
        )
    )

    oof[
        "Quantum Kernel SVM"
    ][test_idx] = qksvm_prob

    fold_metrics.append({
        "fold": fold,
        **calculate_metrics(
            "Quantum Kernel SVM",
            y_test,
            qksvm_prob,
        ),
    })


    # ========================================================
    # HYBRID QUANTUM MLP
    # ========================================================

    hq_train, hq_test = hqmlp_features(
        X_train,
        y_train,
        X_test,
        SEED + 100 + fold,
    )

    hq_theta = train_vqc(
        hq_train,
        y_train,
        SEED + 200 + fold,
    )

    hq_prob = vqc_predict(
        hq_test,
        hq_theta,
    )

    oof[
        "Hybrid Quantum MLP"
    ][test_idx] = hq_prob

    fold_metrics.append({
        "fold": fold,
        **calculate_metrics(
            "Hybrid Quantum MLP",
            y_test,
            hq_prob,
        ),
    })


# ============================================================
# VERIFY FULL OUT-OF-FOLD COVERAGE
# ============================================================

for name in MODEL_NAMES:

    if np.isnan(
        oof[name]
    ).any():

        missing = int(
            np.isnan(
                oof[name]
            ).sum()
        )

        raise RuntimeError(
            f"{name}: {missing} observations lack OOF predictions"
        )


# ============================================================
# OVERALL QUANTUM RESULTS
# ============================================================

quantum_results = []

for name in MODEL_NAMES:

    quantum_results.append(
        calculate_metrics(
            name,
            y,
            oof[name],
        )
    )

quantum_df = pd.DataFrame(
    quantum_results
)

quantum_df.to_csv(
    RESULT_DIR /
    "stage_b_quantum_metrics.csv",
    index=False,
)

pd.DataFrame(
    fold_metrics
).to_csv(
    RESULT_DIR /
    "stage_b_quantum_fold_metrics.csv",
    index=False,
)


# ============================================================
# OOF PREDICTIONS
# ============================================================

predictions = df[
    [
        "site_id",
        "location_name",
        "satellite_date",
        "label",
    ]
].copy()

predictions[
    "vqc_probability"
] = oof["VQC"]

predictions[
    "quantum_kernel_svm_probability"
] = oof[
    "Quantum Kernel SVM"
]

predictions[
    "hybrid_quantum_mlp_probability"
] = oof[
    "Hybrid Quantum MLP"
]

predictions.to_csv(
    RESULT_DIR /
    "stage_b_quantum_oof_predictions.csv",
    index=False,
)


# ============================================================
# COMBINE CLASSICAL + QUANTUM
# ============================================================

classical = pd.read_csv(
    CLASSICAL_FILE
)

combined = pd.concat(
    [
        classical,
        quantum_df,
    ],
    ignore_index=True,
    sort=False,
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
        "tp",
    ]
]

combined = combined.sort_values(
    "f1",
    ascending=False,
).reset_index(drop=True)

combined.to_csv(
    RESULT_DIR /
    "stage_b_all_spectral_models.csv",
    index=False,
)


# ============================================================
# RESEARCH METADATA
# ============================================================

metadata = {

    "experiment":
        "QGIF Stage-B quantum spectral evaluation",

    "observations":
        int(N),

    "mining_observations":
        int(y.sum()),

    "not_mining_observations":
        int((y == 0).sum()),

    "unique_sites":
        int(
            len(
                np.unique(groups)
            )
        ),

    "classical_fold_file":
        FOLD_FILE.name,

    "fold_reuse":
        True,

    "site_leakage_check":
        "PASSED",

    "quantum_execution":
        "Classical CPU state-vector simulation",

    "physical_quantum_hardware":
        False,

    "quantum_speedup_claimed":
        False,

    "qubits":
        4,

    "vqc_depth":
        DEPTH,

    "quantum_kernel":
        "Squared state fidelity from 4-qubit feature map",

    "quantum_kernel_classifier":
        "SVC using precomputed quantum fidelity kernel",

    "hybrid_quantum_mlp":
        "Classical MLP hidden representation -> train-only PCA to 4 dimensions -> VQC",

    "features":
        FEATURES,

    "limitations": [
        "Only nine spatial sites are present in Stage-B.",
        "The 37 observations include temporal repeats and are not 37 independent sites.",
        "Known-location negative controls remain candidate provenance until externally documented.",
        "No physical quantum computer was used.",
        "CNN and Hybrid Quantum CNN are excluded because Stage-B currently lacks date-specific real image chips.",
    ],
}

with open(
    RESULT_DIR /
    "stage_b_quantum_metadata.json",
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        metadata,
        f,
        indent=2,
    )


# ============================================================
# DISPLAY
# ============================================================

print()
print("=" * 94)
print("QGIF STAGE-B — CLASSICAL + QUANTUM SITE-DISJOINT RESULTS")
print("=" * 94)

print(
    combined.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.2f}",
    )
)

print()
print("Observations:", N)
print("Unique spatial sites:", len(np.unique(groups)))
print("Site leakage check: PASSED")
print("Quantum hardware: NO — classical 4-qubit state-vector simulation")

print()
print("Saved:")
print(
    RESULT_DIR /
    "stage_b_all_spectral_models.csv"
)
print(
    RESULT_DIR /
    "stage_b_quantum_metrics.csv"
)
print(
    RESULT_DIR /
    "stage_b_quantum_fold_metrics.csv"
)
print(
    RESULT_DIR /
    "stage_b_quantum_metadata.json"
)
