import sys
import json
import io
import base64
import math
from pathlib import Path

import joblib
import numpy as np
import os

# CNN/PyTorch is intentionally disabled by default on constrained
# production instances. Set TERRAGUARD_ENABLE_CNN_RUNTIME=1 to enable it.
CNN_RUNTIME_ENABLED = (
    os.getenv("TERRAGUARD_ENABLE_CNN_RUNTIME", "0") == "1"
)

if CNN_RUNTIME_ENABLED:
    import torch
    import torch.nn as nn
    from PIL import Image
else:
    torch = None
    nn = None
    Image = None


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "final_research_results" / "models"

FEATURES = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]

N_QUBITS = 4
STATE_DIM = 2 ** N_QUBITS
DEVICE = torch.device("cpu") if CNN_RUNTIME_ENABLED else "cpu"


# ============================================================
# LOAD FINAL TRAINED MODELS
# ============================================================

mlp_bundle = joblib.load(
    MODELS / "final_mlp.joblib"
)

mlp_model = mlp_bundle["model"]
mlp_scaler = mlp_bundle["scaler"]

rf_model = joblib.load(
    MODELS / "final_random_forest.joblib"
)

xgb_model = joblib.load(
    MODELS / "final_xgboost.joblib"
)


qrf_bundle = joblib.load(
    MODELS / "final_quantum_feature_random_forest.joblib"
)
qrf_model = qrf_bundle["model"]
qrf_pre = qrf_bundle["preprocessing"]

qfxgb_bundle = joblib.load(
    MODELS / "final_quantum_feature_xgboost.joblib"
)
qfxgb_model = qfxgb_bundle["model"]
qfxgb_pre = qfxgb_bundle["preprocessing"]

vqc_pre = joblib.load(
    MODELS / "final_vqc_preprocessing.joblib"
)

vqc_theta = np.load(
    MODELS / "final_vqc_theta.npy"
)

hqmlp_pre = joblib.load(
    MODELS / "final_hqmlp_preprocessing.joblib"
)

hqmlp_theta = np.load(
    MODELS / "final_hqmlp_theta.npy"
)

qkernel_bundle = joblib.load(
    MODELS / "final_quantum_kernel_svm.joblib"
)

qkernel_svc = qkernel_bundle["svc"]

qkernel_pre = qkernel_bundle[
    "preprocessing"
]

qkernel_train_states = np.asarray(
    qkernel_bundle[
        "train_quantum_states"
    ],
    dtype=float
)

hqcnn_pre = joblib.load(
    MODELS / "final_hqcnn_preprocessing.joblib"
)

hqcnn_theta = np.load(
    MODELS / "final_hqcnn_theta.npy"
)


# ============================================================
# CNN
# ============================================================

cnn_model = None

if CNN_RUNTIME_ENABLED:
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
                ),
            )

            self.fc = nn.Linear(
                32,
                1
            )

        def extract_features(
            self,
            x
        ):
            return self.features(
                x
            ).flatten(1)

        def forward(
            self,
            x
        ):
            return self.fc(
                self.extract_features(
                    x
                )
            ).squeeze(1)


    cnn_model = SmallCNN().to(
        DEVICE
    )

    cnn_checkpoint = torch.load(
        MODELS / "final_cnn.pt",
        map_location=DEVICE,
        weights_only=False
    )

    cnn_model.load_state_dict(
        cnn_checkpoint[
            "state_dict"
        ]
    )

    cnn_model.eval()

# ============================================================
# QUANTUM STATE-VECTOR FUNCTIONS
# ============================================================

def apply_ry_batch(
    state,
    qubit,
    theta
):

    mask = 1 << qubit

    idx0 = np.array(
        [
            i
            for i in range(
                STATE_DIM
            )
            if (
                i & mask
            ) == 0
        ],
        dtype=int
    )

    idx1 = idx0 | mask

    a = state[
        :,
        idx0
    ].copy()

    b = state[
        :,
        idx1
    ].copy()

    th = np.asarray(
        theta,
        dtype=float
    )

    if th.ndim == 0:

        c = math.cos(
            float(th) / 2.0
        )

        s = math.sin(
            float(th) / 2.0
        )

    else:

        c = np.cos(
            th / 2.0
        )[:, None]

        s = np.sin(
            th / 2.0
        )[:, None]

    out = state.copy()

    out[
        :,
        idx0
    ] = (
        c * a -
        s * b
    )

    out[
        :,
        idx1
    ] = (
        s * a +
        c * b
    )

    return out


def apply_cnot_batch(
    state,
    control,
    target
):

    mapping = np.arange(
        STATE_DIM
    )

    for i in range(
        STATE_DIM
    ):

        if (
            (
                i >> control
            ) & 1
        ) == 1:

            mapping[i] = (
                i ^
                (
                    1 << target
                )
            )

    out = np.empty_like(
        state
    )

    out[
        :,
        mapping
    ] = state

    return out


def encode_quantum_features(
    X4
):

    X4 = np.asarray(
        X4,
        dtype=float
    )

    if X4.ndim == 1:
        X4 = X4.reshape(
            1,
            -1
        )

    n = len(X4)

    state = np.zeros(
        (
            n,
            STATE_DIM
        ),
        dtype=np.float64
    )

    state[
        :,
        0
    ] = 1.0

    for q in range(
        N_QUBITS
    ):

        state = apply_ry_batch(
            state,
            q,
            np.pi *
            X4[:, q]
        )

    state = apply_cnot_batch(
        state,
        0,
        1
    )

    state = apply_cnot_batch(
        state,
        1,
        2
    )

    state = apply_cnot_batch(
        state,
        2,
        3
    )

    state = apply_cnot_batch(
        state,
        3,
        0
    )

    return state


def vqc_probability(
    X4,
    theta
):

    state = encode_quantum_features(
        X4
    )

    for layer in range(
        theta.shape[0]
    ):

        for q in range(
            N_QUBITS
        ):

            state = apply_ry_batch(
                state,
                q,
                theta[
                    layer,
                    q
                ]
            )

        state = apply_cnot_batch(
            state,
            0,
            1
        )

        state = apply_cnot_batch(
            state,
            1,
            2
        )

        state = apply_cnot_batch(
            state,
            2,
            3
        )

        state = apply_cnot_batch(
            state,
            3,
            0
        )

    readout_idx = np.array(
        [
            i
            for i in range(
                STATE_DIM
            )
            if (
                (
                    i >> 0
                ) & 1
            ) == 1
        ],
        dtype=int
    )

    p1 = np.sum(
        state[
            :,
            readout_idx
        ] ** 2,
        axis=1
    )

    return np.clip(
        p1,
        1e-7,
        1.0 - 1e-7
    )


def quantum_feature_state(
    X4
):

    X4 = np.asarray(
        X4,
        dtype=float
    )

    if X4.ndim == 1:
        X4 = X4.reshape(
            1,
            -1
        )

    state = encode_quantum_features(
        X4
    )

    second = np.roll(
        X4,
        shift=-1,
        axis=1
    )

    for q in range(
        N_QUBITS
    ):

        theta = np.pi * (
            0.5 *
            X4[:, q]
            +
            0.5 *
            second[:, q]
        )

        state = apply_ry_batch(
            state,
            q,
            theta
        )

    state = apply_cnot_batch(
        state,
        0,
        1
    )

    state = apply_cnot_batch(
        state,
        1,
        2
    )

    state = apply_cnot_batch(
        state,
        2,
        3
    )

    state = apply_cnot_batch(
        state,
        3,
        0
    )

    return state


# ============================================================
# PREPROCESSING
# ============================================================

def project_quantum(
    X,
    preprocessing
):

    X = np.asarray(
        X,
        dtype=float
    )

    if X.ndim == 1:
        X = X.reshape(
            1,
            -1
        )

    std = preprocessing[
        "standard_scaler"
    ]

    pca = preprocessing[
        "pca"
    ]

    mm = preprocessing[
        "minmax"
    ]

    X = std.transform(
        X
    )

    X = pca.transform(
        X
    )

    X = mm.transform(
        X
    )

    return np.clip(
        X,
        0.0,
        1.0
    )


def mlp_hidden_features(
    model,
    X_scaled
):

    a = np.asarray(
        X_scaled,
        dtype=float
    )

    for W, b in zip(
        model.coefs_[:-1],
        model.intercepts_[:-1]
    ):

        a = np.maximum(
            0.0,
            a @ W + b
        )

    return a


# ============================================================
# IMAGE DECODING
# ============================================================

def decode_image(
    image_value
):

    if not image_value:
        return None

    text = str(
        image_value
    )

    if text.startswith(
        "data:"
    ):

        encoded = text.split(
            ",",
            1
        )[1]

        raw = base64.b64decode(
            encoded
        )

    else:

        try:

            raw = base64.b64decode(
                text
            )

        except Exception:

            path = Path(
                text
            )

            if not path.exists():
                raise ValueError(
                    "Image is neither valid base64 nor an existing file path."
                )

            raw = path.read_bytes()

    image = Image.open(
        io.BytesIO(
            raw
        )
    ).convert(
        "RGB"
    ).resize(
        (
            64,
            64
        )
    )

    array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        array.transpose(
            2,
            0,
            1
        )
    ).unsqueeze(
        0
    ).to(
        DEVICE
    )

    return tensor


# ============================================================
# RESULT FORMAT
# ============================================================

def model_result(
    name,
    score,
    threshold=0.5,
    score_type="probability"
):

    value = float(
        np.asarray(
            score
        ).reshape(
            -1
        )[0]
    )

    prediction = (
        "MINING"
        if value >= threshold
        else "NOT_MINING"
    )

    result = {
        "model": name,
        "score": value,
        "score_type": score_type,
        "prediction": prediction,
        "class_id":
            1
            if prediction == "MINING"
            else 0,
        "threshold":
            threshold,
        "final_research_model":
            True
    }

    if score_type == "probability":

        result[
            "mining_probability_pct"
        ] = round(
            value * 100,
            2
        )

    return result


# ============================================================
# MAIN SPECTRAL INFERENCE
# ============================================================

def predict_spectral(
    features
):

    x = np.asarray(
        features,
        dtype=float
    ).reshape(
        1,
        5
    )

    if not np.all(
        np.isfinite(
            x
        )
    ):

        raise ValueError(
            "All five spectral features must be finite numbers."
        )

    results = {}


    # ---------------- MLP ----------------

    scaled = mlp_scaler.transform(
        x
    )

    mlp_prob = mlp_model.predict_proba(
        scaled
    )[0, 1]

    results[
        "mlp"
    ] = model_result(
        "MLP",
        mlp_prob
    )


    # ---------------- RANDOM FOREST ----------------

    rf_prob = rf_model.predict_proba(
        x
    )[0, 1]

    results[
        "random_forest"
    ] = model_result(
        "Random Forest",
        rf_prob
    )


    # ---------------- XGBOOST ----------------

    xgb_prob = xgb_model.predict_proba(
        x
    )[0, 1]

    results[
        "xgboost"
    ] = model_result(
        "XGBoost",
        xgb_prob
    )


    # ---------------- QUANTUM-FEATURE RANDOM FOREST ----------------

    qrf_q4 = project_quantum(
        x,
        qrf_pre
    )

    qrf_state = quantum_feature_state(
        qrf_q4
    )

    qrf_prob = qrf_model.predict_proba(
        qrf_state
    )[0, 1]

    results[
        "quantum_feature_random_forest"
    ] = model_result(
        "Quantum-Feature Random Forest",
        qrf_prob
    )

    results[
        "quantum_feature_random_forest"
    ]["architecture"] = (
        "5 spectral features -> train-only PCA/scaling -> "
        "4-qubit RY+CNOT feature map -> 16-D state-vector -> Random Forest"
    )

    results[
        "quantum_feature_random_forest"
    ]["execution"] = "classical state-vector simulation"

    results[
        "quantum_feature_random_forest"
    ]["physical_quantum_hardware"] = False


    # ---------------- QUANTUM-FEATURE XGBOOST ----------------

    qfxgb_q4 = project_quantum(
        x,
        qfxgb_pre
    )

    qfxgb_state = quantum_feature_state(
        qfxgb_q4
    )

    qfxgb_prob = qfxgb_model.predict_proba(
        qfxgb_state
    )[0, 1]

    results[
        "quantum_feature_xgboost"
    ] = model_result(
        "Quantum-Feature XGBoost",
        qfxgb_prob
    )

    results[
        "quantum_feature_xgboost"
    ]["architecture"] = (
        "5 spectral features -> train-only PCA/scaling -> "
        "4-qubit RY+CNOT feature map -> 16-D state-vector -> XGBoost"
    )

    results[
        "quantum_feature_xgboost"
    ]["execution"] = "classical state-vector simulation"

    results[
        "quantum_feature_xgboost"
    ]["physical_quantum_hardware"] = False


    # ---------------- VQC ----------------

    q4 = project_quantum(
        x,
        vqc_pre
    )

    vqc_prob = vqc_probability(
        q4,
        vqc_theta
    )[0]

    results[
        "vqc"
    ] = model_result(
        "VQC",
        vqc_prob
    )

    results[
        "vqc"
    ][
        "execution"
    ] = (
        "4-qubit classical "
        "state-vector simulation"
    )


    # ---------------- QUANTUM KERNEL SVM ----------------

    qk4 = project_quantum(
        x,
        qkernel_pre
    )

    live_state = quantum_feature_state(
        qk4
    )

    kernel = (
        live_state
        @
        qkernel_train_states.T
    ) ** 2

    qk_decision = (
        qkernel_svc
        .decision_function(
            kernel
        )
    )[0]

    qk_class = int(
        qkernel_svc.predict(
            kernel
        )[0]
    )

    results[
        "quantum_kernel_svm"
    ] = {
        "model":
            "Quantum Kernel SVM",

        "decision_score":
            float(
                qk_decision
            ),

        "score_type":
            "svm_decision_function",

        "prediction":
            "MINING"
            if qk_class == 1
            else "NOT_MINING",

        "class_id":
            qk_class,

        "qubits":
            4,

        "kernel":
            "state fidelity squared",

        "execution":
            "classical state-vector simulation",

        "physical_quantum_hardware":
            False,

        "final_research_model":
            True
    }


    # ---------------- HYBRID QUANTUM MLP ----------------

    hidden = mlp_hidden_features(
        mlp_model,
        scaled
    )

    hqmlp4 = project_quantum(
        hidden,
        hqmlp_pre
    )

    hqmlp_prob = vqc_probability(
        hqmlp4,
        hqmlp_theta
    )[0]

    results[
        "hybrid_quantum_mlp"
    ] = model_result(
        "Hybrid Quantum MLP",
        hqmlp_prob
    )

    results[
        "hybrid_quantum_mlp"
    ][
        "architecture"
    ] = (
        "MLP 16-D hidden representation "
        "-> PCA to 4 "
        "-> 4-qubit VQC"
    )


    return results


# ============================================================
# IMAGE INFERENCE
# ============================================================

def predict_image(
    image_value
):

    # Normal map-click analysis contains spectral features but no
    # image tile. CNN models are therefore not applicable.
    if image_value is None or (
        isinstance(image_value, str)
        and not image_value.strip()
    ):
        return {
            "cnn": {
                "status": "NOT_AVAILABLE",
                "message": "No tile_image supplied."
            },
            "hybrid_quantum_cnn": {
                "status": "NOT_AVAILABLE",
                "message": "No tile_image supplied."
            }
        }

    # On constrained production environments we intentionally avoid
    # importing/loading PyTorch unless explicitly enabled.
    if not CNN_RUNTIME_ENABLED:
        return {
            "cnn": {
                "status": "NOT_AVAILABLE",
                "message": "CNN runtime disabled on this deployment."
            },
            "hybrid_quantum_cnn": {
                "status": "NOT_AVAILABLE",
                "message": "CNN runtime disabled on this deployment."
            }
        }

    tensor = decode_image(
        image_value
    )

    if tensor is None:

        return {
            "cnn": {
                "status":
                    "NOT_AVAILABLE",
                "message":
                    "No tile_image supplied."
            },

            "hybrid_quantum_cnn": {
                "status":
                    "NOT_AVAILABLE",
                "message":
                    "No tile_image supplied."
            }
        }

    with torch.no_grad():

        logits = cnn_model(
            tensor
        )

        cnn_prob = torch.sigmoid(
            logits
        ).cpu().numpy()[0]

        latent = (
            cnn_model
            .extract_features(
                tensor
            )
            .cpu()
            .numpy()
        )

    cnn_result = model_result(
        "CNN",
        cnn_prob
    )

    hqcnn4 = project_quantum(
        latent,
        hqcnn_pre
    )

    hqcnn_prob = vqc_probability(
        hqcnn4,
        hqcnn_theta
    )[0]

    hqcnn_result = model_result(
        "Hybrid Quantum CNN",
        hqcnn_prob
    )

    hqcnn_result[
        "architecture"
    ] = (
        "CNN 32-D latent representation "
        "-> PCA to 4 "
        "-> 4-qubit VQC"
    )

    hqcnn_result[
        "execution"
    ] = (
        "classical state-vector simulation"
    )

    return {
        "cnn":
            cnn_result,

        "hybrid_quantum_cnn":
            hqcnn_result
    }


# ============================================================
# COMPLETE QGIF INFERENCE
# ============================================================

def predict(
    payload
):

    if "features" in payload:

        features = payload[
            "features"
        ]

    else:

        features = [
            payload.get(
                "ndvi"
            ),
            payload.get(
                "bsi"
            ),
            payload.get(
                "mndwi"
            ),
            payload.get(
                "iron_oxide"
            ),
            payload.get(
                "deg_gap"
            )
        ]

    if (
        len(features) != 5
        or
        any(
            value is None
            for value in features
        )
    ):

        raise ValueError(
            "Required feature order: "
            "[ndvi, bsi, mndwi, iron_oxide, deg_gap]"
        )

    spectral = predict_spectral(
        features
    )

    image = predict_image(
        payload.get(
            "tile_image"
        )
    )

    models = {
        **spectral,
        **image
    }

    voting_models = []

    for key, result in (
        models.items()
    ):

        if (
            isinstance(
                result,
                dict
            )
            and
            result.get(
                "class_id"
            )
            in (
                0,
                1
            )
        ):

            voting_models.append(
                int(
                    result[
                        "class_id"
                    ]
                )
            )

    if voting_models:

        mining_votes = sum(
            voting_models
        )

        consensus = (
            mining_votes /
            len(
                voting_models
            )
        )

    else:

        consensus = 0.0

    return {
        "ok":
            True,

        "feature_order":
            FEATURES,

        "models":
            models,

        "consensus": {
            "models_available":
                len(
                    voting_models
                ),

            "mining_vote_fraction":
                round(
                    consensus,
                    4
                ),

            "mining_vote_pct":
                round(
                    consensus * 100,
                    2
                ),

            "prediction":
                "MINING"
                if consensus >= 0.5
                else "NOT_MINING"
        },

        "research_execution": {
            "quantum_hardware":
                False,

            "quantum_simulation":
                "classical state-vector",

            "quantum_speedup_claimed":
                False
        }
    }


# ============================================================
# CLI
# ============================================================

def main():

    try:

        raw = sys.stdin.read()

        if not raw.strip():

            raise ValueError(
                "No JSON input received."
            )

        payload = json.loads(
            raw
        )

        output = predict(
            payload
        )

        print(
            json.dumps(
                output
            )
        )

    except Exception as error:

        print(
            json.dumps(
                {
                    "ok":
                        False,

                    "error":
                        str(
                            error
                        )
                }
            )
        )

        sys.exit(
            1
        )


if __name__ == "__main__":
    main()