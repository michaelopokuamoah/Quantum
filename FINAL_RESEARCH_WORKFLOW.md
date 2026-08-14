# QGIF Final Research Workflow

## Core pipeline
Sentinel-2 via Google Earth Engine → GEE spectral baseline → Random Forest / XGBoost / MLP / CNN → model consensus → 4-qubit state-vector quantum simulation → decision support.

## Training & Annotation
- The annotation page displays a real Sentinel-2 B8/B4/B3 thumbnail fetched through Google Earth Engine.
- No MLP/model suggestion is shown before the human label, preventing model-induced annotation bias.
- Labels: Mining, Not Mining, Uncertain.
- Uncertain annotations are stored for second review and excluded from training.
- Verified labels are stored in Firebase and copied to the local verified-training queue.
- After 20 new verified annotations, QGIF attempts automatic CNN retraining.
- A candidate CNN is promoted only when its validation evidence is not worse on both F1 and ROC-AUC than the current model.

## Quantum simulation
QGIF now contains a deterministic 4-qubit state-vector simulator implemented in the backend. It uses RY angle encoding, CNOT entanglement and a fixed variational layer. It runs on the laptop CPU and is accurately described as a quantum simulation, not physical quantum hardware. No quantum speedup is claimed.

## Presentation wording
Use: **quantum simulation**, **state-vector simulator**, **quantum-derived risk score**, **human-verified annotations**, **automatic retraining**.
Do not claim: physical quantum hardware, quantum speedup, or automatic ground truth generation.
