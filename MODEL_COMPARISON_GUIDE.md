# QGIF Supervisor Model Comparison

## What changed

QGIF now presents four mining-detection methods together:

1. **Google Earth Engine Spectral Baseline** — fixed, non-ML spectral rule.
2. **Random Forest** — 400-tree supervised classifier.
3. **XGBoost** — gradient-boosted tree classifier.
4. **MLP Neural Network** — 64 → 32 → 16 hidden-neuron classifier.

The comparison is visible in two places:

- **Model Results** tab: experiment design and held-out performance metrics.
- **Live Satellite Detection Engine**: live prediction/probability from all four methods plus a consensus vote for the selected map location.

## Common features

All three trained models in this comparison use the same five Sentinel-2-derived features so the comparison is fair:

- NDVI
- BSI
- MNDWI
- Iron Oxide Ratio
- Degradation Gap (`NDVI mean - NDVI 10th percentile`)

The GEE baseline uses the same current-state spectral evidence through a transparent weighted rule. Google Earth Engine is therefore described as the **data-processing/spectral baseline**, not as a machine-learning model.

## Current standardized results

Dataset: `cnn_tiles_dataset.csv`

Usable complete labeled tiles: **920**

- Mining: **184**
- Not mining: **736**
- Evaluation: **80/20 stratified holdout**, random state 42

| Method | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| GEE spectral baseline | 63.6% | 27.9% | 51.4% | 36.2% | 0.550 |
| Random Forest | **97.8%** | **94.6%** | **94.6%** | **94.6%** | **0.990** |
| XGBoost | 97.3% | 94.4% | 91.9% | 93.2% | 0.976 |
| MLP | 95.1% | 83.3% | 94.6% | 88.6% | 0.974 |

### Interpretation

The earlier 500-record experiment selected MLP as the strongest model. The new standardized 920-tile experiment produces a different ranking: **Random Forest currently ranks first**, followed closely by XGBoost and then MLP. This is valid and should not be hidden: model ranking can change when the dataset, class balance, features, or evaluation protocol changes.

For a defense, explain that the purpose of the website comparison is to make this evidence visible instead of selecting one algorithm without showing the alternatives.

## API endpoints

### Performance metrics

`GET /model-comparison/metrics`

Returns the shared experiment design, metrics, confusion matrices, and current ranking.

### Direct spectral prediction

`POST /model-comparison/predict`

Example body:

```json
{
  "ndvi_mean": 0.383,
  "ndvi_p10": 0.072,
  "bsi_mean": 0.012,
  "mndwi_mean": -0.391,
  "iron_oxide_ratio": 1.37
}
```

The endpoint returns all four predictions and the consensus result.

### Live detection

`POST /detect-live`

The existing Earth Engine endpoint now includes `model_comparison` in its response.

## Retraining

Create a Python environment and install:

```bash
pip install -r requirements-training.txt
```

Then run:

```bash
python train_model_comparison.py
```

This regenerates:

- `model_comparison_metrics.json`
- `qgif_comparison_mlp.json`
- `qgif_comparison_rf.json`
- `qgif_comparison_xgb.json`

The Node backend loads these JSON files directly, so Python/XGBoost is not required on the deployed server after training.

## Running locally

Backend:

```bash
npm install
npm start
```

Frontend:

```bash
cd frontend
npm install
npm start
```

The backend honors the `PORT` environment variable and otherwise uses port 5000.

## Credentials

Do **not** commit or share `gee-key.json` or `firebase-service-key.json`. They are ignored by Git in this version. For deployment, use the existing `GEE_KEY_JSON` environment variable or keep the private key only in your secure local/deployment environment.
