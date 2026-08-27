'use strict';

const express = require('express');

const {
  trainHQMLP,
  predictHQMLP,
  saveHQMLPModel,
  loadHQMLPModel
} = require('./hqMlpEngine');

const router = express.Router();

// ============================================================
// HQ-MLP STATUS
// ============================================================

router.get('/status', (req, res) => {
  try {
    const model = loadHQMLPModel('./hq_mlp_model.json');

    return res.json({
      ok: true,
      trained: true,
      model_name: model.model_name,
      model_type: model.model_type,
      architecture: model.architecture,
      classical_backbone: model.classical_backbone,
      quantum_head_type: model.quantum_head_type,
      qubits: model.qubits,
      training_samples: model.training_samples,
      created_at: model.created_at,
      physical_quantum_hardware: false
    });

  } catch (error) {
    return res.json({
      ok: true,
      trained: false,
      message: 'Hybrid Quantum MLP has not been trained yet.'
    });
  }
});

// ============================================================
// HQ-MLP TRAINING
// ============================================================

router.post('/train', (req, res) => {
  try {
    const {
      samples,
      epochs = 25,
      learningRate = 0.08,
      depth = 2,
      threshold = 0.5,
      seed = 42
    } = req.body || {};

    if (!Array.isArray(samples) || samples.length < 4) {
      return res.status(400).json({
        ok: false,
        error: 'Provide at least four labelled HQ-MLP samples.'
      });
    }

    const result = trainHQMLP(samples, {
      epochs,
      learningRate,
      depth,
      threshold,
      seed,
      mlpPath: './qgif_comparison_mlp.json'
    });

    saveHQMLPModel(
      result.model,
      './hq_mlp_model.json'
    );

    return res.json({
      ok: true,

      message:
        'QGIF Hybrid Quantum MLP trained successfully.',

      model: {
        model_name:
          result.model.model_name,

        model_type:
          result.model.model_type,

        architecture:
          result.model.architecture,

        classical_backbone:
          result.model.classical_backbone,

        quantum_head_type:
          result.model.quantum_head_type,

        qubits:
          result.model.qubits,

        training_samples:
          result.model.training_samples,

        physical_quantum_hardware:
          false
      },

      training_metrics:
        result.training_metrics,

      training_history:
        result.training_history,

      saved_model:
        'hq_mlp_model.json'
    });

  } catch (error) {
    console.error(
      'HQ-MLP training error:',
      error
    );

    return res.status(500).json({
      ok: false,
      error: error.message
    });
  }
});

// ============================================================
// HQ-MLP PREDICTION
// ============================================================

router.post('/predict', (req, res) => {
  try {
    const {
      features
    } = req.body || {};

    if (
      !Array.isArray(features) ||
      features.length !== 5
    ) {
      return res.status(400).json({
        ok: false,
        error:
          'Provide exactly five spectral features: NDVI, BSI, MNDWI, Iron Oxide Ratio and Degradation Gap.'
      });
    }

    const model =
      loadHQMLPModel(
        './hq_mlp_model.json'
      );

    const result =
      predictHQMLP(
        features,
        model,
        './qgif_comparison_mlp.json'
      );

    return res.json({
      ok: true,
      result
    });

  } catch (error) {
    console.error(
      'HQ-MLP prediction error:',
      error
    );

    return res.status(500).json({
      ok: false,
      error: error.message
    });
  }
});

module.exports = router;