'use strict';

const express = require('express');

const {
  trainVQC,
  predictVQC,
  saveVQCModel,
  loadVQCModel
} = require('./vqcEngine');

const router = express.Router();

// ============================================================
// VQC STATUS
// ============================================================

router.get('/status', (req, res) => {
  try {
    const model = loadVQCModel('./vqc_model.json');

    return res.json({
      ok: true,
      trained: true,
      model_name: model.model_name,
      qubits: model.qubits,
      depth: model.depth,
      epochs: model.epochs,
      training_samples: model.training_samples,
      created_at: model.created_at,
      hardware_execution: false
    });

  } catch (error) {
    return res.json({
      ok: true,
      trained: false,
      message: 'VQC has not been trained yet.'
    });
  }
});

// ============================================================
// VQC TRAINING
// ============================================================

router.post('/train', (req, res) => {
  try {
    const {
      samples,
      epochs = 20,
      learningRate = 0.08,
      depth = 2,
      threshold = 0.5,
      seed = 42
    } = req.body || {};

    if (!Array.isArray(samples) || samples.length < 4) {
      return res.status(400).json({
        ok: false,
        error: 'Provide at least four labelled VQC samples.'
      });
    }

    const result = trainVQC(samples, {
      epochs,
      learningRate,
      depth,
      threshold,
      seed
    });

    saveVQCModel(
      result.model,
      './vqc_model.json'
    );

    return res.json({
      ok: true,
      message:
        'QGIF Variational Quantum Classifier trained successfully.',

      model: result.model,

      training_metrics:
        result.training_metrics,

      training_history:
        result.history
    });

  } catch (error) {
    console.error('VQC training error:', error);

    return res.status(500).json({
      ok: false,
      error: error.message
    });
  }
});

// ============================================================
// VQC PREDICTION
// ============================================================

router.post('/predict', (req, res) => {
  try {
    const { features } = req.body || {};

    if (
      !Array.isArray(features) ||
      features.length !== 4
    ) {
      return res.status(400).json({
        ok: false,
        error:
          'Provide exactly four normalized features.'
      });
    }

    const model =
      loadVQCModel('./vqc_model.json');

    const result =
      predictVQC(features, model);

    return res.json({
      ok: true,
      model:
        'QGIF Variational Quantum Classifier',
      hardware_execution: false,
      result
    });

  } catch (error) {
    console.error('VQC prediction error:', error);

    return res.status(500).json({
      ok: false,
      error: error.message
    });
  }
});

module.exports = router;