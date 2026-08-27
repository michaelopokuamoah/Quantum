'use strict';

const express = require('express');

const {
  trainHQCNN,
  predictHQCNN,
  saveHQCNNModel,
  loadHQCNNModel
} = require('./hqCnnEngine');

const router = express.Router();

router.get('/status', (req, res) => {
  try {
    const model =
      loadHQCNNModel();

    return res.json({
      ok: true,
      trained: true,
      model_name:
        model.model_name,
      model_type:
        model.model_type,
      architecture:
        model.architecture,
      qubits:
        model.qubits,
      training_samples:
        model.training_samples,
      created_at:
        model.created_at,
      physical_quantum_hardware:
        false
    });

  } catch (error) {

    return res.json({
      ok: true,
      trained: false,
      message:
        'Hybrid Quantum CNN has not been trained yet.'
    });
  }
});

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

    const result =
      trainHQCNN(
        samples,
        {
          epochs,
          learningRate,
          depth,
          threshold,
          seed
        }
      );

    saveHQCNNModel(
      result.model
    );

    return res.json({
      ok: true,

      message:
        'Hybrid Quantum CNN trained successfully.',

      model:
        result.model,

      training_metrics:
        result.training_metrics,

      training_history:
        result.training_history
    });

  } catch (error) {

    console.error(
      'HQ-CNN training error:',
      error
    );

    return res.status(500).json({
      ok: false,
      error:
        error.message
    });
  }
});

router.post('/predict', (req, res) => {
  try {
    const {
      features
    } = req.body || {};

    const model =
      loadHQCNNModel();

    const result =
      predictHQCNN(
        features,
        model
      );

    return res.json({
      ok: true,
      result
    });

  } catch (error) {

    return res.status(500).json({
      ok: false,
      error:
        error.message
    });
  }
});

module.exports = router;
