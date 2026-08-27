'use strict';

const express =
  require('express');

const {
  trainQuantumKernel,
  predictQuantumKernel,
  saveQuantumKernelModel,
  loadQuantumKernelModel
} =
  require('./quantumKernelEngine');

const router =
  express.Router();

router.get('/status', (req, res) => {
  try {
    const model =
      loadQuantumKernelModel();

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
        model.training_sample_count,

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
        'Quantum Kernel Classifier has not been trained yet.'
    });
  }
});

router.post('/train', (req, res) => {
  try {
    const {
      samples,
      threshold = 0.5
    } =
      req.body || {};

    const result =
      trainQuantumKernel(
        samples,
        {
          threshold
        }
      );

    saveQuantumKernelModel(
      result.model
    );

    return res.json({
      ok: true,

      message:
        'QGIF Quantum Kernel Classifier trained successfully.',

      model: {
        model_name:
          result.model.model_name,

        model_type:
          result.model.model_type,

        architecture:
          result.model.architecture,

        qubits:
          result.model.qubits,

        training_samples:
          result.model.training_sample_count,

        physical_quantum_hardware:
          false
      },

      training_metrics:
        result.training_metrics
    });

  } catch (error) {

    console.error(
      'Quantum Kernel training error:',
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
    } =
      req.body || {};

    const model =
      loadQuantumKernelModel();

    const result =
      predictQuantumKernel(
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

module.exports =
  router;
