'use strict';

// ============================================================
// QGIF HYBRID QUANTUM MLP — HQ-MLP
// ============================================================
//
// Classical component:
// Existing trained QGIF MLP.
//
// Quantum component:
// Trainable 4-qubit variational quantum classifier.
//
// Architecture:
// Spectral Features
//      ↓
// Frozen classical MLP
//      ↓
// Latent representation
//      ↓
// 4-feature latent projection
//      ↓
// Variational quantum circuit
//      ↓
// Mining classification
//
// Runs using a classical state-vector quantum simulator.
// ============================================================

const fs = require('fs');
const path = require('path');

const {
  trainVQC,
  predictVQC
} = require('./vqcEngine');

const INPUT_FEATURES = 5;
const QUANTUM_FEATURES = 4;

// ============================================================
// HELPERS
// ============================================================

function relu(value) {
  return Math.max(0, value);
}

function sigmoid(value) {
  return 1 / (1 + Math.exp(-value));
}

function validateRawFeatures(features) {

  if (
    !Array.isArray(features) ||
    features.length !== INPUT_FEATURES
  ) {
    throw new Error(
      'HQ-MLP requires exactly five spectral input features.'
    );
  }

  return features.map(value => {

    const n = Number(value);

    if (!Number.isFinite(n)) {
      throw new Error(
        'All HQ-MLP input features must be finite numbers.'
      );
    }

    return n;
  });
}

function validateLabel(label) {

  const y = Number(label);

  if (y !== 0 && y !== 1) {
    throw new Error(
      'HQ-MLP labels must be 0 or 1.'
    );
  }

  return y;
}

// ============================================================
// LOAD EXISTING CLASSICAL QGIF MLP
// ============================================================

function loadClassicalMLP(
  filePath = './qgif_comparison_mlp.json'
) {

  const resolved =
    path.resolve(filePath);

  if (!fs.existsSync(resolved)) {
    throw new Error(
      `Classical QGIF MLP not found: ${resolved}`
    );
  }

  const model =
    JSON.parse(
      fs.readFileSync(
        resolved,
        'utf8'
      )
    );

  if (
    !model.layers ||
    !Array.isArray(model.layers)
  ) {
    throw new Error(
      'Invalid QGIF MLP model structure.'
    );
  }

  if (!model.scaler) {
    throw new Error(
      'QGIF MLP scaler information is missing.'
    );
  }

  return model;
}

// ============================================================
// CLASSICAL MLP LATENT REPRESENTATION
// ============================================================

function extractMLPLatent(
  rawFeatures,
  mlpModel
) {

  const x =
    validateRawFeatures(rawFeatures);

  const mean =
    mlpModel.scaler.mean;

  const scale =
    mlpModel.scaler.scale;

  if (
    !Array.isArray(mean) ||
    !Array.isArray(scale)
  ) {
    throw new Error(
      'MLP scaler mean/scale missing.'
    );
  }

  let current =
    x.map(
      (value, index) =>
        (
          value -
          Number(mean[index] || 0)
        ) /
        (
          Number(scale[index]) || 1
        )
    );

  /*
    Run every hidden layer but DO NOT run
    the final sigmoid classification layer.

    This turns the existing MLP into a
    frozen feature extractor.
  */

  for (
    let layerIndex = 0;
    layerIndex <
      mlpModel.layers.length - 1;
    layerIndex++
  ) {

    const layer =
      mlpModel.layers[layerIndex];

    const next =
      new Array(
        layer.biases.length
      ).fill(0);

    for (
      let neuron = 0;
      neuron <
        layer.biases.length;
      neuron++
    ) {

      let sum =
        Number(
          layer.biases[neuron] || 0
        );

      for (
        let input = 0;
        input < current.length;
        input++
      ) {

        sum +=
          current[input] *
          Number(
            layer.weights[input][neuron] ||
            0
          );
      }

      next[neuron] =
        relu(sum);
    }

    current = next;
  }

  return current;
}

// ============================================================
// COMPRESS MLP LATENT VECTOR TO FOUR VALUES
// ============================================================

function reduceLatentToFour(latent) {

  if (
    !Array.isArray(latent) ||
    latent.length === 0
  ) {
    throw new Error(
      'MLP latent representation is empty.'
    );
  }

  const result = [];

  for (
    let group = 0;
    group < QUANTUM_FEATURES;
    group++
  ) {

    const start =
      Math.floor(
        group *
        latent.length /
        QUANTUM_FEATURES
      );

    const end =
      Math.floor(
        (group + 1) *
        latent.length /
        QUANTUM_FEATURES
      );

    const values =
      latent.slice(
        start,
        Math.max(
          start + 1,
          end
        )
      );

    const average =
      values.reduce(
        (sum, value) =>
          sum + Number(value || 0),
        0
      ) /
      values.length;

    result.push(average);
  }

  return result;
}

// ============================================================
// BUILD LATENT SCALER
// ============================================================

function buildLatentScaler(
  latentVectors
) {

  const mean =
    new Array(
      QUANTUM_FEATURES
    ).fill(0);

  const std =
    new Array(
      QUANTUM_FEATURES
    ).fill(0);

  for (
    let feature = 0;
    feature <
      QUANTUM_FEATURES;
    feature++
  ) {

    mean[feature] =
      latentVectors.reduce(
        (sum, vector) =>
          sum + vector[feature],
        0
      ) /
      latentVectors.length;

    const variance =
      latentVectors.reduce(
        (sum, vector) => {

          const diff =
            vector[feature] -
            mean[feature];

          return sum +
            diff * diff;
        },
        0
      ) /
      latentVectors.length;

    std[feature] =
      Math.sqrt(variance);

    if (
      !Number.isFinite(
        std[feature]
      ) ||
      std[feature] < 1e-8
    ) {
      std[feature] = 1;
    }
  }

  return {
    mean,
    std
  };
}

// ============================================================
// NORMALIZE LATENT VALUES FOR QUANTUM ENCODING
// ============================================================

function normalizeLatent(
  latent,
  scaler
) {

  return latent.map(
    (value, index) => {

      const z =
        (
          value -
          scaler.mean[index]
        ) /
        (
          scaler.std[index] || 1
        );

      // Map arbitrary real value into [0,1]
      return sigmoid(z);
    }
  );
}

// ============================================================
// CONVERT SATELLITE INPUT TO QUANTUM FEATURES
// ============================================================

function buildQuantumFeatures(
  rawFeatures,
  mlpModel,
  latentScaler
) {

  const latent =
    extractMLPLatent(
      rawFeatures,
      mlpModel
    );

  const reduced =
    reduceLatentToFour(
      latent
    );

  const quantumFeatures =
    normalizeLatent(
      reduced,
      latentScaler
    );

  return {
    classical_latent:
      latent,

    reduced_latent:
      reduced,

    quantum_features:
      quantumFeatures
  };
}

// ============================================================
// TRAIN HYBRID QUANTUM MLP
// ============================================================

function trainHQMLP(
  samples,
  options = {}
) {

  if (
    !Array.isArray(samples) ||
    samples.length < 4
  ) {
    throw new Error(
      'HQ-MLP requires at least four labelled samples.'
    );
  }

  const mlpPath =
    options.mlpPath ||
    './qgif_comparison_mlp.json';

  const mlpModel =
    loadClassicalMLP(
      mlpPath
    );

  const validated =
    samples.map(
      sample => ({
        features:
          validateRawFeatures(
            sample.features
          ),

        label:
          validateLabel(
            sample.label
          )
      })
    );

  // ==========================================================
  // EXTRACT CLASSICAL MLP REPRESENTATIONS
  // ==========================================================

  const latentVectors =
    validated.map(sample => {

      const latent =
        extractMLPLatent(
          sample.features,
          mlpModel
        );

      return reduceLatentToFour(
        latent
      );
    });

  // ==========================================================
  // FIT LATENT NORMALIZATION
  // ==========================================================

  const latentScaler =
    buildLatentScaler(
      latentVectors
    );

  // ==========================================================
  // BUILD QUANTUM TRAINING DATA
  // ==========================================================

  const quantumSamples =
    validated.map(
      (sample, index) => ({
        features:
          normalizeLatent(
            latentVectors[index],
            latentScaler
          ),

        label:
          sample.label
      })
    );

  // ==========================================================
  // TRAIN QUANTUM HEAD
  // ==========================================================

  const quantumResult =
    trainVQC(
      quantumSamples,
      {
        epochs:
          options.epochs || 25,

        learningRate:
          options.learningRate ||
          0.08,

        depth:
          options.depth || 2,

        threshold:
          options.threshold || 0.5,

        seed:
          options.seed || 42
      }
    );

  // ==========================================================
  // HYBRID MODEL PACKAGE
  // ==========================================================

  const hybridModel = {

    model_name:
      'QGIF Hybrid Quantum MLP',

    model_type:
      'HQ_MLP',

    architecture:
      'Frozen Classical MLP + Trainable Variational Quantum Head',

    classical_backbone:
      path.basename(mlpPath),

    classical_model:
      'QGIF MLP Neural Network',

    quantum_head_type:
      'Variational Quantum Classifier',

    qubits:
      4,

    execution:
      'Hybrid classical/quantum simulation',

    physical_quantum_hardware:
      false,

    input_features: [
      'NDVI',
      'BSI',
      'MNDWI',
      'Iron Oxide Ratio',
      'Degradation Gap'
    ],

    latent_scaler:
      latentScaler,

    quantum_head:
      quantumResult.model,

    training_samples:
      validated.length,

    trained:
      true,

    created_at:
      new Date().toISOString()
  };

  return {

    model:
      hybridModel,

    training_metrics:
      quantumResult.training_metrics,

    training_history:
      quantumResult.history,

    quantum_training_samples:
      quantumSamples
  };
}

// ============================================================
// HYBRID QUANTUM MLP PREDICTION
// ============================================================

function predictHQMLP(
  rawFeatures,
  hybridModel,
  mlpPath =
    './qgif_comparison_mlp.json'
) {

  if (
    !hybridModel ||
    hybridModel.model_type !==
      'HQ_MLP'
  ) {
    throw new Error(
      'Valid HQ-MLP model required.'
    );
  }

  const mlpModel =
    loadClassicalMLP(
      mlpPath
    );

  const representation =
    buildQuantumFeatures(
      rawFeatures,
      mlpModel,
      hybridModel.latent_scaler
    );

  const prediction =
    predictVQC(
      representation
        .quantum_features,
      hybridModel.quantum_head
    );

  return {

    model:
      'QGIF Hybrid Quantum MLP',

    architecture:
      hybridModel.architecture,

    classical_backbone:
      hybridModel.classical_backbone,

    quantum_features:
      representation
        .quantum_features
        .map(
          value =>
            Math.round(
              value * 10000
            ) / 10000
        ),

    mining_probability_pct:
      prediction.probability_pct,

    prediction:
      prediction.class_name,

    class_id:
      prediction.prediction,

    threshold:
      prediction.threshold,

    physical_quantum_hardware:
      false
  };
}

// ============================================================
// SAVE MODEL
// ============================================================

function saveHQMLPModel(
  model,
  filePath =
    './hq_mlp_model.json'
) {

  fs.writeFileSync(
    filePath,
    JSON.stringify(
      model,
      null,
      2
    ),
    'utf8'
  );

  return filePath;
}

// ============================================================
// LOAD MODEL
// ============================================================

function loadHQMLPModel(
  filePath =
    './hq_mlp_model.json'
) {

  if (
    !fs.existsSync(filePath)
  ) {
    throw new Error(
      `HQ-MLP model not found: ${filePath}`
    );
  }

  const model =
    JSON.parse(
      fs.readFileSync(
        filePath,
        'utf8'
      )
    );

  if (
    model.model_type !==
    'HQ_MLP'
  ) {
    throw new Error(
      'Invalid HQ-MLP model file.'
    );
  }

  return model;
}

// ============================================================
// EXPORTS
// ============================================================

module.exports = {
  trainHQMLP,
  predictHQMLP,
  saveHQMLPModel,
  loadHQMLPModel,
  extractMLPLatent,
  buildQuantumFeatures
};