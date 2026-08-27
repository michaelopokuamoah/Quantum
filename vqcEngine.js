'use strict';

// ============================================================
// QGIF VARIATIONAL QUANTUM CLASSIFIER — VQC
// ============================================================
// Uses the QGIF 4-qubit state-vector simulator.
//
// IMPORTANT:
// - Runs on classical CPU.
// - Simulates a gate-based quantum classifier.
// - Quantum circuit parameters are actually trained.
// - Does NOT claim physical quantum-hardware execution.
// ============================================================

const fs = require('fs');
const { runVariationalCircuit } = require('./quantumEngine');

const FEATURE_COUNT = 4;
const EPSILON = 1e-7;

// ============================================================
// HELPERS
// ============================================================

function clampProbability(value) {
  return Math.max(
    EPSILON,
    Math.min(1 - EPSILON, Number(value))
  );
}

function validateFeatures(features) {
  if (
    !Array.isArray(features) ||
    features.length !== FEATURE_COUNT
  ) {
    throw new Error(
      'Each VQC sample must contain exactly four features.'
    );
  }

  return features.map(value => {
    const n = Number(value);

    if (!Number.isFinite(n)) {
      throw new Error(
        'All VQC features must be finite numbers.'
      );
    }

    return Math.max(0, Math.min(1, n));
  });
}

function validateLabel(label) {
  const y = Number(label);

  if (y !== 0 && y !== 1) {
    throw new Error(
      'VQC labels must be binary: 0 or 1.'
    );
  }

  return y;
}

// ============================================================
// SEEDED RANDOM GENERATOR
// Reproducible model initialization
// ============================================================

function seededRandom(seed = 42) {
  let state = seed >>> 0;

  return function random() {
    state =
      (1664525 * state + 1013904223) >>> 0;

    return state / 4294967296;
  };
}

function initializeAngles(
  numberOfAngles,
  seed = 42
) {
  const random = seededRandom(seed);

  return Array.from(
    { length: numberOfAngles },
    () => {
      // Small initial quantum rotations
      return (random() - 0.5) * 0.4;
    }
  );
}

// ============================================================
// QUANTUM FORWARD PASS
// ============================================================

function quantumProbability(
  features,
  angles,
  depth = 2
) {
  const x = validateFeatures(features);

  const simulation =
    runVariationalCircuit({
      features: x,
      angles,
      depth,
      modelName:
        'QGIF Variational Quantum Classifier'
    });

  /*
    We use the average excitation probability of the
    measured qubits as the VQC binary output.

    Output:
      near 0 -> Not Mining
      near 1 -> Mining
  */

  return clampProbability(
    simulation.mean_excitation
  );
}

// ============================================================
// SINGLE-SAMPLE PREDICTION
// ============================================================

function predictVQC(
  features,
  model
) {
  if (!model || !Array.isArray(model.angles)) {
    throw new Error(
      'A trained VQC model is required.'
    );
  }

  const probability =
    quantumProbability(
      features,
      model.angles,
      model.depth
    );

  const threshold =
    Number.isFinite(model.threshold)
      ? model.threshold
      : 0.5;

  return {
    probability,
    probability_pct:
      Math.round(probability * 10000) / 100,

    prediction:
      probability >= threshold ? 1 : 0,

    class_name:
      probability >= threshold
        ? 'MINING'
        : 'NOT_MINING',

    threshold
  };
}

// ============================================================
// BINARY CROSS-ENTROPY LOSS
// ============================================================

function binaryCrossEntropy(
  probability,
  label
) {
  const p =
    clampProbability(probability);

  const y =
    validateLabel(label);

  return -(
    y * Math.log(p) +
    (1 - y) * Math.log(1 - p)
  );
}

// ============================================================
// DATASET LOSS
// ============================================================

function calculateDatasetLoss(
  samples,
  angles,
  depth
) {
  let totalLoss = 0;

  for (const sample of samples) {
    const features =
      validateFeatures(sample.features);

    const label =
      validateLabel(sample.label);

    const probability =
      quantumProbability(
        features,
        angles,
        depth
      );

    totalLoss +=
      binaryCrossEntropy(
        probability,
        label
      );
  }

  return totalLoss / samples.length;
}

// ============================================================
// PARAMETER-SHIFT GRADIENT
// ============================================================
//
// For RY gates:
//
// d f(theta) / d theta
//
// approximately:
//
// [f(theta + π/2) - f(theta - π/2)] / 2
//
// ============================================================

function calculateGradientForAngle(
  samples,
  angles,
  angleIndex,
  depth
) {
  let gradient = 0;

  for (const sample of samples) {
    const features =
      validateFeatures(sample.features);

    const label =
      validateLabel(sample.label);

    const plusAngles =
      [...angles];

    const minusAngles =
      [...angles];

    plusAngles[angleIndex] +=
      Math.PI / 2;

    minusAngles[angleIndex] -=
      Math.PI / 2;

    const probabilityPlus =
      quantumProbability(
        features,
        plusAngles,
        depth
      );

    const probabilityMinus =
      quantumProbability(
        features,
        minusAngles,
        depth
      );

    const probabilityCurrent =
      quantumProbability(
        features,
        angles,
        depth
      );

    // Parameter-shift derivative of quantum output
    const dProbability =
      (
        probabilityPlus -
        probabilityMinus
      ) / 2;

    /*
      BCE derivative:

      dL/dp =
      (p - y) /
      [p(1-p)]
    */

    const p =
      clampProbability(
        probabilityCurrent
      );

    const dLoss_dProbability =
      (p - label) /
      (p * (1 - p));

    gradient +=
      dLoss_dProbability *
      dProbability;
  }

  return gradient / samples.length;
}

// ============================================================
// EVALUATION
// ============================================================

function evaluateVQC(
  samples,
  model
) {
  if (
    !Array.isArray(samples) ||
    samples.length === 0
  ) {
    throw new Error(
      'Evaluation samples are required.'
    );
  }

  let tp = 0;
  let tn = 0;
  let fp = 0;
  let fn = 0;
  let loss = 0;

  const predictions = [];

  for (const sample of samples) {
    const label =
      validateLabel(sample.label);

    const result =
      predictVQC(
        sample.features,
        model
      );

    loss +=
      binaryCrossEntropy(
        result.probability,
        label
      );

    if (
      result.prediction === 1 &&
      label === 1
    ) {
      tp++;
    }

    if (
      result.prediction === 0 &&
      label === 0
    ) {
      tn++;
    }

    if (
      result.prediction === 1 &&
      label === 0
    ) {
      fp++;
    }

    if (
      result.prediction === 0 &&
      label === 1
    ) {
      fn++;
    }

    predictions.push({
      probability:
        result.probability,

      probability_pct:
        result.probability_pct,

      prediction:
        result.prediction,

      actual:
        label
    });
  }

  const total =
    tp + tn + fp + fn;

  const accuracy =
    total > 0
      ? (tp + tn) / total
      : 0;

  const precision =
    tp + fp > 0
      ? tp / (tp + fp)
      : 0;

  const recall =
    tp + fn > 0
      ? tp / (tp + fn)
      : 0;

  const f1 =
    precision + recall > 0
      ? (
          2 *
          precision *
          recall
        ) /
        (precision + recall)
      : 0;

  return {
    samples:
      total,

    loss:
      Math.round(
        (loss / total) * 1000000
      ) / 1000000,

    accuracy:
      Math.round(
        accuracy * 10000
      ) / 10000,

    accuracy_pct:
      Math.round(
        accuracy * 10000
      ) / 100,

    precision:
      Math.round(
        precision * 10000
      ) / 10000,

    recall:
      Math.round(
        recall * 10000
      ) / 10000,

    f1:
      Math.round(
        f1 * 10000
      ) / 10000,

    confusion_matrix: {
      true_positive: tp,
      true_negative: tn,
      false_positive: fp,
      false_negative: fn
    },

    predictions
  };
}

// ============================================================
// TRAIN VQC
// ============================================================

function trainVQC(
  samples,
  options = {}
) {
  if (
    !Array.isArray(samples) ||
    samples.length < 4
  ) {
    throw new Error(
      'VQC training requires at least four labelled samples.'
    );
  }

  // Validate dataset first
  const dataset =
    samples.map(sample => ({
      features:
        validateFeatures(
          sample.features
        ),

      label:
        validateLabel(
          sample.label
        )
    }));

  const depth =
    Math.max(
      1,
      Math.min(
        6,
        Number(options.depth) || 2
      )
    );

  const epochs =
    Math.max(
      1,
      Math.min(
        200,
        Number(options.epochs) || 25
      )
    );

  const learningRate =
    Number.isFinite(
      Number(options.learningRate)
    )
      ? Number(options.learningRate)
      : 0.08;

  const seed =
    Number.isFinite(
      Number(options.seed)
    )
      ? Number(options.seed)
      : 42;

  const threshold =
    Number.isFinite(
      Number(options.threshold)
    )
      ? Number(options.threshold)
      : 0.5;

  const numberOfAngles =
    depth * FEATURE_COUNT;

  let angles =
    Array.isArray(options.initialAngles) &&
    options.initialAngles.length ===
      numberOfAngles

      ? options.initialAngles.map(Number)

      : initializeAngles(
          numberOfAngles,
          seed
        );

  const history = [];

  // ==========================================================
  // TRAINING LOOP
  // ==========================================================

  for (
    let epoch = 1;
    epoch <= epochs;
    epoch++
  ) {

    const gradients =
      new Array(
        numberOfAngles
      ).fill(0);

    for (
      let angleIndex = 0;
      angleIndex < numberOfAngles;
      angleIndex++
    ) {

      gradients[angleIndex] =
        calculateGradientForAngle(
          dataset,
          angles,
          angleIndex,
          depth
        );
    }

    // Update quantum parameters
    for (
      let i = 0;
      i < angles.length;
      i++
    ) {

      angles[i] -=
        learningRate *
        gradients[i];
    }

    const epochLoss =
      calculateDatasetLoss(
        dataset,
        angles,
        depth
      );

    history.push({
      epoch,
      loss:
        Math.round(
          epochLoss * 1000000
        ) / 1000000
    });

    console.log(
      `[VQC] Epoch ${epoch}/${epochs} ` +
      `Loss=${epochLoss.toFixed(6)}`
    );
  }

  // ==========================================================
  // CREATE TRAINED MODEL
  // ==========================================================

  const model = {
    model_name:
      'QGIF Variational Quantum Classifier',

    model_type:
      'VQC',

    quantum_model:
      true,

    hybrid_model:
      false,

    simulator:
      'QGIF 4-Qubit State-Vector Simulator',

    hardware_execution:
      false,

    qubits:
      FEATURE_COUNT,

    depth,

    angles:
      angles.map(
        value =>
          Math.round(
            value * 1000000
          ) / 1000000
      ),

    threshold,

    feature_count:
      FEATURE_COUNT,

    feature_encoding:
      'RY angle encoding',

    entanglement:
      'CNOT ring',

    optimizer:
      'Parameter-shift gradient descent',

    learning_rate:
      learningRate,

    epochs,

    training_samples:
      dataset.length,

    seed,

    trained:
      true,

    created_at:
      new Date().toISOString()
  };

  const trainingMetrics =
    evaluateVQC(
      dataset,
      model
    );

  return {
    model,

    training_metrics:
      trainingMetrics,

    history
  };
}

// ============================================================
// SAVE TRAINED MODEL
// ============================================================

function saveVQCModel(
  model,
  filePath = './vqc_model.json'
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
// LOAD TRAINED MODEL
// ============================================================

function loadVQCModel(
  filePath = './vqc_model.json'
) {
  if (!fs.existsSync(filePath)) {
    throw new Error(
      `VQC model not found: ${filePath}`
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
    !model ||
    model.model_type !== 'VQC'
  ) {
    throw new Error(
      'Invalid VQC model file.'
    );
  }

  return model;
}

// ============================================================
// EXPORTS
// ============================================================

module.exports = {
  trainVQC,
  predictVQC,
  evaluateVQC,
  saveVQCModel,
  loadVQCModel
};