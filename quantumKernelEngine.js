'use strict';

const fs = require('fs');

const {
  applyRY,
  applyCNOT
} = require('./quantumEngine');

const N_QUBITS = 4;
const STATE_SIZE = 16;

function clamp01(value) {
  const n = Number(value);

  if (!Number.isFinite(n)) {
    return 0;
  }

  return Math.max(
    0,
    Math.min(1, n)
  );
}

function validateFiveFeatures(features) {
  if (
    !Array.isArray(features) ||
    features.length !== 5
  ) {
    throw new Error(
      'Quantum Kernel requires five QGIF spectral features.'
    );
  }

  return features.map(value => {
    const n = Number(value);

    if (!Number.isFinite(n)) {
      throw new Error(
        'All Quantum Kernel features must be numeric.'
      );
    }

    return n;
  });
}

function validateLabel(label) {
  const y = Number(label);

  if (
    y !== 0 &&
    y !== 1
  ) {
    throw new Error(
      'Quantum Kernel labels must be 0 or 1.'
    );
  }

  return y;
}

function zeroState() {
  return Array.from(
    { length: STATE_SIZE },
    (_, index) =>
      index === 0
        ? [1, 0]
        : [0, 0]
  );
}

// Convert the five QGIF spectral variables to four qubit inputs.
function mapFiveToFour(features) {
  const [
    ndvi,
    bsi,
    mndwi,
    iron,
    degradation
  ] =
    validateFiveFeatures(
      features
    );

  const q0 =
    clamp01(
      (ndvi + 1) / 2
    );

  const q1 =
    clamp01(
      bsi + 0.5
    );

  const q2 =
    clamp01(
      (mndwi + 1) / 2
    );

  const ironNormalized =
    clamp01(
      (iron - 0.8) /
      1.5
    );

  const degradationNormalized =
    clamp01(
      degradation /
      0.5
    );

  const q3 =
    clamp01(
      0.55 *
      ironNormalized +
      0.45 *
      degradationNormalized
    );

  return [
    q0,
    q1,
    q2,
    q3
  ];
}

function buildQuantumFeatureState(
  features
) {
  const x =
    mapFiveToFour(
      features
    );

  let state =
    zeroState();

  // First data encoding layer
  for (
    let qubit = 0;
    qubit < N_QUBITS;
    qubit++
  ) {
    state =
      applyRY(
        state,
        qubit,
        Math.PI *
        x[qubit]
      );
  }

  // Entanglement
  state =
    applyCNOT(
      state,
      0,
      1
    );

  state =
    applyCNOT(
      state,
      1,
      2
    );

  state =
    applyCNOT(
      state,
      2,
      3
    );

  state =
    applyCNOT(
      state,
      3,
      0
    );

  // Second nonlinear data re-uploading layer
  for (
    let qubit = 0;
    qubit < N_QUBITS;
    qubit++
  ) {

    const secondFeature =
      x[
        (qubit + 1) %
        N_QUBITS
      ];

    state =
      applyRY(
        state,
        qubit,
        Math.PI *
        (
          0.5 *
          x[qubit] +
          0.5 *
          secondFeature
        )
      );
  }

  return {
    state,
    encoded_features:
      x
  };
}

function complexInnerProduct(
  stateA,
  stateB
) {
  let real = 0;
  let imaginary = 0;

  for (
    let i = 0;
    i < stateA.length;
    i++
  ) {
    const [
      ar,
      ai
    ] =
      stateA[i];

    const [
      br,
      bi
    ] =
      stateB[i];

    // conjugate(A) * B
    real +=
      ar * br +
      ai * bi;

    imaginary +=
      ar * bi -
      ai * br;
  }

  return {
    real,
    imaginary
  };
}

function quantumKernel(
  featuresA,
  featuresB
) {
  const a =
    buildQuantumFeatureState(
      featuresA
    );

  const b =
    buildQuantumFeatureState(
      featuresB
    );

  const inner =
    complexInnerProduct(
      a.state,
      b.state
    );

  const fidelity =
    inner.real *
    inner.real +
    inner.imaginary *
    inner.imaginary;

  return Math.max(
    0,
    Math.min(
      1,
      fidelity
    )
  );
}

function predictWithModel(
  features,
  model
) {
  if (
    !model ||
    model.model_type !==
      'QUANTUM_KERNEL'
  ) {
    throw new Error(
      'Valid Quantum Kernel model required.'
    );
  }

  const x =
    validateFiveFeatures(
      features
    );

  let similarityMining = 0;
  let similarityNotMining = 0;

  let countMining = 0;
  let countNotMining = 0;

  for (
    const sample of
    model.training_samples
  ) {

    const similarity =
      quantumKernel(
        x,
        sample.features
      );

    if (
      sample.label === 1
    ) {
      similarityMining +=
        similarity;

      countMining++;
    }
    else {
      similarityNotMining +=
        similarity;

      countNotMining++;
    }
  }

  similarityMining =
    countMining > 0
      ? similarityMining /
        countMining
      : 0;

  similarityNotMining =
    countNotMining > 0
      ? similarityNotMining /
        countNotMining
      : 0;

  const denominator =
    similarityMining +
    similarityNotMining;

  const miningProbability =
    denominator > 0
      ? similarityMining /
        denominator
      : 0.5;

  const threshold =
    Number(
      model.threshold
    ) || 0.5;

  return {
    model:
      'QGIF Quantum Kernel Classifier',

    quantum_kernel:
      'State fidelity |<psi(x)|psi(z)>|^2',

    mining_similarity:
      Math.round(
        similarityMining *
        10000
      ) / 10000,

    not_mining_similarity:
      Math.round(
        similarityNotMining *
        10000
      ) / 10000,

    mining_probability_pct:
      Math.round(
        miningProbability *
        10000
      ) / 100,

    prediction:
      miningProbability >=
      threshold
        ? 'MINING'
        : 'NOT_MINING',

    class_id:
      miningProbability >=
      threshold
        ? 1
        : 0,

    threshold,

    qubits:
      4,

    physical_quantum_hardware:
      false
  };
}

function evaluateModel(
  samples,
  model
) {
  let tp = 0;
  let tn = 0;
  let fp = 0;
  let fn = 0;

  for (
    const sample of
    samples
  ) {

    const result =
      predictWithModel(
        sample.features,
        model
      );

    if (
      result.class_id === 1 &&
      sample.label === 1
    ) tp++;

    if (
      result.class_id === 0 &&
      sample.label === 0
    ) tn++;

    if (
      result.class_id === 1 &&
      sample.label === 0
    ) fp++;

    if (
      result.class_id === 0 &&
      sample.label === 1
    ) fn++;
  }

  const total =
    tp + tn + fp + fn;

  const accuracy =
    total > 0
      ? (tp + tn) /
        total
      : 0;

  const precision =
    tp + fp > 0
      ? tp /
        (tp + fp)
      : 0;

  const recall =
    tp + fn > 0
      ? tp /
        (tp + fn)
      : 0;

  const f1 =
    precision + recall > 0
      ? 2 *
        precision *
        recall /
        (
          precision +
          recall
        )
      : 0;

  return {
    samples:
      total,

    accuracy:
      Math.round(
        accuracy *
        10000
      ) / 10000,

    accuracy_pct:
      Math.round(
        accuracy *
        10000
      ) / 100,

    precision:
      Math.round(
        precision *
        10000
      ) / 10000,

    recall:
      Math.round(
        recall *
        10000
      ) / 10000,

    f1:
      Math.round(
        f1 *
        10000
      ) / 10000,

    confusion_matrix: {
      true_positive:
        tp,
      true_negative:
        tn,
      false_positive:
        fp,
      false_negative:
        fn
    }
  };
}

function trainQuantumKernel(
  samples,
  options = {}
) {
  if (
    !Array.isArray(samples) ||
    samples.length < 4
  ) {
    throw new Error(
      'Quantum Kernel training requires at least four labelled samples.'
    );
  }

  const dataset =
    samples.map(
      sample => ({
        features:
          validateFiveFeatures(
            sample.features
          ),

        label:
          validateLabel(
            sample.label
          )
      })
    );

  const model = {
    model_name:
      'QGIF Quantum Kernel Classifier',

    model_type:
      'QUANTUM_KERNEL',

    architecture:
      '4-Qubit Quantum Feature Map + Fidelity Kernel Similarity Classifier',

    kernel:
      'State fidelity squared',

    feature_map:
      'RY angle encoding + CNOT ring + data re-uploading',

    qubits:
      4,

    threshold:
      Number(
        options.threshold
      ) || 0.5,

    training_samples:
      dataset,

    training_sample_count:
      dataset.length,

    trained:
      true,

    execution:
      'Classical state-vector simulation of quantum kernel',

    physical_quantum_hardware:
      false,

    created_at:
      new Date().toISOString()
  };

  const metrics =
    evaluateModel(
      dataset,
      model
    );

  return {
    model,
    training_metrics:
      metrics
  };
}

function saveQuantumKernelModel(
  model,
  filePath =
    './quantum_kernel_model.json'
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
}

function loadQuantumKernelModel(
  filePath =
    './quantum_kernel_model.json'
) {
  if (
    !fs.existsSync(filePath)
  ) {
    throw new Error(
      'Quantum Kernel model has not been trained.'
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
    'QUANTUM_KERNEL'
  ) {
    throw new Error(
      'Invalid Quantum Kernel model.'
    );
  }

  return model;
}

module.exports = {
  trainQuantumKernel,
  predictQuantumKernel:
    predictWithModel,
  quantumKernel,
  saveQuantumKernelModel,
  loadQuantumKernelModel
};
