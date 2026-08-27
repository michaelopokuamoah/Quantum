'use strict';

// ============================================================
// QGIF QUANTUM ENGINE
// 4-QUBIT PARAMETERISED STATE-VECTOR SIMULATOR
// ============================================================
// This runs on a classical computer and mathematically
// simulates a gate-based quantum circuit.

const N_QUBITS = 4;
const STATE_SIZE = 1 << N_QUBITS;

function clamp01(value) {
  const n = Number(value);

  if (!Number.isFinite(n)) {
    return 0;
  }

  return Math.max(0, Math.min(1, n));
}

// ------------------------------------------------------------
// Initial quantum state |0000>
// ------------------------------------------------------------

function zeroState() {
  return Array.from(
    { length: STATE_SIZE },
    (_, index) => {
      if (index === 0) {
        return [1, 0];
      }

      return [0, 0];
    }
  );
}

// ------------------------------------------------------------
// RY quantum rotation
// ------------------------------------------------------------

function applyRY(state, qubit, theta) {
  const output = state.map(([re, im]) => [re, im]);

  const cos = Math.cos(theta / 2);
  const sin = Math.sin(theta / 2);

  const bit = 1 << qubit;

  for (let i = 0; i < state.length; i++) {

    if (i & bit) {
      continue;
    }

    const j = i | bit;

    const a = state[i];
    const b = state[j];

    output[i] = [
      cos * a[0] - sin * b[0],
      cos * a[1] - sin * b[1]
    ];

    output[j] = [
      sin * a[0] + cos * b[0],
      sin * a[1] + cos * b[1]
    ];
  }

  return output;
}

// ------------------------------------------------------------
// CNOT entanglement gate
// ------------------------------------------------------------

function applyCNOT(state, control, target) {
  const output = state.map(([re, im]) => [re, im]);

  const controlBit = 1 << control;
  const targetBit = 1 << target;

  for (let i = 0; i < state.length; i++) {

    const controlActive = (i & controlBit) !== 0;
    const targetActive = (i & targetBit) !== 0;

    if (controlActive && !targetActive) {

      const j = i | targetBit;

      output[i] = [...state[j]];
      output[j] = [...state[i]];
    }
  }

  return output;
}

// ------------------------------------------------------------
// Probability of measuring a qubit as |1>
// ------------------------------------------------------------

function probabilityOne(state, qubit) {
  const bit = 1 << qubit;

  let probability = 0;

  for (let i = 0; i < state.length; i++) {

    if (i & bit) {

      const [real, imaginary] = state[i];

      probability +=
        real * real +
        imaginary * imaginary;
    }
  }

  return clamp01(probability);
}

// ------------------------------------------------------------
// Calculate complete quantum-state probabilities
// ------------------------------------------------------------

function getBasisProbabilities(state) {
  return state.map(([real, imaginary], index) => {

    const probability =
      real * real +
      imaginary * imaginary;

    return {
      state:
        `|${index.toString(2).padStart(N_QUBITS, '0')}>`,

      probability:
        Math.round(probability * 1000000) / 1000000,

      probability_pct:
        Math.round(probability * 10000) / 100
    };
  });
}

// ------------------------------------------------------------
// Return highest probability quantum states
// ------------------------------------------------------------

function getTopBasisStates(state, limit = 6) {
  return getBasisProbabilities(state)
    .sort(
      (a, b) =>
        b.probability -
        a.probability
    )
    .slice(0, limit);
}

// ------------------------------------------------------------
// Verify state normalization
// ------------------------------------------------------------

function calculateNormalization(state) {
  return state.reduce(
    (sum, [real, imaginary]) =>
      sum +
      real * real +
      imaginary * imaginary,
    0
  );
}

// ============================================================
// VARIATIONAL QUANTUM CIRCUIT
// ============================================================
//
// Four normalized features are encoded into four qubits.
//
// Example future usage:
//
// VQC
// spectral features
//       ↓
// quantum circuit
//       ↓
// mining probability
//
// HQ-MLP
// MLP latent features
//       ↓
// quantum circuit
//       ↓
// prediction
//
// HQ-CNN
// CNN image features
//       ↓
// quantum circuit
//       ↓
// prediction
//
// ============================================================

function runVariationalCircuit({
  features,
  angles = [],
  depth = 2,
  modelName = 'QGIF Variational Quantum Circuit'
}) {

  if (
    !Array.isArray(features) ||
    features.length !== N_QUBITS
  ) {
    throw new Error(
      'Quantum circuit requires exactly four input features.'
    );
  }

  const normalizedFeatures =
    features.map(clamp01);

  const circuitDepth = Math.max(
    1,
    Math.min(
      6,
      Number(depth) || 2
    )
  );

  const numberOfAngles =
    circuitDepth * N_QUBITS;

  const trainableAngles =
    Array.from(
      { length: numberOfAngles },
      (_, index) => {

        const angle =
          Number(angles[index]);

        if (Number.isFinite(angle)) {
          return angle;
        }

        return 0;
      }
    );

  let state = zeroState();

  // ==========================================================
  // STAGE 1
  // QUANTUM FEATURE ENCODING
  // ==========================================================

  for (
    let qubit = 0;
    qubit < N_QUBITS;
    qubit++
  ) {

    const angle =
      Math.PI *
      normalizedFeatures[qubit];

    state = applyRY(
      state,
      qubit,
      angle
    );
  }

  // ==========================================================
  // STAGE 2
  // VARIATIONAL QUANTUM LAYERS
  // ==========================================================

  for (
    let layer = 0;
    layer < circuitDepth;
    layer++
  ) {

    // Trainable rotations

    for (
      let qubit = 0;
      qubit < N_QUBITS;
      qubit++
    ) {

      const parameterIndex =
        layer * N_QUBITS +
        qubit;

      state = applyRY(
        state,
        qubit,
        trainableAngles[
          parameterIndex
        ]
      );
    }

    // Quantum entanglement

    state = applyCNOT(
      state,
      0,
      1
    );

    state = applyCNOT(
      state,
      1,
      2
    );

    state = applyCNOT(
      state,
      2,
      3
    );

    state = applyCNOT(
      state,
      3,
      0
    );
  }

  // ==========================================================
  // STAGE 3
  // QUANTUM MEASUREMENT
  // ==========================================================

  const qubitProbabilities = [
    probabilityOne(state, 0),
    probabilityOne(state, 1),
    probabilityOne(state, 2),
    probabilityOne(state, 3)
  ];

  const meanExcitation =
    qubitProbabilities.reduce(
      (sum, probability) =>
        sum + probability,
      0
    ) / N_QUBITS;

  const normalization =
    calculateNormalization(state);

  return {

    model:
      modelName,

    simulator:
      'QGIF 4-Qubit State-Vector Simulator',

    execution_type:
      'Classical simulation of a gate-based quantum circuit',

    physical_quantum_hardware:
      false,

    qubits:
      N_QUBITS,

    state_dimension:
      STATE_SIZE,

    circuit_depth:
      circuitDepth,

    feature_encoding:
      'RY angle encoding',

    entanglement:
      'CNOT ring',

    encoded_features:
      normalizedFeatures.map(
        value =>
          Math.round(
            value * 10000
          ) / 10000
      ),

    trainable_angles:
      trainableAngles.map(
        value =>
          Math.round(
            value * 10000
          ) / 10000
      ),

    qubit_probability_one:
      qubitProbabilities.map(
        probability =>
          Math.round(
            probability * 10000
          ) / 10000
      ),

    mean_excitation:
      Math.round(
        meanExcitation * 10000
      ) / 10000,

    normalization:
      Math.round(
        normalization * 1000000
      ) / 1000000,

    top_basis_states:
      getTopBasisStates(state),

    trained_classifier:
      false,

    quantum_model_stage:
      'SIMULATION_FOUNDATION',

    note:
      'This circuit is the reusable quantum simulation foundation for VQC, Hybrid Quantum MLP and Hybrid Quantum CNN. Classification metrics will only be produced after model training.'
  };
}

// ============================================================
// EXPORTS
// ============================================================

module.exports = {
  runVariationalCircuit,
  applyRY,
  applyCNOT,
  probabilityOne
};