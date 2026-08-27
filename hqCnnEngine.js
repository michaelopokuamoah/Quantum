'use strict';

const fs = require('fs');
const path = require('path');
const { trainVQC, predictVQC } = require('./vqcEngine');

const INPUT_FEATURES = 5;

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

function validateFeatures(features) {
  if (!Array.isArray(features) || features.length !== INPUT_FEATURES) {
    throw new Error(
      'HQ-CNN requires 5 features: NDVI, BSI, MNDWI, Iron Oxide Ratio and Degradation Gap.'
    );
  }

  return features.map(v => {
    const n = Number(v);
    if (!Number.isFinite(n)) {
      throw new Error('All HQ-CNN features must be numeric.');
    }
    return n;
  });
}

function validateLabel(label) {
  const y = Number(label);

  if (y !== 0 && y !== 1) {
    throw new Error('HQ-CNN labels must be 0 or 1.');
  }

  return y;
}

function loadCNN(filePath = './qgif_image_cnn.json') {
  const resolved = path.resolve(filePath);

  if (!fs.existsSync(resolved)) {
    throw new Error(`CNN model not found: ${resolved}`);
  }

  const model = JSON.parse(
    fs.readFileSync(resolved, 'utf8')
  );

  if (!model.weights) {
    throw new Error('Invalid CNN model: weights missing.');
  }

  return model;
}

function buildTile(features) {
  const [ndvi, bsi, mndwi, ior] =
    validateFeatures(features);

  const size = 64;

  const data =
    new Float32Array(
      3 * size * size
    );

  for (let yy = 0; yy < size; yy++) {
    const y = yy * 200 / size;

    for (let xx = 0; xx < size; xx++) {
      const x = xx * 200 / size;

      const n1 =
        (
          Math.sin(x * 0.3) *
          Math.cos(y * 0.3) +
          1
        ) / 2;

      const n2 =
        (
          Math.sin(x * 0.7 + 1) *
          Math.cos(y * 0.5 + 2) +
          1
        ) / 2;

      let r;
      let g;
      let b;

      if (mndwi > 0.1) {
        r = 20 + n1 * 30;
        g = 60 + n1 * 40;
        b = 150 + n2 * 80;
      }
      else if (ndvi > 0.5) {
        r = 180 + n1 * 60;
        g = 40 + n1 * 30;
        b = 20 + n2 * 20;
      }
      else if (bsi > 0.1 || ior > 1.5) {
        r = 140 + n1 * 60;
        g = 80 + n2 * 40;
        b = 30 + n1 * 20;
      }
      else {
        r = 100 + n1 * 40;
        g = 120 + n2 * 50;
        b = 30 + n1 * 20;
      }

      const index =
        yy * size + xx;

      data[index] =
        Math.floor(r) / 255;

      data[
        size * size + index
      ] =
        Math.floor(g) / 255;

      data[
        2 * size * size + index
      ] =
        Math.floor(b) / 255;
    }
  }

  return data;
}

function conv2d(
  input,
  inChannels,
  height,
  width,
  weights,
  bias,
  outChannels
) {
  const output =
    new Float32Array(
      outChannels *
      height *
      width
    );

  for (
    let outChannel = 0;
    outChannel < outChannels;
    outChannel++
  ) {

    for (
      let y = 0;
      y < height;
      y++
    ) {

      for (
        let x = 0;
        x < width;
        x++
      ) {

        let sum =
          Number(
            bias[outChannel] || 0
          );

        for (
          let inChannel = 0;
          inChannel < inChannels;
          inChannel++
        ) {

          for (
            let ky = 0;
            ky < 3;
            ky++
          ) {

            const iy =
              y + ky - 1;

            if (
              iy < 0 ||
              iy >= height
            ) continue;

            for (
              let kx = 0;
              kx < 3;
              kx++
            ) {

              const ix =
                x + kx - 1;

              if (
                ix < 0 ||
                ix >= width
              ) continue;

              sum +=
                input[
                  inChannel *
                  height *
                  width +
                  iy *
                  width +
                  ix
                ] *
                weights[
                  outChannel
                ][
                  inChannel
                ][
                  ky
                ][
                  kx
                ];
            }
          }
        }

        output[
          outChannel *
          height *
          width +
          y *
          width +
          x
        ] =
          Math.max(0, sum);
      }
    }
  }

  return output;
}

function maxPool(
  input,
  channels,
  height,
  width
) {
  const outputHeight =
    Math.floor(height / 2);

  const outputWidth =
    Math.floor(width / 2);

  const output =
    new Float32Array(
      channels *
      outputHeight *
      outputWidth
    );

  for (
    let channel = 0;
    channel < channels;
    channel++
  ) {

    for (
      let y = 0;
      y < outputHeight;
      y++
    ) {

      for (
        let x = 0;
        x < outputWidth;
        x++
      ) {

        let maximum =
          -Infinity;

        for (
          let dy = 0;
          dy < 2;
          dy++
        ) {

          for (
            let dx = 0;
            dx < 2;
            dx++
          ) {

            const value =
              input[
                channel *
                height *
                width +
                (y * 2 + dy) *
                width +
                (x * 2 + dx)
              ];

            if (
              value > maximum
            ) {
              maximum = value;
            }
          }
        }

        output[
          channel *
          outputHeight *
          outputWidth +
          y *
          outputWidth +
          x
        ] =
          maximum;
      }
    }
  }

  return {
    data: output,
    h: outputHeight,
    w: outputWidth
  };
}

function extractCNNLatent(
  features,
  cnn
) {
  const W = cnn.weights;

  const tile =
    buildTile(features);

  let x =
    conv2d(
      tile,
      3,
      64,
      64,
      W['features.0.weight'],
      W['features.0.bias'],
      8
    );

  let pooled =
    maxPool(
      x,
      8,
      64,
      64
    );

  x =
    conv2d(
      pooled.data,
      8,
      pooled.h,
      pooled.w,
      W['features.3.weight'],
      W['features.3.bias'],
      16
    );

  pooled =
    maxPool(
      x,
      16,
      pooled.h,
      pooled.w
    );

  x =
    conv2d(
      pooled.data,
      16,
      pooled.h,
      pooled.w,
      W['features.6.weight'],
      W['features.6.bias'],
      32
    );

  const spatial =
    pooled.h * pooled.w;

  const latent =
    new Array(32).fill(0);

  for (
    let channel = 0;
    channel < 32;
    channel++
  ) {

    let sum = 0;

    for (
      let i = 0;
      i < spatial;
      i++
    ) {
      sum +=
        x[
          channel *
          spatial +
          i
        ];
    }

    latent[channel] =
      sum / spatial;
  }

  return latent;
}

function reduceToFour(latent) {
  const result = [];

  for (
    let group = 0;
    group < 4;
    group++
  ) {

    const start =
      group * 8;

    const values =
      latent.slice(
        start,
        start + 8
      );

    result.push(
      values.reduce(
        (sum, value) =>
          sum +
          Number(value || 0),
        0
      ) /
      values.length
    );
  }

  return result;
}

function buildScaler(vectors) {
  const mean =
    new Array(4).fill(0);

  const std =
    new Array(4).fill(1);

  for (
    let feature = 0;
    feature < 4;
    feature++
  ) {

    mean[feature] =
      vectors.reduce(
        (sum, vector) =>
          sum +
          vector[feature],
        0
      ) /
      vectors.length;

    const variance =
      vectors.reduce(
        (sum, vector) => {

          const difference =
            vector[feature] -
            mean[feature];

          return sum +
            difference *
            difference;

        },
        0
      ) /
      vectors.length;

    std[feature] =
      Math.sqrt(variance);

    if (
      !Number.isFinite(std[feature]) ||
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

function normalize(
  vector,
  scaler
) {
  return vector.map(
    (value, index) =>
      sigmoid(
        (
          value -
          scaler.mean[index]
        ) /
        (
          scaler.std[index] || 1
        )
      )
  );
}

function trainHQCNN(
  samples,
  options = {}
) {
  if (
    !Array.isArray(samples) ||
    samples.length < 4
  ) {
    throw new Error(
      'HQ-CNN requires at least four labelled samples.'
    );
  }

  const cnnPath =
    options.cnnPath ||
    './qgif_image_cnn.json';

  const cnn =
    loadCNN(cnnPath);

  const dataset =
    samples.map(
      sample => ({
        features:
          validateFeatures(
            sample.features
          ),

        label:
          validateLabel(
            sample.label
          )
      })
    );

  const reducedVectors =
    dataset.map(
      sample =>
        reduceToFour(
          extractCNNLatent(
            sample.features,
            cnn
          )
        )
    );

  const latentScaler =
    buildScaler(
      reducedVectors
    );

  const quantumSamples =
    dataset.map(
      (sample, index) => ({
        features:
          normalize(
            reducedVectors[index],
            latentScaler
          ),

        label:
          sample.label
      })
    );

  const quantum =
    trainVQC(
      quantumSamples,
      {
        epochs:
          Number(
            options.epochs
          ) || 20,

        learningRate:
          Number(
            options.learningRate
          ) || 0.08,

        depth:
          Number(
            options.depth
          ) || 2,

        threshold:
          Number(
            options.threshold
          ) || 0.5,

        seed:
          Number(
            options.seed
          ) || 42
      }
    );

  const model = {
    model_name:
      'QGIF Hybrid Quantum CNN',

    model_type:
      'HQ_CNN',

    architecture:
      'Frozen CNN Feature Extractor + Trainable 4-Qubit Variational Quantum Classifier',

    classical_backbone:
      path.basename(cnnPath),

    cnn_latent_features:
      32,

    quantum_features:
      4,

    qubits:
      4,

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
      quantum.model,

    training_samples:
      dataset.length,

    trained:
      true,

    execution:
      'Hybrid classical CNN with state-vector quantum simulation',

    physical_quantum_hardware:
      false,

    created_at:
      new Date().toISOString()
  };

  return {
    model,
    training_metrics:
      quantum.training_metrics,
    training_history:
      quantum.history
  };
}

function predictHQCNN(
  features,
  model,
  cnnPath =
    './qgif_image_cnn.json'
) {
  if (
    !model ||
    model.model_type !==
      'HQ_CNN'
  ) {
    throw new Error(
      'Valid HQ-CNN model required.'
    );
  }

  const cnn =
    loadCNN(cnnPath);

  const latent =
    extractCNNLatent(
      features,
      cnn
    );

  const reduced =
    reduceToFour(latent);

  const quantumFeatures =
    normalize(
      reduced,
      model.latent_scaler
    );

  const prediction =
    predictVQC(
      quantumFeatures,
      model.quantum_head
    );

  return {
    model:
      model.model_name,

    architecture:
      model.architecture,

    quantum_features:
      quantumFeatures.map(
        value =>
          Math.round(
            value * 10000
          ) / 10000
      ),

    mining_probability_pct:
      prediction.probability_pct,

    prediction:
      prediction.class_name,

    threshold:
      prediction.threshold,

    qubits:
      4,

    physical_quantum_hardware:
      false
  };
}

function saveHQCNNModel(
  model,
  filePath =
    './hq_cnn_model.json'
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

function loadHQCNNModel(
  filePath =
    './hq_cnn_model.json'
) {
  if (!fs.existsSync(filePath)) {
    throw new Error(
      'HQ-CNN model has not been trained.'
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
    'HQ_CNN'
  ) {
    throw new Error(
      'Invalid HQ-CNN model.'
    );
  }

  return model;
}

module.exports = {
  trainHQCNN,
  predictHQCNN,
  saveHQCNNModel,
  loadHQCNNModel
};
