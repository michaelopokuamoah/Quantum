const KNOWN_LOCATIONS = {
  tarkwa: {
    name: "Tarkwa",
    region: "Western Region",
    lat: 5.3018,
    lng: -1.9931,
  },

  prestea: {
    name: "Prestea",
    region: "Western Region",
    lat: 5.4327,
    lng: -2.1428,
  },

  bogoso: {
    name: "Bogoso",
    region: "Western Region",
    lat: 5.5707,
    lng: -2.0099,
  },

  obuasi: {
    name: "Obuasi",
    region: "Ashanti Region",
    lat: 6.2023,
    lng: -1.6834,
  },

  konongo: {
    name: "Konongo",
    region: "Ashanti Region",
    lat: 6.6167,
    lng: -1.2167,
  },

  bibiani: {
    name: "Bibiani",
    region: "Western North Region",
    lat: 6.4635,
    lng: -2.3194,
  },

  dunkwa: {
    name: "Dunkwa-on-Offin",
    region: "Central Region",
    lat: 5.9656,
    lng: -1.7806,
  },

  kenyasi: {
    name: "Kenyasi",
    region: "Ahafo Region",
    lat: 7.0034,
    lng: -2.3364,
  },

  accra: {
    name: "Accra",
    region: "Greater Accra",
    lat: 5.6037,
    lng: -0.187,
  },

  kumasi: {
    name: "Kumasi",
    region: "Ashanti Region",
    lat: 6.6885,
    lng: -1.6244,
  },

  tamale: {
    name: "Tamale",
    region: "Northern Region",
    lat: 9.4075,
    lng: -0.8533,
  },

  koforidua: {
    name: "Koforidua",
    region: "Eastern Region",
    lat: 6.0941,
    lng: -0.2591,
  },

  sunyani: {
    name: "Sunyani",
    region: "Bono Region",
    lat: 7.3399,
    lng: -2.3268,
  },
};

const TASKS = {
  mining: {
    id: "mining_detection",
    label: "Illegal Mining Detection",
    description:
      "Run GEE baseline, Random Forest, XGBoost, MLP and CNN.",
  },

  pit: {
    id: "pit_collapse",
    label: "Pit Collapse Assessment",
    description:
      "Evaluate terrain, hydrology, rainfall and mining disturbance.",
  },

  water: {
    id: "water_contamination",
    label: "Water Contamination Assessment",
    description:
      "Evaluate water quality and contamination susceptibility.",
  },

  quantum: {
    id: "quantum_fusion",
    label: "Quantum Risk Fusion",
    description:
      "Run the 4-qubit state-vector decision simulation.",
  },

  timeline: {
    id: "temporal_change",
    label: "Temporal Change Analysis",
    description:
      "Evaluate historical satellite degradation patterns.",
  },

  monitoring: {
    id: "monitoring",
    label: "Continuous Monitoring",
    description:
      "Determine whether continued satellite surveillance is required.",
  },

  report: {
    id: "report",
    label: "Integrated Assessment",
    description:
      "Generate findings and recommended actions.",
  },
};

function normalize(text = "") {
  return String(text)
    .toLowerCase()
    .replace(/[^a-z0-9\s.-]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function findNamedLocation(question = "") {
  const q = normalize(question);

  for (const [key, value] of Object.entries(KNOWN_LOCATIONS)) {
    if (q.includes(key)) {
      return { ...value };
    }
  }

  return null;
}

function detectTasks(question = "") {
  const q = normalize(question);
  const selected = new Set();

  const has = (...words) =>
    words.some((word) => q.includes(word));

  const fullAssessment = has(
    "full assessment",
    "complete assessment",
    "everything",
    "all risks",
    "overall risk",
    "comprehensive",
    "assess this area",
    "analyse this area",
    "analyze this area"
  );

  if (
    fullAssessment ||
    has(
      "mining",
      "galamsey",
      "illegal mining",
      "excavation",
      "mine"
    )
  ) {
    selected.add("mining");
  }

  if (
    fullAssessment ||
    has(
      "pit",
      "collapse",
      "slope failure",
      "ground failure",
      "stability"
    )
  ) {
    selected.add("pit");
  }

  if (
    fullAssessment ||
    has(
      "water",
      "mercury",
      "arsenic",
      "contamination",
      "pollution",
      "river",
      "turbidity"
    )
  ) {
    selected.add("water");
  }

  if (
    fullAssessment ||
    has(
      "quantum",
      "priority",
      "combined risk",
      "overall score",
      "fusion"
    )
  ) {
    selected.add("quantum");
  }

  if (
    has(
      "history",
      "historical",
      "change over time",
      "trend",
      "temporal",
      "worsened"
    )
  ) {
    selected.add("timeline");
  }

  if (
    has(
      "monitor",
      "watch",
      "early warning",
      "alert",
      "continuous"
    )
  ) {
    selected.add("monitoring");
  }

  if (
    fullAssessment ||
    has(
      "report",
      "summary",
      "recommend",
      "what should",
      "action"
    )
  ) {
    selected.add("report");
  }

  // Default autonomous workflow.
  if (selected.size === 0) {
    selected.add("mining");
    selected.add("water");
    selected.add("quantum");
    selected.add("report");
  }

  // Quantum requires analytical evidence.
  if (selected.has("quantum")) {
    selected.add("mining");
  }

  const order = [
    "mining",
    "pit",
    "water",
    "timeline",
    "quantum",
    "monitoring",
    "report",
  ];

  return order.filter((key) => selected.has(key));
}

function resolveTarget({
  question,
  region,
  lat,
  lng,
  regionData = {},
}) {
  const suppliedLat = Number(lat);
  const suppliedLng = Number(lng);

  if (
    Number.isFinite(suppliedLat) &&
    Number.isFinite(suppliedLng)
  ) {
    return {
      name: region || "Selected Map Location",
      region: region || null,
      lat: suppliedLat,
      lng: suppliedLng,
      source: "map_coordinates",
    };
  }

  const namedLocation = findNamedLocation(question);

  if (namedLocation) {
    return {
      ...namedLocation,
      source: "request_text",
    };
  }

  if (region && regionData[region]) {
    return {
      name: region,
      region,
      lat: Number(regionData[region].lat),
      lng: Number(regionData[region].lng),
      source: "selected_region",
    };
  }

  const fallbackRegion = "Western Region";

  const fallback =
    regionData[fallbackRegion] || {
      lat: 5.31,
      lng: -1.99,
    };

  return {
    name: fallbackRegion,
    region: fallbackRegion,
    lat: Number(fallback.lat),
    lng: Number(fallback.lng),
    source: "default",
  };
}

function buildPlan(question) {
  const taskKeys = detectTasks(question);

  return taskKeys.map((key, index) => ({
    order: index + 1,
    key,
    ...TASKS[key],
  }));
}

function severityFromPct(value) {
  const score = Number(value) || 0;

  if (score >= 75) return "critical";
  if (score >= 55) return "high";
  if (score >= 35) return "medium";

  return "low";
}

function buildFindings(live) {
  const findings = [];

  const comparison = live?.model_comparison || {};

  const miningVotes =
    comparison?.consensus?.mining_votes || 0;

  const totalMethods =
    comparison?.consensus?.total_methods || 5;

  const miningScore =
    Number(live?.mining_detection?.score) || 0;

  const waterScore =
    Number(live?.water_contamination?.score) || 0;

  const quantumScore =
    Number(
      comparison?.quantum_simulation
        ?.quantum_risk_score_pct
    ) || 0;

  findings.push({
    severity: severityFromPct(miningScore),

    text:
      `Mining disturbance score is ${miningScore.toFixed(
        0
      )}%. ` +
      `Model consensus is ${miningVotes}/${totalMethods}.`,
  });

  findings.push({
    severity: severityFromPct(waterScore),

    text:
      `Satellite-derived water contamination susceptibility ` +
      `is ${waterScore.toFixed(0)}%. ` +
      `This is a remote-sensing risk proxy and not a laboratory heavy-metal measurement.`,
  });

  findings.push({
    severity: severityFromPct(quantumScore),

    text:
      `The 4-qubit simulated decision layer produced an integrated ` +
      `quantum risk score of ${quantumScore.toFixed(1)}%.`,
  });

  return findings;
}

function buildSummary({
  question,
  target,
  plan,
  live,
}) {
  const comparison =
    live?.model_comparison || {};

  const miningScore =
    Number(live?.mining_detection?.score) || 0;

  const waterScore =
    Number(live?.water_contamination?.score) || 0;

  const quantumScore =
    Number(
      comparison?.quantum_simulation
        ?.quantum_risk_score_pct
    ) || 0;

  const votes =
    comparison?.consensus?.mining_votes || 0;

  const total =
    comparison?.consensus?.total_methods || 5;

  const overall = Math.max(
    miningScore,
    waterScore,
    quantumScore
  );

  const risk =
    overall >= 75
      ? "CRITICAL"
      : overall >= 55
      ? "HIGH"
      : overall >= 35
      ? "MEDIUM"
      : "LOW";

  return (
    `QGIF interpreted the request "${question}" and automatically ` +
    `created a ${plan.length}-step analysis plan for ${target.name}. ` +
    `Live Sentinel-2 evidence was processed through the GEE baseline ` +
    `and the available trained models. ` +
    `Mining consensus is ${votes}/${total}, ` +
    `mining disturbance is ${miningScore.toFixed(0)}%, ` +
    `water contamination susceptibility is ${waterScore.toFixed(
      0
    )}%, ` +
    `and the quantum decision score is ${quantumScore.toFixed(
      1
    )}%. ` +
    `The integrated priority level is ${risk}.`
  );
}

function buildActions(live) {
  const actions = [];

  const miningScore =
    Number(live?.mining_detection?.score) || 0;

  const waterScore =
    Number(live?.water_contamination?.score) || 0;

  const quantumScore =
    Number(
      live?.model_comparison?.quantum_simulation
        ?.quantum_risk_score_pct
    ) || 0;

  if (miningScore >= 55) {
    actions.push(
      "Prioritize this location for field verification of suspected mining disturbance."
    );
  } else {
    actions.push(
      "Continue satellite monitoring because current mining evidence is not strong enough for escalation on its own."
    );
  }

  if (waterScore >= 40) {
    actions.push(
      "Collect field water samples for laboratory mercury and arsenic testing."
    );
  } else {
    actions.push(
      "Maintain periodic water-quality surveillance."
    );
  }

  if (quantumScore >= 55) {
    actions.push(
      "Escalate the location in the integrated environmental-priority queue."
    );
  }

  actions.push(
    "Retain coordinates, satellite date and model outputs as the evidence record."
  );

  return actions;
}

module.exports = {
  detectTasks,
  resolveTarget,
  buildPlan,
  buildFindings,
  buildSummary,
  buildActions,
  KNOWN_LOCATIONS,
};
