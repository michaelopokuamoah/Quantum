const fs = require("fs");
const path = require("path");

const BACKEND = "http://localhost:5000";
const INTERVAL_MS = 10 * 60 * 1000; // 10 minutes

const ROOT = __dirname;
const CSV_FILE = path.join(ROOT, "qgif_verified_sites.csv");
const STATE_FILE = path.join(ROOT, "qgif_monitor_state.json");
const HISTORY_FILE = path.join(ROOT, "qgif_monitor_history.json");
const ALERT_FILE = path.join(ROOT, "qgif_monitor_alerts.json");

function readJSON(file, fallback) {
  try {
    return JSON.parse(fs.readFileSync(file, "utf8"));
  } catch {
    return fallback;
  }
}

function saveJSON(file, data) {
  fs.writeFileSync(file, JSON.stringify(data, null, 2));
}

function parseCSVLine(line) {
  const out = [];
  let current = "";
  let quoted = false;

  for (let i = 0; i < line.length; i++) {
    const c = line[i];

    if (c === '"') {
      if (quoted && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        quoted = !quoted;
      }
    } else if (c === "," && !quoted) {
      out.push(current);
      current = "";
    } else {
      current += c;
    }
  }

  out.push(current);
  return out;
}

function loadSites() {
  const text = fs.readFileSync(CSV_FILE, "utf8");
  const lines = text.split(/\r?\n/).filter(Boolean);

  const headers = parseCSVLine(lines[0]);

  const unique = new Map();

  for (const line of lines.slice(1)) {
    const values = parseCSVLine(line);
    const row = {};

    headers.forEach((h, i) => {
      row[h] = values[i] ?? "";
    });

    const lat = Number(row.lat);
    const lng = Number(row.lng);

    if (!Number.isFinite(lat) || !Number.isFinite(lng)) continue;

    const key = `${lat.toFixed(5)},${lng.toFixed(5)}`;

    if (!unique.has(key)) {
      unique.set(key, {
        site_id: row.site_id,
        name: row.location_name || row.site_id || key,
        lat,
        lng,
        radius_km: Number(row.radius_km || 1)
      });
    }
  }

  return [...unique.values()];
}

function classifyTransition(previous, current) {
  if (!previous) {
    return current === "MINING" ? "MINING_DETECTED" : "BASELINE_ESTABLISHED";
  }

  if (previous === "NOT_MINING" && current === "MINING") {
    return "NEW_MINING";
  }

  if (previous === "MINING" && current === "MINING") {
    return "STILL_MINING";
  }

  if (previous === "MINING" && current === "NOT_MINING") {
    return "RECOVERING_OR_INACTIVE";
  }

  if (previous === "NOT_MINING" && current === "NOT_MINING") {
    return "NO_MINING_CHANGE";
  }

  return "UNCERTAIN";
}

async function analyseSite(site, state, history, alerts) {
  const response = await fetch(`${BACKEND}/detect-live`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      lat: site.lat,
      lng: site.lng,
      radius: site.radius_km
    })
  });

  if (!response.ok) {
    throw new Error(`Backend ${response.status}: ${await response.text()}`);
  }

  const data = await response.json();

  const satelliteDate =
    data.satellite_date ||
    data.current_image_date ||
    data.image_date ||
    data?.gee?.satellite_date ||
    null;

  const consensus =
    data?.final_research_models?.consensus?.prediction ||
    "UNCERTAIN";

  const miningVote =
    Number(data?.final_research_models?.consensus?.mining_vote_pct ?? 0);

  const key = `${site.lat.toFixed(5)},${site.lng.toFixed(5)}`;
  const previous = state[key] || null;

  // Do not repeatedly analyse the same satellite acquisition.
  if (
    previous &&
    satelliteDate &&
    previous.satellite_date === satelliteDate
  ) {
    console.log(
      `[NO NEW IMAGE] ${site.name} | Sentinel-2 ${satelliteDate}`
    );
    return;
  }

  const transition = classifyTransition(
    previous?.prediction,
    consensus
  );

  const record = {
    id: `${key}-${satelliteDate || Date.now()}`,
    site_id: site.site_id,
    location: site.name,
    lat: site.lat,
    lng: site.lng,
    radius_km: site.radius_km,

    checked_at: new Date().toISOString(),
    satellite_date: satelliteDate,

    previous_prediction:
      previous?.prediction || null,

    prediction: consensus,
    mining_vote_pct: miningVote,

    transition,

    research_models:
      data.final_research_models || null
  };

  history.unshift(record);
  history.splice(1000);

  state[key] = {
    satellite_date: satelliteDate,
    prediction: consensus,
    mining_vote_pct: miningVote,
    checked_at: record.checked_at
  };

  if (
    transition === "NEW_MINING" ||
    transition === "MINING_DETECTED" ||
    transition === "RECOVERING_OR_INACTIVE"
  ) {
    alerts.unshift(record);
    alerts.splice(250);

    console.log(
      `\n[QGIF ALERT] ${transition}` +
      `\nLocation: ${site.name}` +
      `\nGPS: ${site.lat}, ${site.lng}` +
      `\nSatellite: ${satelliteDate || "unknown"}` +
      `\nConsensus: ${consensus}` +
      `\nMining votes: ${miningVote}%\n`
    );
  } else {
    console.log(
      `[${transition}] ${site.name} | ${consensus} | ${miningVote}%`
    );
  }
}

let running = false;

async function runMonitoringCycle() {
  if (running) return;

  running = true;

  console.log(
    `\n========================================`
  );
  console.log(
    `QGIF AUTOMATIC MONITOR ${new Date().toISOString()}`
  );
  console.log(
    `========================================`
  );

  try {
    const sites = loadSites();

    const state = readJSON(STATE_FILE, {});
    const history = readJSON(HISTORY_FILE, []);
    const alerts = readJSON(ALERT_FILE, []);

    console.log(`Monitoring ${sites.length} unique locations.`);

    for (const site of sites) {
      try {
        await analyseSite(
          site,
          state,
          history,
          alerts
        );
      } catch (error) {
        console.error(
          `[MONITOR ERROR] ${site.name}: ${error.message}`
        );
      }
    }

    saveJSON(STATE_FILE, state);
    saveJSON(HISTORY_FILE, history);
    saveJSON(ALERT_FILE, alerts);

    console.log("Monitoring cycle complete.");
  } catch (error) {
    console.error("QGIF monitor failure:", error.message);
  } finally {
    running = false;
  }
}

console.log("QGIF Automatic Sentinel-2 Monitor started.");
console.log("Check interval: 10 minutes.");

runMonitoringCycle();

setInterval(
  runMonitoringCycle,
  INTERVAL_MS
);
