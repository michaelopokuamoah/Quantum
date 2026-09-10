const { restoreTerraGuardMonitorFromFirestore, scheduleTerraGuardMonitorPersistence } = require("./terraguardFirestoreStore");
const fs = require("fs");
const path = require("path");
const topojson = require("topojson-client");
const countriesTopo = require("world-atlas/countries-110m.json");

const ghanaBoundary = topojson
  .feature(countriesTopo, countriesTopo.objects.countries)
  .features
  .find(f => String(f.id) === "288");

if (!ghanaBoundary) {
  throw new Error("Ghana national boundary could not be loaded.");
}

function pointInRing(lng, lat, ring) {
  let inside = false;

  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];

    const intersect =
      ((yi > lat) !== (yj > lat)) &&
      (lng < ((xj - xi) * (lat - yi)) / ((yj - yi) || 1e-12) + xi);

    if (intersect) inside = !inside;
  }

  return inside;
}

function pointInPolygon(lng, lat, polygon) {
  if (!pointInRing(lng, lat, polygon[0])) return false;

  for (let i = 1; i < polygon.length; i++) {
    if (pointInRing(lng, lat, polygon[i])) return false;
  }

  return true;
}

function pointInGhana(lng, lat) {
  const geometry = ghanaBoundary.geometry;

  if (geometry.type === "Polygon") {
    return pointInPolygon(lng, lat, geometry.coordinates);
  }

  if (geometry.type === "MultiPolygon") {
    return geometry.coordinates.some(
      polygon => pointInPolygon(lng, lat, polygon)
    );
  }

  return false;
}

const BACKEND =
  process.env.TERRAGUARD_BACKEND ||
  process.env.QGIF_BACKEND ||
  "http://localhost:5000";
const INTERVAL_MS =
  Number(process.env.TERRAGUARD_MONITOR_INTERVAL_MS) ||
  10 * 60 * 1000; // default 10 minutes

const ROOT = __dirname;

// ==========================================================
// TERRAGUARD PERSISTENT MONITOR STORAGE
// On Render:
// TERRAGUARD_MONITOR_DATA_DIR=/var/data
// ==========================================================

const MONITOR_DATA_DIR =
  process.env.TERRAGUARD_MONITOR_DATA_DIR || ROOT;

if (!fs.existsSync(MONITOR_DATA_DIR)) {
  fs.mkdirSync(MONITOR_DATA_DIR, { recursive: true });
}

const PERSISTED_MONITOR_FILES = [
  "qgif_monitor_state.json",
  "qgif_monitor_history.json",
  "qgif_monitor_alerts.json",
  "qgif_monitor_cursor.json",
  "qgif_location_cache.json"
];

function restorePersistentMonitorFiles() {

  if (MONITOR_DATA_DIR === ROOT) {
    return;
  }

  for (const name of PERSISTED_MONITOR_FILES) {

    const persistentFile =
      path.join(MONITOR_DATA_DIR, name);

    const runtimeFile =
      path.join(ROOT, name);

    try {

      if (fs.existsSync(persistentFile)) {

        fs.copyFileSync(
          persistentFile,
          runtimeFile
        );

        console.log(
          `[TERRAGUARD] Restored persistent monitor file: ${name}`
        );
      }

    } catch (error) {

      console.error(
        `[TERRAGUARD] Could not restore ${name}:`,
        error.message
      );
    }
  }
}

restorePersistentMonitorFiles();
const CSV_FILE = path.join(ROOT, "qgif_verified_sites.csv");
const STATE_FILE = path.join(ROOT, "qgif_monitor_state.json");
const HISTORY_FILE = path.join(ROOT, "qgif_monitor_history.json");
const ALERT_FILE = path.join(ROOT, "qgif_monitor_alerts.json");
const CURSOR_FILE = path.join(ROOT, "qgif_monitor_cursor.json");
const BATCH_SIZE =
  Number(process.env.TERRAGUARD_MONITOR_BATCH_SIZE) ||
  20;

function readJSON(file, fallback) {
  try {
    return JSON.parse(fs.readFileSync(file, "utf8"));
  } catch {
    return fallback;
  }
}

function saveJSON(file, data) {

  const payload =
    JSON.stringify(data, null, 2);

  // Runtime copy used by the API
  fs.writeFileSync(file, payload);

  // Persistent Render disk copy
  if (MONITOR_DATA_DIR !== ROOT) {

    const persistentFile =
      path.join(
        MONITOR_DATA_DIR,
        path.basename(file)
      );

    fs.writeFileSync(
      persistentFile,
      payload
    );
  }
  if (
    file === STATE_FILE ||
    file === HISTORY_FILE ||
    file === ALERT_FILE ||
    file === CURSOR_FILE
  ) {
    scheduleTerraGuardMonitorPersistence();
    // TERRAGUARD_FIRESTORE_SAVE_HOOK
  }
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
  const MIN_LAT = 4.7;
  const MAX_LAT = 11.2;
  const MIN_LNG = -3.3;
  const MAX_LNG = 1.3;

  const STEP = 0.20;
  const RADIUS_KM = 12;

  const sites = [];
  let id = 1;

  for (let lat = MIN_LAT; lat <= MAX_LAT; lat += STEP) {
    for (let lng = MIN_LNG; lng <= MAX_LNG; lng += STEP) {

      const fixedLat = Number(lat.toFixed(5));
      const fixedLng = Number(lng.toFixed(5));

      if (!pointInGhana(fixedLng, fixedLat)) {
        continue;
      }

      sites.push({
        site_id: `ghana_grid_${id}`,
        name: `Ghana Monitoring Cell ${id}`,
        lat: fixedLat,
        lng: fixedLng,
        radius_km: RADIUS_KM
      });

      id++;
    }
  }

  return sites;
}
const LOCATION_CACHE_FILE =
  require("path").join(__dirname, "qgif_location_cache.json");

function loadLocationCache() {
  try {
    if (!require("fs").existsSync(LOCATION_CACHE_FILE)) {
      return {};
    }

    return JSON.parse(
      require("fs").readFileSync(LOCATION_CACHE_FILE, "utf8")
    );
  } catch {
    return {};
  }
}

function saveLocationCache(cache) {
  require("fs").writeFileSync(
    LOCATION_CACHE_FILE,
    JSON.stringify(cache, null, 2)
  );
}

const locationCache = loadLocationCache();

async function resolveExactLocation(lat, lng) {
  const key = `${Number(lat).toFixed(5)},${Number(lng).toFixed(5)}`;

  if (locationCache[key]) {
    return locationCache[key];
  }

  try {
    const url =
      "https://nominatim.openstreetmap.org/reverse" +
      `?format=jsonv2&lat=${encodeURIComponent(lat)}` +
      `&lon=${encodeURIComponent(lng)}` +
      "&zoom=18&addressdetails=1";

    const response = await fetch(url, {
      headers: {
        "User-Agent": "QGIF-Geospatial-Research/1.0",
        "Accept-Language": "en"
      }
    });

    if (!response.ok) {
      throw new Error(`Reverse geocode HTTP ${response.status}`);
    }

    const result = await response.json();
    const a = result.address || {};

    const locality =
      a.village ||
      a.town ||
      a.city ||
      a.hamlet ||
      a.suburb ||
      a.neighbourhood ||
      a.locality ||
      null;

    const district =
      a.municipality ||
      a.county ||
      a.city_district ||
      a.district ||
      a.state_district ||
      null;

    const region =
      a.state ||
      a.region ||
      null;

    const resolved = {
      locality,
      district,
      region,
      country: a.country || "Ghana",
      display_name: result.display_name || null,
      osm_type: result.osm_type || null,
      osm_id: result.osm_id || null
    };

    locationCache[key] = resolved;
    saveLocationCache(locationCache);

    return resolved;

  } catch (error) {
    console.log(
      `[LOCATION LOOKUP FAILED] ${lat},${lng} | ${error.message}`
    );

    return {
      locality: null,
      district: null,
      region: null,
      country: "Ghana",
      display_name: null
    };
  }
}
function classifyTransition(previous, current) {
  if (!previous) {
    return "BASELINE_ESTABLISHED";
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

  // ========================================================
  // SATELLITE FRESHNESS GUARD
  //
  // FRESH   = 0-20 days old
  // AGING   = 21-45 days old
  // STALE   = more than 45 days old
  //
  // Only FRESH imagery can generate operational transitions
  // such as NEW_MINING.
  // ========================================================

  let satelliteAgeDays = null;

  if (satelliteDate) {
    const acquisitionTime =
      new Date(`${satelliteDate}T00:00:00Z`).getTime();

    if (Number.isFinite(acquisitionTime)) {
      satelliteAgeDays = Math.max(
        0,
        Math.floor(
          (Date.now() - acquisitionTime) / 86400000
        )
      );
    }
  }

  const freshnessStatus =
    satelliteAgeDays === null
      ? "UNKNOWN"
      : satelliteAgeDays <= 20
        ? "FRESH"
        : satelliteAgeDays <= 45
          ? "AGING"
          : "STALE";

  const alertEligible =
    freshnessStatus === "FRESH";

  const transition =
    alertEligible
      ? classifyTransition(
          previous?.prediction,
          consensus
        )
      : freshnessStatus === "AGING"
        ? "AGING_SATELLITE_NO_ALERT"
        : freshnessStatus === "STALE"
          ? "STALE_SATELLITE_NO_ALERT"
          : "UNKNOWN_SATELLITE_NO_ALERT";

  const operationalPrediction =
    alertEligible
      ? consensus
      : previous?.prediction || null;
  const resolvedLocation =
    await resolveExactLocation(site.lat, site.lng);
const record = {
    id: `${key}-${satelliteDate || Date.now()}`,
    site_id: site.site_id,
    location:
      resolvedLocation.locality ||
      resolvedLocation.district ||
      site.name,

    locality: resolvedLocation.locality,
    district: resolvedLocation.district,
    region: resolvedLocation.region,
    country: resolvedLocation.country,
    full_location: resolvedLocation.display_name,

    lat: site.lat,
    lng: site.lng,
    radius_km: site.radius_km,

    checked_at: new Date().toISOString(),
    satellite_date: satelliteDate,

    satellite_age_days: satelliteAgeDays,
    freshness_status: freshnessStatus,
    alert_eligible: alertEligible,

    previous_prediction:
      previous?.prediction || null,

    prediction: consensus,
    operational_prediction: operationalPrediction,
    mining_vote_pct: miningVote,

    transition,

    research_models:
      data.final_research_models || null
  };

  history.unshift(record);
  history.splice(1000);

  state[key] = {
    site_id: site.site_id,
    location:
      resolvedLocation.locality ||
      resolvedLocation.district ||
      site.name,

    locality: resolvedLocation.locality,
    district: resolvedLocation.district,
    region: resolvedLocation.region,
    country: resolvedLocation.country,
    full_location: resolvedLocation.display_name,

    lat: site.lat,
    lng: site.lng,
    radius_km: site.radius_km,

    satellite_date: satelliteDate,
    checked_at: record.checked_at,

    satellite_age_days: satelliteAgeDays,
    freshness_status: freshnessStatus,
    alert_eligible: alertEligible,

    previous_prediction:
      previous?.prediction || null,

    observed_prediction: consensus,
    observed_mining_vote_pct: miningVote,

    prediction: operationalPrediction,

    mining_vote_pct:
      alertEligible
        ? miningVote
        : previous?.mining_vote_pct ?? null,

    transition,

    // Keep every available final research model result
    research_models:
      data.final_research_models || null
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
    await restoreTerraGuardMonitorFromFirestore();
    // TERRAGUARD_FIRESTORE_RESTORE_HOOK

    const sites = loadSites();

    const state = readJSON(STATE_FILE, {});
    const history = readJSON(HISTORY_FILE, []);
    const alerts = readJSON(ALERT_FILE, []);

    const cursorData = readJSON(CURSOR_FILE, { index: 0 });

    let startIndex = Number(cursorData.index || 0);

    if (startIndex >= sites.length) {
      startIndex = 0;
    }

    const endIndex = Math.min(
      startIndex + BATCH_SIZE,
      sites.length
    );

    const batch = sites.slice(startIndex, endIndex);

    console.log(
      `Ghana cells: ${sites.length} total | Scanning ${startIndex + 1}-${endIndex}`
    );

    for (const site of batch) {
      try {
        await analyseSite(site, state, history, alerts);
      } catch (error) {
        console.error(
          `[MONITOR ERROR] ${site.name}: ${error.message}`
        );
      }
    }

    let nextIndex = endIndex;

    if (nextIndex >= sites.length) {
      nextIndex = 0;
      console.log("GHANA-WIDE MONITORING PASS COMPLETE.");
    }

    saveJSON(CURSOR_FILE, {
      index: nextIndex,
      updated_at: new Date().toISOString()
    });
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










