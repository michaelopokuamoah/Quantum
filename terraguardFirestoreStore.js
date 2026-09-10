const fs = require("fs");
const path = require("path");
const zlib = require("zlib");

const ROOT = __dirname;

const FILES = {
  state: path.join(ROOT, "qgif_monitor_state.json"),
  history: path.join(ROOT, "qgif_monitor_history.json"),
  alerts: path.join(ROOT, "qgif_monitor_alerts.json"),
  cursor: path.join(ROOT, "qgif_monitor_cursor.json"),
  location_cache: path.join(ROOT, "qgif_location_cache.json")
};

const COLLECTION = "terraguard_monitor_store";

// Keep every Firestore document comfortably below its 1 MiB limit.
const CHUNK_SIZE = 700000;

let db = null;
let initAttempted = false;
let restoreAttempted = false;

let saveTimer = null;
let saveRunning = false;
let saveAgain = false;


function readJSON(file, fallback) {
  try {
    return JSON.parse(
      fs.readFileSync(file, "utf8")
    );
  } catch {
    return fallback;
  }
}


function writeJSON(file, value) {
  fs.writeFileSync(
    file,
    JSON.stringify(value, null, 2)
  );
}


async function getDatabase() {

  if (db) {
    return db;
  }

  if (initAttempted) {
    return null;
  }

  initAttempted = true;

  if (!process.env.GOOGLE_APPLICATION_CREDENTIALS) {

    console.log(
      "[TERRAGUARD] Firestore persistence disabled locally: " +
      "GOOGLE_APPLICATION_CREDENTIALS is not set."
    );

    return null;
  }

  try {

    const {
      getApps,
      initializeApp,
      applicationDefault
    } = require("firebase-admin/app");

    const {
      getFirestore
    } = require("firebase-admin/firestore");


    if (!getApps().length) {

      initializeApp({
        credential: applicationDefault()
      });
    }


    db = getFirestore();

    db.settings({
      ignoreUndefinedProperties: true
    });


    console.log(
      "[TERRAGUARD] Firestore persistence CONNECTED."
    );

    return db;

  } catch (error) {

    console.error(
      "[TERRAGUARD] Firestore initialization failed:",
      error.message
    );

    return null;
  }
}


function encode(value) {

  const json =
    JSON.stringify(value);

  return zlib
    .gzipSync(
      Buffer.from(json, "utf8")
    )
    .toString("base64");
}


function decode(payload) {

  return JSON.parse(
    zlib
      .gunzipSync(
        Buffer.from(payload, "base64")
      )
      .toString("utf8")
  );
}


function chunksOf(text) {

  const chunks = [];

  for (
    let i = 0;
    i < text.length;
    i += CHUNK_SIZE
  ) {

    chunks.push(
      text.slice(i, i + CHUNK_SIZE)
    );
  }

  return chunks;
}


async function saveArtifact(name, value) {

  const database =
    await getDatabase();

  if (!database) {
    return;
  }

  const collection =
    database.collection(COLLECTION);

  const payload =
    encode(value);

  const chunks =
    chunksOf(payload);


  const manifestRef =
    collection.doc(
      `${name}_manifest`
    );


  let previousCount = 0;

  try {

    const previous =
      await manifestRef.get();

    if (previous.exists) {

      previousCount =
        Number(
          previous.data()?.chunk_count || 0
        );
    }

  } catch {
    previousCount = 0;
  }


  for (
    let i = 0;
    i < chunks.length;
    i++
  ) {

    await collection
      .doc(
        `${name}_${String(i).padStart(3, "0")}`
      )
      .set({

        payload:
          chunks[i],

        updated_at:
          new Date().toISOString()

      });
  }


  // Remove obsolete chunks if the newer snapshot became smaller.
  for (
    let i = chunks.length;
    i < previousCount;
    i++
  ) {

    await collection
      .doc(
        `${name}_${String(i).padStart(3, "0")}`
      )
      .delete()
      .catch(() => {});
  }


  // Write manifest last so incomplete writes are not treated as current.
  await manifestRef.set({

    chunk_count:
      chunks.length,

    updated_at:
      new Date().toISOString()

  });
}


async function loadArtifact(
  name,
  fallback
) {

  const database =
    await getDatabase();

  if (!database) {
    return fallback;
  }


  const collection =
    database.collection(COLLECTION);


  const manifest =
    await collection
      .doc(`${name}_manifest`)
      .get();


  if (!manifest.exists) {
    return fallback;
  }


  const count =
    Number(
      manifest.data()?.chunk_count || 0
    );


  if (count <= 0) {
    return fallback;
  }


  const pieces = [];


  for (
    let i = 0;
    i < count;
    i++
  ) {

    const snapshot =
      await collection
        .doc(
          `${name}_${String(i).padStart(3, "0")}`
        )
        .get();


    if (!snapshot.exists) {

      throw new Error(
        `Missing Firestore chunk ${name}_${i}`
      );
    }


    const payload =
      snapshot.data()?.payload;


    if (
      typeof payload !== "string"
    ) {

      throw new Error(
        `Invalid Firestore chunk ${name}_${i}`
      );
    }


    pieces.push(payload);
  }


  return decode(
    pieces.join("")
  );
}


async function restoreTerraGuardMonitorFromFirestore() {

  if (restoreAttempted) {
    return;
  }

  restoreAttempted = true;


  const database =
    await getDatabase();

  if (!database) {
    return;
  }


  try {

    console.log(
      "[TERRAGUARD] Looking for persistent monitoring state in Firestore..."
    );


    const remoteState =
      await loadArtifact(
        "state",
        null
      );


    // No remote state means this is the first Firestore-enabled run.
    // Keep any existing runtime state and allow the monitor to save it.
    if (
      !remoteState ||
      typeof remoteState !== "object" ||
      Array.isArray(remoteState) ||
      Object.keys(remoteState).length === 0
    ) {

      console.log(
        "[TERRAGUARD] No previous Firestore state found. " +
        "Starting/continuing current scan."
      );

      return;
    }


    const [
      remoteHistory,
      remoteAlerts,
      remoteCursor,
      remoteLocationCache
    ] = await Promise.all([

      loadArtifact(
        "history",
        []
      ),

      loadArtifact(
        "alerts",
        []
      ),

      loadArtifact(
        "cursor",
        { index: 0 }
      ),

      loadArtifact(
        "location_cache",
        {}
      )
    ]);


    writeJSON(
      FILES.state,
      remoteState
    );


    if (Array.isArray(remoteHistory)) {

      writeJSON(
        FILES.history,
        remoteHistory
      );
    }


    if (Array.isArray(remoteAlerts)) {

      writeJSON(
        FILES.alerts,
        remoteAlerts
      );
    }


    if (
      remoteCursor &&
      typeof remoteCursor === "object"
    ) {

      writeJSON(
        FILES.cursor,
        remoteCursor
      );
    }


    if (
      remoteLocationCache &&
      typeof remoteLocationCache === "object"
    ) {

      writeJSON(
        FILES.location_cache,
        remoteLocationCache
      );
    }


    console.log(
      `[TERRAGUARD] Restored ${Object.keys(remoteState).length} monitoring cells from Firestore.`
    );


    console.log(
      `[TERRAGUARD] Restored cursor index ${Number(remoteCursor?.index || 0)}.`
    );

  } catch (error) {

    console.error(
      "[TERRAGUARD] Firestore restore failed:",
      error.message
    );
  }
}


async function persistNow() {

  const database =
    await getDatabase();

  if (!database) {
    return;
  }


  if (saveRunning) {

    saveAgain = true;
    return;
  }


  saveRunning = true;


  try {

    const state =
      readJSON(
        FILES.state,
        {}
      );

    const history =
      readJSON(
        FILES.history,
        []
      );

    const alerts =
      readJSON(
        FILES.alerts,
        []
      );

    const cursor =
      readJSON(
        FILES.cursor,
        { index: 0 }
      );

    const locationCache =
      readJSON(
        FILES.location_cache,
        {}
      );


    await saveArtifact(
      "state",
      state
    );

    await saveArtifact(
      "history",
      history
    );

    await saveArtifact(
      "alerts",
      alerts
    );

    await saveArtifact(
      "cursor",
      cursor
    );

    await saveArtifact(
      "location_cache",
      locationCache
    );


    console.log(
      `[TERRAGUARD] Firestore snapshot saved: ${Object.keys(state).length} cells | cursor ${Number(cursor?.index || 0)}.`
    );

  } catch (error) {

    console.error(
      "[TERRAGUARD] Firestore save failed:",
      error.message
    );

  } finally {

    saveRunning = false;


    if (saveAgain) {

      saveAgain = false;

      scheduleTerraGuardMonitorPersistence();
    }
  }
}


function scheduleTerraGuardMonitorPersistence() {

  if (saveTimer) {

    clearTimeout(
      saveTimer
    );
  }


  saveTimer =
    setTimeout(() => {

      saveTimer = null;

      persistNow()
        .catch(error => {

          console.error(
            "[TERRAGUARD] Firestore scheduled save failed:",
            error.message
          );
        });

    }, 1500);
}


module.exports = {
  restoreTerraGuardMonitorFromFirestore,
  scheduleTerraGuardMonitorPersistence
};
