# Private credentials

Private service-account files are intentionally excluded from the clean project package.

For Google Earth Engine, set the deployment environment variable `GEE_KEY_JSON` to the full JSON content of your Earth Engine service-account key. The backend also supports a local `gee-key.json` file for development, but that file must never be committed.

`firebase-service-key.json` is also ignored. The current browser Firebase integration uses `frontend/src/firebase.js`; do not expose an Admin SDK private service-account key in the frontend.
