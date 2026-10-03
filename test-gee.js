const ee = require('@google/earthengine');
const key = require('./gee-key.json');

console.log({
  type: key.type,
  project_id: key.project_id,
  client_email: key.client_email,
  has_private_key: !!key.private_key
});

ee.data.authenticateViaPrivateKey(
  key,
  () => {
    ee.initialize(
      null,
      null,
      () => {
        console.log('GEE CONNECTED SUCCESSFULLY');
        process.exit(0);
      },
      err => {
        console.error('GEE INITIALIZE ERROR:', err && err.message ? err.message : err);
        process.exit(1);
      }
    );
  },
  err => {
    console.error('GEE AUTH ERROR:', err && err.message ? err.message : err);
    process.exit(1);
  }
);
