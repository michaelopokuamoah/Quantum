TERRAGUARD AI - GROUND TRUTH V1 FINAL
======================================

STATUS
------
Frozen source-corroborated reference dataset.

REFERENCE DATA
--------------
Total reference locations: 22
Mining: 11
Not mining: 11

Train: 14
Validation: 4
Locked test: 4

LABEL SCOPE
-----------
The positive class represents mining-related surface land use
or surface disturbance.

It must NOT automatically be interpreted as proof that mining
at a location is illegal.

GROUND-TRUTH PRINCIPLE
----------------------
Reference labels were established independently from the five
TerraGuard predictor features.

Satellite feature values must not be used to relabel a site
simply because a value is statistically unusual.

SATELLITE FEATURES
------------------
NDVI
BSI
MNDWI
Iron-oxide ratio
Degradation gap

SENTINEL-2 PROVENANCE
---------------------
Valid-pixel count: recorded
Scene count: recorded
SCL clear-pixel masking: recorded
Reference date window: checked

TEST-SET POLICY
---------------
The four locked test records are reserved for final evaluation.

They must not be used for:

- fitting models
- fitting scalers
- PCA
- feature selection
- threshold selection
- hyperparameter tuning
- model selection
- development outlier decisions

VALIDATION STATUS
-----------------
Independent public-source corroboration: completed for 22 records.

Human expert validation: pending.

Representative field/GPS verification: pending.

Therefore the dataset must NOT be described as fully
expert-validated or fully field-ground-verified.

QA STATUS
---------
Feature integrity: PASS
Split integrity: PASS
Site-group leakage check: PASS
Development scientific QA: PASS

Five development feature observations were flagged for review.
These flags did not automatically remove or relabel any record.

VERSION POLICY
--------------
This directory is frozen as Ground Truth v1.

Do not edit the files inside this release directory.

Future additions or corrections must create a new version,
for example Ground Truth v2.
