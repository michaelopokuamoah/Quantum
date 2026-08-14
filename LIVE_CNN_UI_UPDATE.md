# QGIF Live CNN + UI Update

## Live model comparison
The live map comparison now returns five location-specific outputs:
1. Google Earth Engine spectral baseline
2. Random Forest
3. XGBoost
4. MLP Neural Network
5. CNN Tile Classifier

The CNN uses the saved convolutional weights in `qgif_image_cnn.json`. For each clicked location, the backend converts the live GEE spectral measurements into the same type of derived false-colour tile representation used by the annotation workflow, runs 64x64 CNN inference, and returns a location-specific mining probability.

## Interface cleanup
Visible labels were changed to a more conventional research/dashboard style:
- Intelligence Output -> Analysis Summary
- Intelligence Hub -> Decision Support
- Intelligence Layers -> Analysis Layers
- Custom Query -> Area Query
- Ask anything -> Enter a question about the selected area
- Criminal Network Intelligence -> Criminal Network Analysis
- Disease Intelligence -> Disease Risk

Typography now uses Aptos/Segoe UI fallbacks and the dashboard palette/spacing was refined.

## Important methodological note
The CNN tile dataset in this project was created from the frontend's derived false-colour tile generator using spectral measurements. It should be described as a derived-tile CNN, not as a CNN trained directly on raw Sentinel-2 image chips.
