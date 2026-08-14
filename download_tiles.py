"""
QGIF Firebase Tile Downloader
==============================
Downloads all CNN tiles from Firebase Firestore
and saves them as a CSV file for CNN training.

Run: python download_tiles.py
"""

import firebase_admin
from firebase_admin import credentials, firestore
import pandas as pd
import json

print("=" * 50)
print("QGIF Firebase Tile Downloader")
print("=" * 50)

# Connect to Firebase
try:
    cred = credentials.Certificate('firebase-service-key.json')
    firebase_admin.initialize_app(cred)
    db = firestore.client()
    print("✓ Firebase connected")
except Exception as e:
    print(f"✗ Firebase error: {e}")
    print("  Make sure firebase-service-key.json is in this folder")
    exit()

# Download all tiles
print("Downloading tiles from Firebase...")
try:
    docs = db.collection('cnn_tiles').get()
    tiles = []
    for doc in docs:
        tile = doc.to_dict()
        tile['id'] = doc.id
        tiles.append(tile)
    print(f"✓ Downloaded {len(tiles)} tiles")
except Exception as e:
    print(f"✗ Download error: {e}")
    exit()

# Convert to DataFrame
df = pd.DataFrame(tiles)
print(f"\nColumns found: {list(df.columns)}")
print(f"\nLabel distribution:")
print(df['label'].value_counts())

# Save to CSV
output_file = 'cnn_tiles_dataset.csv'
df.to_csv(output_file, index=False)
print(f"\n✓ Saved to {output_file}")
print(f"  Total tiles: {len(df)}")
print(f"  Mining: {(df['label']=='mining').sum()}")
print(f"  Not Mining: {(df['label']=='not_mining').sum()}")
print("\nNEXT STEP: Upload cnn_tiles_dataset.csv to Google Colab")
print("=" * 50)
