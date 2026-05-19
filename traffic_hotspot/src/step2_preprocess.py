# ============================================================
# STEP 2: Data Preprocessing & Feature Engineering
# File: src/step2_preprocess.py
# Run: python src/step2_preprocess.py
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib
import os

os.makedirs("outputs", exist_ok=True)

print("=" * 60)
print("STEP 2: DATA PREPROCESSING")
print("=" * 60)

# ── Load Raw Data ────────────────────────────────────────────
df = pd.read_csv("data/RTA_Dataset.csv")
print(f"✅ Loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ── 1. Extract Hour from Time ────────────────────────────────
df['Hour'] = pd.to_datetime(df['Time'], format='%H:%M:%S', errors='coerce').dt.hour
df['Hour'] = df['Hour'].fillna(df['Hour'].median()).astype(int)

# ── 2. Encode Day of Week as number ─────────────────────────
day_map = {
    'Monday': 0, 'Tuesday': 1, 'Wednesday': 2,
    'Thursday': 3, 'Friday': 4, 'Saturday': 5, 'Sunday': 6
}
df['Day_num'] = df['Day_of_week'].map(day_map).fillna(0).astype(int)

# ── 3. Engineer New Features ─────────────────────────────────
# Peak hour flag (morning 7-10, evening 16-20)
df['Is_peak_hour'] = df['Hour'].apply(
    lambda h: 1 if (7 <= h <= 10 or 16 <= h <= 20) else 0
)
# Night time flag
df['Is_night'] = df['Hour'].apply(
    lambda h: 1 if (h >= 21 or h <= 5) else 0
)
# Weekend flag
df['Is_weekend'] = df['Day_num'].apply(lambda d: 1 if d >= 5 else 0)

print("✅ Time features created: Hour, Day_num, Is_peak_hour, Is_night, Is_weekend")

# ── 4. Fill Missing Values ───────────────────────────────────
# Fill categoricals with 'Unknown'
cat_cols = df.select_dtypes(include='object').columns.tolist()
cat_cols = [c for c in cat_cols if c not in ['Accident_severity', 'Time']]

for col in cat_cols:
    df[col] = df[col].fillna('Unknown').str.strip()

# Fill numerics with median
num_cols = ['Number_of_vehicles_involved', 'Number_of_casualties']
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

print("✅ Missing values filled")

# ── 5. Select Features for Modeling ─────────────────────────
# These are the most informative columns for predicting severity
feature_cols = [
    'Hour',
    'Day_num',
    'Is_peak_hour',
    'Is_night',
    'Is_weekend',
    'Age_band_of_driver',
    'Sex_of_driver',
    'Driving_experience',
    'Type_of_vehicle',
    'Area_accident_occured',
    'Lanes_or_Medians',
    'Road_allignment',
    'Types_of_Junction',
    'Road_surface_type',
    'Road_surface_conditions',
    'Light_conditions',
    'Weather_conditions',
    'Type_of_collision',
    'Number_of_vehicles_involved',
    'Number_of_casualties',
    'Vehicle_movement',
    'Cause_of_accident',
]

# ── 6. Label Encode Categorical Features ────────────────────
encoders = {}
df_model = df[feature_cols + ['Accident_severity']].copy()

for col in df_model.select_dtypes(include='object').columns:
    if col == 'Accident_severity':
        continue
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col].astype(str))
    encoders[col] = le

print("✅ Categorical features label-encoded")

# ── 7. Encode Target Variable ────────────────────────────────
# Slight Injury = 0, Serious Injury = 1, Fatal injury = 2
target_map = {
    'Slight Injury':  0,
    'Serious Injury': 1,
    'Fatal injury':   2
}
df_model['Accident_severity'] = df_model['Accident_severity'].map(target_map)
print("✅ Target encoded: Slight=0, Serious=1, Fatal=2")

# ── 8. Save Processed Data & Encoders ───────────────────────
df_model.to_csv("outputs/processed_data.csv", index=False)
joblib.dump(encoders, "outputs/label_encoders.pkl")

print(f"\n✅ Saved: outputs/processed_data.csv  ({df_model.shape[0]} rows)")
print("✅ Saved: outputs/label_encoders.pkl")
print(f"\nFinal feature set ({len(feature_cols)} features):")
for f in feature_cols:
    print(f"  - {f}")

print("\nClass distribution:")
vc = df_model['Accident_severity'].value_counts().sort_index()
labels = {0: 'Slight Injury', 1: 'Serious Injury', 2: 'Fatal Injury'}
for k, v in vc.items():
    print(f"  {labels[k]:<20}: {v}")

print("\n✅ STEP 2 COMPLETE — Move to Step 3!")
