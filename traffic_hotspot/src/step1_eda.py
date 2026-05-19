# ============================================================
# STEP 1: Exploratory Data Analysis (EDA)
# File: src/step1_eda.py
# Run: python src/step1_eda.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)

# ── Load Dataset ─────────────────────────────────────────────
print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

df = pd.read_csv("data/RTA_Dataset.csv")

print(f"✅ Dataset loaded successfully!")
print(f"   Rows: {df.shape[0]}")
print(f"   Columns: {df.shape[1]}")

# ── Basic Info ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("COLUMN NAMES")
print("=" * 60)
for i, col in enumerate(df.columns, 1):
    print(f"  {i:2}. {col}")

# ── Target Variable ──────────────────────────────────────────
print("\n" + "=" * 60)
print("TARGET: Accident_severity")
print("=" * 60)
vc = df['Accident_severity'].value_counts()
for val, count in vc.items():
    pct = count / len(df) * 100
    print(f"  {val:<20} : {count:>5}  ({pct:.1f}%)")

# ── Missing Values ───────────────────────────────────────────
print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
for col, cnt in missing.items():
    pct = cnt / len(df) * 100
    print(f"  {col:<35} : {cnt:>4} ({pct:.1f}%)")

# ── PLOT 1: Accident Severity Distribution ───────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("RTA Dataset - Exploratory Data Analysis", fontsize=16, fontweight='bold')

# Severity count
colors = ['#2ecc71', '#f39c12', '#e74c3c']
vc.plot(kind='bar', ax=axes[0, 0], color=colors, edgecolor='black')
axes[0, 0].set_title("Accident Severity Distribution")
axes[0, 0].set_xlabel("Severity")
axes[0, 0].set_ylabel("Count")
axes[0, 0].tick_params(axis='x', rotation=15)
for bar, count in zip(axes[0, 0].patches, vc.values):
    axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                    str(count), ha='center', fontweight='bold')

# Accidents by Day of Week
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_counts = df['Day_of_week'].value_counts().reindex(day_order)
day_counts.plot(kind='bar', ax=axes[0, 1], color='#3498db', edgecolor='black')
axes[0, 1].set_title("Accidents by Day of Week")
axes[0, 1].set_xlabel("Day")
axes[0, 1].set_ylabel("Count")
axes[0, 1].tick_params(axis='x', rotation=30)

# Accidents by Hour
df['Hour'] = pd.to_datetime(df['Time'], format='%H:%M:%S', errors='coerce').dt.hour
hour_counts = df['Hour'].value_counts().sort_index()
axes[1, 0].bar(hour_counts.index, hour_counts.values, color='#9b59b6', edgecolor='black')
axes[1, 0].set_title("Accidents by Hour of Day")
axes[1, 0].set_xlabel("Hour (0–23)")
axes[1, 0].set_ylabel("Count")
axes[1, 0].axvspan(7, 10, alpha=0.2, color='red', label='Morning Peak')
axes[1, 0].axvspan(16, 20, alpha=0.2, color='orange', label='Evening Peak')
axes[1, 0].legend()

# Top Causes
cause_counts = df['Cause_of_accident'].value_counts().head(8)
cause_counts.plot(kind='barh', ax=axes[1, 1], color='#e67e22', edgecolor='black')
axes[1, 1].set_title("Top Causes of Accident")
axes[1, 1].set_xlabel("Count")

plt.tight_layout()
plt.savefig("outputs/eda_overview.png", dpi=150, bbox_inches='tight')
print("\n✅ Chart saved: outputs/eda_overview.png")

# ── PLOT 2: Severity vs Key Factors ─────────────────────────
fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
fig2.suptitle("Accident Severity vs Key Factors", fontsize=16, fontweight='bold')

# Severity vs Light conditions
pd.crosstab(df['Light_conditions'], df['Accident_severity']).plot(
    kind='bar', ax=axes2[0, 0], colormap='RdYlGn_r', edgecolor='black')
axes2[0, 0].set_title("Severity by Light Conditions")
axes2[0, 0].tick_params(axis='x', rotation=20)
axes2[0, 0].legend(fontsize=8)

# Severity vs Weather
pd.crosstab(df['Weather_conditions'], df['Accident_severity']).plot(
    kind='bar', ax=axes2[0, 1], colormap='RdYlGn_r', edgecolor='black')
axes2[0, 1].set_title("Severity by Weather")
axes2[0, 1].tick_params(axis='x', rotation=30)
axes2[0, 1].legend(fontsize=8)

# Severity vs Driver Age
pd.crosstab(df['Age_band_of_driver'], df['Accident_severity']).plot(
    kind='bar', ax=axes2[1, 0], colormap='RdYlGn_r', edgecolor='black')
axes2[1, 0].set_title("Severity by Driver Age Group")
axes2[1, 0].tick_params(axis='x', rotation=15)
axes2[1, 0].legend(fontsize=8)

# Severity vs Road Surface
pd.crosstab(df['Road_surface_conditions'], df['Accident_severity']).plot(
    kind='bar', ax=axes2[1, 1], colormap='RdYlGn_r', edgecolor='black')
axes2[1, 1].set_title("Severity by Road Surface")
axes2[1, 1].tick_params(axis='x', rotation=20)
axes2[1, 1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("outputs/eda_severity_factors.png", dpi=150, bbox_inches='tight')
print("✅ Chart saved: outputs/eda_severity_factors.png")

plt.show()
print("\n✅ STEP 1 COMPLETE — Move to Step 2!")
