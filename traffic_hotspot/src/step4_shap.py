# ============================================================
# STEP 4: SHAP Feature Importance & Explainability
# File: src/step4_shap.py
# Run: python src/step4_shap.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("STEP 4: SHAP EXPLAINABILITY")
print("=" * 60)

# ── Load Model & Data ────────────────────────────────────────
best_model   = joblib.load("outputs/best_model.pkl")
feature_names = joblib.load("outputs/feature_names.pkl")
best_name    = joblib.load("outputs/best_model_name.pkl")

df = pd.read_csv("outputs/processed_data.csv")
X  = df.drop('Accident_severity', axis=1)
y  = df['Accident_severity']

from sklearn.model_selection import train_test_split
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"✅ Loaded model: {best_name}")
print(f"   Test samples: {X_test.shape[0]}")

# ── SHAP Explainer ───────────────────────────────────────────
print("\n⚙️  Computing SHAP values (this may take ~30 seconds)...")
explainer   = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)

print("✅ SHAP values computed!")

# ── PLOT 1: Summary Plot (Bar) ───────────────────────────────
plt.figure(figsize=(10, 7))
# For multiclass, use class 1 (Serious Injury) shap values
if isinstance(shap_values, list):
    sv = shap_values[1]   # Serious Injury class
else:
    sv = shap_values

shap.summary_plot(sv, X_test, feature_names=feature_names,
                  plot_type="bar", show=False)
plt.title("SHAP Feature Importance — Serious Injury Prediction", fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/shap_bar.png", dpi=150, bbox_inches='tight')
print("✅ Saved: outputs/shap_bar.png")
plt.close()

# ── PLOT 2: Summary Beeswarm ─────────────────────────────────
plt.figure(figsize=(10, 7))
shap.summary_plot(sv, X_test, feature_names=feature_names, show=False)
plt.title("SHAP Beeswarm — Feature Impact on Severity", fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/shap_beeswarm.png", dpi=150, bbox_inches='tight')
print("✅ Saved: outputs/shap_beeswarm.png")
plt.close()

# ── Print Top Features ───────────────────────────────────────
# For multiclass: shap_values is a 3D array (samples x features x classes)
# Average absolute SHAP across ALL classes
if isinstance(shap_values, list):
    # Old SHAP format: list of arrays
    mean_shap = np.mean([np.abs(s).mean(axis=0) for s in shap_values], axis=0)
else:
    # New SHAP format: 3D array (samples, features, classes)
    mean_shap = np.abs(shap_values).mean(axis=(0, 2)) if shap_values.ndim == 3 else np.abs(shap_values).mean(axis=0)

feat_imp = pd.Series(mean_shap, index=feature_names).sort_values(ascending=False)

print("\n" + "=" * 60)
print("TOP 10 MOST IMPORTANT FEATURES (SHAP)")
print("=" * 60)
for i, (feat, val) in enumerate(feat_imp.head(10).items(), 1):
    bar = "█" * int(val * 200)
    print(f"  {i:2}. {feat:<35} {val:.4f}  {bar}")

# Save feature importance
feat_imp.to_csv("outputs/shap_feature_importance.csv", header=['shap_value'])
print("\n✅ Saved: outputs/shap_feature_importance.csv")
print("\n✅ STEP 4 COMPLETE — Move to Step 5!")
