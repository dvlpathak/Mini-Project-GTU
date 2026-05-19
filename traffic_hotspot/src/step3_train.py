import pandas as pd, numpy as np, warnings, joblib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from collections import Counter
warnings.filterwarnings('ignore')

print("="*60); print("STEP 3: MODEL TRAINING & EVALUATION"); print("="*60)

df = pd.read_csv("outputs/processed_data.csv")
X = df.drop('Accident_severity', axis=1)
y = df['Accident_severity']
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"✅ Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

print("⚙️  Applying SMOTE...")
sm = SMOTE(random_state=42, k_neighbors=3)
X_res, y_res = sm.fit_resample(X_train, y_train)
print(f"✅ After SMOTE: {Counter(y_res)}")

models = {
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=42, class_weight='balanced'),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42, class_weight='balanced'),
    "Random Forest":       RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced', n_jobs=-1),
    "XGBoost":             XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, subsample=0.8, eval_metric='mlogloss', random_state=42, use_label_encoder=False),
}

results = {}
for name, model in models.items():
    print(f"\n🔧 Training: {name}...")
    model.fit(X_res, y_res)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average='weighted')
    results[name] = {'model': model, 'accuracy': acc, 'f1_score': f1, 'y_pred': y_pred}
    print(f"   Accuracy: {acc:.4f} | F1: {f1:.4f}")

best_name  = max(results, key=lambda k: results[k]['f1_score'])
best_model = results[best_name]['model']
print(f"\n🏆 BEST MODEL: {best_name}  F1={results[best_name]['f1_score']:.4f}")

target_names = ['Slight Injury', 'Serious Injury', 'Fatal Injury']
print(classification_report(y_test, results[best_name]['y_pred'], target_names=target_names))

# Charts
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Model Comparison", fontsize=14, fontweight='bold')
mnames = list(results.keys()); colors = ['#3498db','#2ecc71','#e67e22','#e74c3c']
for ax, vals, title in [(axes[0],[results[m]['accuracy'] for m in mnames],"Accuracy"),
                         (axes[1],[results[m]['f1_score']  for m in mnames],"F1-Score")]:
    bars = ax.bar(mnames, vals, color=colors, edgecolor='black')
    ax.set_title(title); ax.set_ylim(0,1.05); ax.tick_params(axis='x', rotation=20)
    for bar,v in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01, f'{v:.3f}', ha='center', fontweight='bold', fontsize=9)
plt.tight_layout(); plt.savefig("outputs/model_comparison.png", dpi=150, bbox_inches='tight')
print("✅ Saved: outputs/model_comparison.png")

cm = confusion_matrix(y_test, results[best_name]['y_pred'])
plt.figure(figsize=(7,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.title(f"Confusion Matrix — {best_name}"); plt.ylabel("Actual"); plt.xlabel("Predicted")
plt.tight_layout(); plt.savefig("outputs/confusion_matrix.png", dpi=150, bbox_inches='tight')
print("✅ Saved: outputs/confusion_matrix.png")

joblib.dump(best_model,    "outputs/best_model.pkl")
joblib.dump(feature_names, "outputs/feature_names.pkl")
joblib.dump(best_name,     "outputs/best_model_name.pkl")
print(f"✅ Saved model: {best_name}")
print("✅ STEP 3 COMPLETE!")
