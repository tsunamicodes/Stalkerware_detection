import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

print("Loading REAL dataset...")

csv_path = r'C:\Users\Asus\Desktop\stalkerware\dataset\Android_Permission.csv'
df_raw = pd.read_csv(csv_path)

print(f"Shape: {df_raw.shape}")
print(f"Last column: {df_raw.columns[-1]}")
print(f"Sample values: {df_raw.iloc[:,- 1].unique()[:5]}")

label_col = df_raw.columns[-1]

if df_raw[label_col].dtype == object:
    df_raw[label_col] = df_raw[label_col].map(
        {'S': 1, 'B': 0, 'M': 1, 'malware': 1, 'benign': 0,
         'Malware': 1, 'Benign': 0, '1': 1, '0': 0}
    )

df = df_raw.select_dtypes(include=[np.number]).copy()
df = df.fillna(0)
df['label'] = df_raw[label_col].values
df = df.dropna(subset=['label'])
df['label'] = df['label'].astype(int)

print(f"Malware: {(df['label']==1).sum()}")
print(f"Benign:  {(df['label']==0).sum()}")

X = df.drop('label', axis=1).values
y = df['label'].values
feature_names = df.drop('label', axis=1).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("--- Random Forest ---")
print(f"Accuracy : {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_rf, zero_division=0):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred_rf, zero_division=0):.4f}")
print(f"F1       : {f1_score(y_test, y_pred_rf, zero_division=0):.4f}")

print("\nTraining SVM...")
svm = SVC(kernel='rbf', C=1, random_state=42)
svm.fit(X_train_sc, y_train)
y_pred_svm = svm.predict(X_test_sc)

print("--- SVM ---")
print(f"Accuracy : {accuracy_score(y_test, y_pred_svm):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_svm, zero_division=0):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred_svm, zero_division=0):.4f}")
print(f"F1       : {f1_score(y_test, y_pred_svm, zero_division=0):.4f}")

print("\n5-Fold Cross Validation...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ['accuracy','precision','recall','f1']

rf_cv = cross_validate(RandomForestClassifier(n_estimators=100, random_state=42), X, y, cv=cv, scoring=scoring)
print("[Random Forest CV]")
for m in scoring:
    v = rf_cv[f'test_{m}']
    print(f"  {m}: {np.mean(v):.4f} +/- {np.std(v):.4f}")

X_sc = StandardScaler().fit_transform(X)
svm_cv = cross_validate(SVC(kernel='rbf', C=1), X_sc, y, cv=cv, scoring=scoring)
print("[SVM CV]")
for m in scoring:
    v = svm_cv[f'test_{m}']
    print(f"  {m}: {np.mean(v):.4f} +/- {np.std(v):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, preds, title in [
    (axes[0], y_pred_rf,  'Random Forest'),
    (axes[1], y_pred_svm, 'SVM (RBF)'),
]:
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues',
                xticklabels=['Benign','Malware'],
                yticklabels=['Benign','Malware'])
    ax.set_title(f'{title} Confusion Matrix', fontweight='bold')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig(r'C:\Users\Asus\Desktop\stalkerware\confusion_matrices_real.png', dpi=120)
plt.close()
print("Confusion matrix saved!")

importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
top15 = importances.head(15)
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(range(len(top15)), top15.values[::-1], color='#ff4d6d', height=0.7)
ax.set_yticks(range(len(top15)))
ax.set_yticklabels(top15.index[::-1], fontsize=10)
ax.set_xlabel('Feature Importance Score')
ax.set_title('Top 15 Features - Real Dataset', fontweight='bold')
plt.tight_layout()
plt.savefig(r'C:\Users\Asus\Desktop\stalkerware\feature_importance_real.png', dpi=120)
plt.close()
print("Feature importance saved!")

print("\nDONE! Project complete and ready to present!")