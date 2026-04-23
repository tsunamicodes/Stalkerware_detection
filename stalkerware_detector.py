"""
CSET360: Malware Analysis for Mobile Devices
Mini-Project: Spyware & Stalkerware Detection on Android
Feature Extraction Pipeline — Starter Code
"""

import os
import json
import csv
from pathlib import Path

try:
    from androguard.misc import AnalyzeAPK
    ANDROGUARD_AVAILABLE = True
except ImportError:
    ANDROGUARD_AVAILABLE = False
    print("[WARNING] androguard not installed. Run: pip install androguard")

# ─────────────────────────────────────────────────────────────────────────────
# KNOWN STALKERWARE-RELEVANT PERMISSIONS
# Source: Kaspersky Stalkerware Report 2023 + manual analysis
# ─────────────────────────────────────────────────────────────────────────────
HIGH_RISK_PERMISSIONS = {
    "android.permission.ACCESS_FINE_LOCATION",
    "android.permission.ACCESS_COARSE_LOCATION",
    "android.permission.READ_SMS",
    "android.permission.RECEIVE_SMS",
    "android.permission.RECORD_AUDIO",
    "android.permission.READ_CONTACTS",
    "android.permission.READ_CALL_LOG",
    "android.permission.CAMERA",
    "android.permission.READ_EXTERNAL_STORAGE",
    "android.permission.PROCESS_OUTGOING_CALLS",
    "android.permission.RECEIVE_BOOT_COMPLETED",  # runs at startup
    "android.permission.FOREGROUND_SERVICE",
    "android.permission.REQUEST_INSTALL_PACKAGES",  # self-update
}

# Full reference permission set for binary vectorisation
# (subset shown here — full list has 150+ permissions)
PERMISSION_REFERENCE = sorted([
    "android.permission.ACCESS_FINE_LOCATION",
    "android.permission.ACCESS_COARSE_LOCATION",
    "android.permission.ACCESS_NETWORK_STATE",
    "android.permission.ACCESS_WIFI_STATE",
    "android.permission.BLUETOOTH",
    "android.permission.CAMERA",
    "android.permission.CHANGE_NETWORK_STATE",
    "android.permission.FOREGROUND_SERVICE",
    "android.permission.GET_ACCOUNTS",
    "android.permission.INTERNET",
    "android.permission.PROCESS_OUTGOING_CALLS",
    "android.permission.READ_CALL_LOG",
    "android.permission.READ_CONTACTS",
    "android.permission.READ_EXTERNAL_STORAGE",
    "android.permission.READ_PHONE_STATE",
    "android.permission.READ_SMS",
    "android.permission.RECEIVE_BOOT_COMPLETED",
    "android.permission.RECEIVE_SMS",
    "android.permission.RECORD_AUDIO",
    "android.permission.REQUEST_INSTALL_PACKAGES",
    "android.permission.SEND_SMS",
    "android.permission.USE_BIOMETRIC",
    "android.permission.VIBRATE",
    "android.permission.WRITE_CALL_LOG",
    "android.permission.WRITE_CONTACTS",
    "android.permission.WRITE_EXTERNAL_STORAGE",
    "android.permission.WRITE_SMS",
])

# Sensitive API calls associated with stalkerware
SUSPICIOUS_API_CALLS = {
    "getLastKnownLocation",
    "requestLocationUpdates",
    "getDeviceId",
    "getLine1Number",
    "getSubscriberId",
    "sendTextMessage",
    "getCallState",
    "execSQL",         # local DB access
    "openCamera",
    "startRecording",
    "getActiveNetworkInfo",
}


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(apk_path: str) -> dict | None:
    """
    Extract static features from an APK file.
    Returns a feature dict or None if parsing fails.
    """
    if not ANDROGUARD_AVAILABLE:
        print("  [SKIP] androguard not available")
        return None

    try:
        apk, dalvik, analysis = AnalyzeAPK(apk_path)
    except Exception as e:
        print(f"  [ERROR] Failed to parse {apk_path}: {e}")
        return None

    # 1. Permissions (from AndroidManifest.xml)
    permissions = set(apk.get_permissions())

    # 2. Declared intents / receivers
    receivers = apk.get_receivers()
    intent_filters = []
    for r in receivers:
        intent_filters.extend(apk.get_intent_filters("receiver", r))

    # 3. API calls (from bytecode)
    api_calls_found = set()
    for method in analysis.get_methods():
        for _, call, _ in method.get_xref_to():
            method_name = call.name
            if method_name in SUSPICIOUS_API_CALLS:
                api_calls_found.add(method_name)

    # 4. Risk score (heuristic, not ML — just for quick demo)
    high_risk_count = len(permissions & HIGH_RISK_PERMISSIONS)
    risk_score = round(high_risk_count / len(HIGH_RISK_PERMISSIONS), 3)

    # 5. Binary permission vector (for ML)
    perm_vector = [1 if p in permissions else 0 for p in PERMISSION_REFERENCE]

    return {
        "apk_path":           str(apk_path),
        "package_name":       apk.get_package(),
        "app_name":           apk.get_app_name(),
        "version":            apk.get_androidversion_name(),
        "permissions":        sorted(permissions),
        "permission_count":   len(permissions),
        "high_risk_perms":    sorted(permissions & HIGH_RISK_PERMISSIONS),
        "high_risk_count":    high_risk_count,
        "risk_score":         risk_score,
        "suspicious_apis":    sorted(api_calls_found),
        "receivers":          receivers,
        "intent_filters":     intent_filters,
        "permission_vector":  perm_vector,   # used for ML training
    }


def pretty_report(features: dict) -> None:
    """Print a human-readable analysis report."""
    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  APK Analysis Report")
    print(sep)
    print(f"  Package  : {features['package_name']}")
    print(f"  App Name : {features['app_name']}")
    print(f"  Version  : {features['version']}")
    print(sep)
    print(f"  Total permissions    : {features['permission_count']}")
    print(f"  High-risk permissions: {features['high_risk_count']}")
    print(f"  Risk score           : {features['risk_score']} / 1.0")
    print(sep)

    if features["high_risk_perms"]:
        print("  [!] High-risk permissions detected:")
        for p in features["high_risk_perms"]:
            print(f"      - {p.split('.')[-1]}")
    else:
        print("  [OK] No high-risk permissions found.")

    if features["suspicious_apis"]:
        print("\n  [!] Suspicious API calls detected:")
        for api in features["suspicious_apis"]:
            print(f"      - {api}()")
    else:
        print("\n  [OK] No suspicious API calls found.")

    verdict = "LIKELY STALKERWARE" if features["risk_score"] >= 0.3 else "BENIGN (heuristic)"
    print(f"\n  Heuristic verdict    : {verdict}")
    print(sep + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# BATCH PROCESSING — BUILD DATASET CSV
# ─────────────────────────────────────────────────────────────────────────────

def process_dataset(apk_folder: str, label: int, output_csv: str) -> list:
    """
    Process all APKs in a folder and write feature vectors to CSV.
    label: 1 = malware/stalkerware, 0 = benign
    """
    folder = Path(apk_folder)
    apk_files = list(folder.glob("*.apk"))
    print(f"\n[INFO] Found {len(apk_files)} APKs in '{apk_folder}' (label={label})")

    rows = []
    for i, apk_path in enumerate(apk_files, 1):
        print(f"  [{i}/{len(apk_files)}] Processing: {apk_path.name}")
        features = extract_features(str(apk_path))
        if features is None:
            continue
        row = features["permission_vector"] + [features["high_risk_count"], label]
        rows.append(row)

    # Write to CSV
    header = PERMISSION_REFERENCE + ["high_risk_count", "label"]
    mode = "a" if Path(output_csv).exists() else "w"
    with open(output_csv, mode, newline="") as f:
        writer = csv.writer(f)
        if mode == "w":
            writer.writerow(header)
        writer.writerows(rows)

    print(f"  [OK] Wrote {len(rows)} rows to {output_csv}")
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# ML CLASSIFICATION (once dataset CSV is ready)
# ─────────────────────────────────────────────────────────────────────────────

def train_and_evaluate(csv_path: str) -> None:
    """
    Train Random Forest + SVM on the feature CSV.
    Evaluate with 5-fold cross-validation.
    """
    try:
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC
        from sklearn.model_selection import cross_validate, StratifiedKFold
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import make_scorer, f1_score
        import numpy as np
    except ImportError:
        print("[ERROR] Install ML dependencies: pip install scikit-learn pandas numpy")
        return

    print(f"\n[INFO] Loading dataset from {csv_path}")
    df = pd.read_csv(csv_path)
    X = df.drop("label", axis=1).values
    y = df["label"].values
    print(f"  Shape: {X.shape} | Malware: {y.sum()} | Benign: {(y==0).sum()}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"accuracy": "accuracy", "precision": "precision",
               "recall": "recall", "f1": "f1"}

    # Random Forest
    print("\n[MODEL] Random Forest (n_estimators=100)")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_scores = cross_validate(rf, X, y, cv=cv, scoring=scoring)
    for metric, vals in rf_scores.items():
        if metric.startswith("test_"):
            print(f"  {metric[5:]:<12}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    # Feature importance
    rf.fit(X, y)
    feature_names = pd.read_csv(csv_path).drop("label", axis=1).columns
    importances = pd.Series(rf.feature_importances_, index=feature_names)
    top15 = importances.nlargest(15)
    print("\n  Top 15 most predictive features:")
    for feat, score in top15.items():
        print(f"    {feat:<55} {score:.4f}")

    # SVM
    print("\n[MODEL] SVM (RBF kernel, C=1)")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    svm = SVC(kernel="rbf", C=1, random_state=42)
    svm_scores = cross_validate(svm, X_scaled, y, cv=cv, scoring=scoring)
    for metric, vals in svm_scores.items():
        if metric.startswith("test_"):
            print(f"  {metric[5:]:<12}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) == 2:
        # Single APK analysis mode
        apk_file = sys.argv[1]
        print(f"\n[INFO] Analysing single APK: {apk_file}")
        features = extract_features(apk_file)
        if features:
            pretty_report(features)
            # Save JSON output
            out = apk_file.replace(".apk", "_features.json")
            with open(out, "w") as f:
                json.dump({k: v for k, v in features.items() if k != "permission_vector"}, f, indent=2)
            print(f"[INFO] Full feature report saved to: {out}")
    else:
        print("Usage: python stalkerware_detector.py <path_to_apk>")
        print("\nExample:")
        print("  python stalkerware_detector.py sample.apk")
        print("\nFor batch dataset processing, import and call:")
        print("  process_dataset('malware_apks/', label=1, output_csv='dataset.csv')")
        print("  process_dataset('benign_apks/',  label=0, output_csv='dataset.csv')")
        print("  train_and_evaluate('dataset.csv')")
