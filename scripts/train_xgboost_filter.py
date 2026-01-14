#!/usr/bin/env python3
"""
XGBoost Signal Filter Training

Trains an XGBoost model to predict trade outcomes (TP vs SL) based on
signal features from backtest data.

Usage:
    python scripts/train_xgboost_filter.py
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Features to use
FEATURES = [
    'rsi',
    'zscore',
    'spread_pct',
    'atr_pct',
    'hour_est',
    'ema20_distance_pct',
    'ema50_distance_pct',
    'momentum_5',  # Using momentum_5 as momentum_10 equivalent
]

# Note: volume_ratio not available in backtest data (synthetic data issue)

def train_xgboost_filter():
    """Train XGBoost model on backtest signals."""

    print("=" * 60)
    print("XGBOOST SIGNAL FILTER TRAINING")
    print("=" * 60)

    # Load data
    csv_path = 'logs/backtest_signals.csv'
    if not os.path.exists(csv_path):
        print(f"ERROR: {csv_path} not found. Run backtest first.")
        return None

    df = pd.read_csv(csv_path)
    print(f"\nLoaded {len(df)} signals from {csv_path}")

    # Filter to TP/SL only (exclude TIMEOUT)
    df = df[df['outcome'].isin(['TP', 'SL'])]
    print(f"After filtering TIMEOUT: {len(df)} signals")

    # Create target
    df['target'] = (df['outcome'] == 'TP').astype(int)

    print(f"\nClass distribution:")
    print(f"  TP (1): {df['target'].sum()} ({df['target'].mean()*100:.1f}%)")
    print(f"  SL (0): {len(df) - df['target'].sum()} ({(1-df['target'].mean())*100:.1f}%)")

    # Check available features
    available_features = [f for f in FEATURES if f in df.columns]
    missing_features = [f for f in FEATURES if f not in df.columns]

    if missing_features:
        print(f"\nWarning: Missing features: {missing_features}")

    print(f"\nUsing features: {available_features}")

    # Prepare data
    X = df[available_features].values
    y = df['target'].values

    # Handle any NaN values
    X = np.nan_to_num(X, nan=0.0)

    print(f"\nFeature matrix shape: {X.shape}")

    # Train XGBoost
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("Installing xgboost...")
        os.system("pip install xgboost --quiet")
        from xgboost import XGBClassifier

    model = XGBClassifier(
        max_depth=3,
        n_estimators=100,
        learning_rate=0.1,
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42
    )

    # Cross-validation
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 60)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')

    print(f"\n5-Fold CV Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
    print(f"  Fold scores: {[f'{s:.3f}' for s in cv_scores]}")

    # Train final model on all data
    model.fit(X, y)

    # Feature importance
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE RANKING")
    print("=" * 60)

    importance = model.feature_importances_
    feature_importance = sorted(
        zip(available_features, importance),
        key=lambda x: x[1],
        reverse=True
    )

    print(f"\n{'Feature':<25} {'Importance':>12}")
    print("-" * 40)
    for feat, imp in feature_importance:
        bar = "█" * int(imp * 50)
        print(f"{feat:<25} {imp:>12.4f} {bar}")

    # Find optimal threshold
    print("\n" + "=" * 60)
    print("THRESHOLD OPTIMIZATION")
    print("=" * 60)

    y_proba = model.predict_proba(X)[:, 1]

    best_threshold = 0.5
    best_profit_factor = 0

    print(f"\n{'Threshold':<12} {'Precision':>10} {'Recall':>10} {'Trades':>8} {'WinRate':>10} {'PF':>8}")
    print("-" * 70)

    for threshold in [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]:
        y_pred = (y_proba >= threshold).astype(int)

        # Only evaluate trades that would be taken (predicted 1)
        mask = y_pred == 1
        if mask.sum() == 0:
            continue

        trades_taken = mask.sum()
        wins = (y[mask] == 1).sum()
        losses = (y[mask] == 0).sum()
        win_rate = wins / trades_taken if trades_taken > 0 else 0

        # Profit factor (assuming 1:1 R:R)
        profit_factor = wins / losses if losses > 0 else float('inf')

        # Precision and recall for the "trade" decision
        precision = wins / trades_taken if trades_taken > 0 else 0
        recall = wins / y.sum() if y.sum() > 0 else 0

        print(f"{threshold:<12.2f} {precision:>10.3f} {recall:>10.3f} {trades_taken:>8} {win_rate:>10.1%} {profit_factor:>8.2f}")

        if profit_factor > best_profit_factor and trades_taken >= 20:
            best_profit_factor = profit_factor
            best_threshold = threshold

    print(f"\n✓ Recommended threshold: {best_threshold}")
    print(f"  Expected win rate at this threshold: {win_rate:.1%}")

    # Confusion matrix at recommended threshold
    y_pred_final = (y_proba >= best_threshold).astype(int)

    print("\n" + "=" * 60)
    print(f"CONFUSION MATRIX (threshold={best_threshold})")
    print("=" * 60)

    cm = confusion_matrix(y, y_pred_final)
    print(f"\n              Predicted")
    print(f"              No Trade  Trade")
    print(f"Actual SL:    {cm[0,0]:>8}  {cm[0,1]:>6}")
    print(f"Actual TP:    {cm[1,0]:>8}  {cm[1,1]:>6}")

    # Save model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/xgboost_filter.pkl'

    model_data = {
        'model': model,
        'features': available_features,
        'threshold': best_threshold,
        'cv_accuracy': cv_scores.mean(),
        'feature_importance': dict(feature_importance),
        'training_samples': len(df),
        'training_date': pd.Timestamp.now().isoformat()
    }

    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)

    print(f"\n✓ Model saved to {model_path}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\n  Training samples: {len(df)}")
    print(f"  CV Accuracy: {cv_scores.mean():.1%}")
    print(f"  Recommended threshold: {best_threshold}")
    print(f"  Top features: {', '.join([f[0] for f in feature_importance[:3]])}")

    return model_data


if __name__ == "__main__":
    train_xgboost_filter()
