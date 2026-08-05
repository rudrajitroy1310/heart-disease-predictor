# Heart Disease Model Training — trains multiple models with hyperparameter
# tuning + cross-validation, and picks the most reliable one.
#
# Run from anywhere with:  python training/training_model.py
# Reads data from:  ../data/heart.csv
# Saves models to:  ../app/models/
#
# NOTE ON ACCURACY: this dataset only has 303 patients. No model trained on
# data this size can be "100% accurate" or guaranteed never to be wrong —
# that's true of any real diagnostic tool, not just this one. What this
# script does instead is squeeze out the most reliable model the data
# actually supports: hyperparameters are chosen via cross-validated grid
# search (not a single lucky train/test split), and the reported metrics
# come from a held-out test set the model never saw during tuning, so the
# numbers you see reflect real generalization, not overfitting.

import pandas as pd
import pickle
import warnings
from pathlib import Path

from sklearn.model_selection import (
    train_test_split, GridSearchCV, StratifiedKFold, RepeatedStratifiedKFold, cross_val_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)

warnings.filterwarnings("ignore")

# ── Paths (resolved relative to this file, so it works no matter the cwd) ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "heart.csv"
MODELS_DIR = PROJECT_ROOT / "app" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
# Used for the final model-selection score: repeated CV gives a much less
# noisy accuracy/AUC estimate than a single 5-fold split, which matters a
# lot on a dataset this small (single-fold scores can swing several points
# just from which patients land in which fold).
SELECTION_CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)

print("Loading heart disease data...")
data = pd.read_csv(DATA_PATH)
print(f"Loaded {len(data)} patient records")

# ── IMPORTANT DATA FIX ──────────────────────────────────────────────────
# This specific heart.csv file has its `target` column inverted relative
# to standard clinical convention. Verified against three unambiguous,
# continuous clinical markers (not subject to any recoding ambiguity):
#   - oldpeak (ST depression, higher = worse): target=0 avg 1.59 vs target=1 avg 0.58
#   - ca (blocked major vessels, higher = worse): target=0 avg 1.17 vs target=1 avg 0.36
#   - thalach (max heart rate, lower = worse):    target=0 avg 139  vs target=1 avg 158
# In every case the "worse" clinical values sit in the target=0 group, which
# means target=0 = disease present and target=1 = healthy in the raw file —
# the opposite of what the rest of this codebase (and the UI's risk
# messaging) assumes. We flip it here, once, so that downstream code can
# consistently treat 1 = disease present, 0 = no disease.
data['target'] = 1 - data['target']
print("Corrected inverted target column (1 = disease present, 0 = no disease).")

# ── Prepare data ──
categorical_columns = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
final_data = pd.get_dummies(data, columns=categorical_columns)
print(f"After one-hot encoding categorical columns: {final_data.shape[1]} columns")

numerical_columns = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

X_raw = final_data.drop('target', axis=1)
y = final_data['target']
print(f"Using {X_raw.shape[1]} features per patient")

# Split BEFORE scaling to avoid leaking test-set statistics into training.
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"Training on {len(X_train_raw)} patients, testing on {len(X_test_raw)} patients (held out, untouched until final scoring)")

scaler = StandardScaler()
X_train = X_train_raw.copy()
X_test = X_test_raw.copy()
X_train[numerical_columns] = scaler.fit_transform(X_train_raw[numerical_columns])
X_test[numerical_columns] = scaler.transform(X_test_raw[numerical_columns])

# ── Hyperparameter grids — tuned via cross-validation, not guesswork ──
param_grids = {
    "K-Nearest Neighbors": (
        KNeighborsClassifier(),
        {'n_neighbors': list(range(3, 21, 2)), 'weights': ['uniform', 'distance'], 'p': [1, 2]},
    ),
    "Logistic Regression": (
        LogisticRegression(random_state=RANDOM_STATE, max_iter=2000),
        {'C': [0.01, 0.1, 1, 10, 100], 'penalty': ['l2'], 'solver': ['lbfgs']},
    ),
    "Support Vector Machine": (
        SVC(random_state=RANDOM_STATE, probability=True),
        {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 0.01, 0.1, 1], 'kernel': ['rbf']},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {'max_depth': [3, 5, 7, 10, None], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4]},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE),
        {'n_estimators': [100, 200, 300], 'max_depth': [5, 7, 10, None], 'min_samples_leaf': [1, 2, 4]},
    ),
}

print("\n" + "=" * 70)
print("HYPERPARAMETER TUNING (5-fold cross-validation on training set only)")
print("=" * 70)

tuned_models = {}
for name, (estimator, grid) in param_grids.items():
    print(f"\nTuning {name}...")
    search = GridSearchCV(estimator, grid, cv=CV, scoring='accuracy', n_jobs=-1)
    search.fit(X_train, y_train)
    tuned_models[name] = search.best_estimator_
    print(f"  Best CV accuracy: {search.best_score_:.3f}")
    print(f"  Best params: {search.best_params_}")

# ── Soft-voting ensemble of the tuned models (usually more stable than any single model) ──
print("\nBuilding soft-voting ensemble of all tuned models...")
ensemble = VotingClassifier(
    estimators=[(n.lower().replace(' ', '_'), m) for n, m in tuned_models.items()],
    voting='soft',
)
ensemble.fit(X_train, y_train)
tuned_models["Ensemble (Voting)"] = ensemble

# ── Evaluate every tuned model: repeated CV for a stable selection score,
#    plus a single held-out test set for an honest, unbiased final report ──
def evaluate(name, model, X_train, X_test, y_train, y_test):
    cv_acc_scores = cross_val_score(model, X_train, y_train, cv=SELECTION_CV, scoring='accuracy', n_jobs=-1)
    try:
        cv_auc_scores = cross_val_score(model, X_train, y_train, cv=SELECTION_CV, scoring='roc_auc', n_jobs=-1)
        cv_auc_mean = cv_auc_scores.mean()
    except Exception:
        cv_auc_mean = None

    preds = model.predict(X_test)
    metrics = {
        'cv_accuracy_mean': cv_acc_scores.mean(),
        'cv_accuracy_std': cv_acc_scores.std(),
        'cv_roc_auc_mean': cv_auc_mean,
        'test_accuracy': accuracy_score(y_test, preds),
        'test_precision': precision_score(y_test, preds, zero_division=0),
        'test_recall': recall_score(y_test, preds, zero_division=0),
        'test_f1': f1_score(y_test, preds, zero_division=0),
    }
    try:
        proba = model.predict_proba(X_test)[:, 1]
        metrics['test_roc_auc'] = roc_auc_score(y_test, proba)
    except Exception:
        metrics['test_roc_auc'] = None
    return {'name': name, 'model': model, **metrics}

print("\n" + "=" * 70)
print("FINAL EVALUATION ON HELD-OUT TEST SET")
print("=" * 70)

results = [evaluate(name, model, X_train, X_test, y_train, y_test) for name, model in tuned_models.items()]

# Rank by repeated cross-validated ROC-AUC (50 folds total: much less noisy
# than a single test-set score on a dataset this small, and better reflects
# how well the model separates disease vs. no-disease across thresholds).
# CV accuracy is the tiebreaker.
results.sort(key=lambda r: (r['cv_roc_auc_mean'] or 0, r['cv_accuracy_mean']), reverse=True)

print(f"\n{'Rank':<5}{'Model':<24}{'CV AUC':<10}{'CV Acc':<12}{'Test Acc':<10}{'Precision':<11}{'Recall':<8}{'F1':<8}")
for i, r in enumerate(results, 1):
    auc = f"{r['cv_roc_auc_mean']:.3f}" if r['cv_roc_auc_mean'] is not None else "  n/a"
    print(f"{i:<5}{r['name']:<24}{auc:<10}{r['cv_accuracy_mean']:.3f}±{r['cv_accuracy_std']:.3f} "
          f"{r['test_accuracy']:<10.3f}{r['test_precision']:<11.3f}{r['test_recall']:<8.3f}{r['test_f1']:<8.3f}")

best = results[0]
print(f"\nBest model: {best['name']}")
print(f"  Cross-validated ROC-AUC:  {best['cv_roc_auc_mean']:.3f}" if best['cv_roc_auc_mean'] is not None else "")
print(f"  Cross-validated accuracy: {best['cv_accuracy_mean']:.1%} (± {best['cv_accuracy_std']:.1%})")
print(f"  Held-out test accuracy:   {best['test_accuracy']:.1%}")
print("\nConfusion matrix on held-out test set:")
print(confusion_matrix(y_test, best['model'].predict(X_test)))
print("\nClassification report on held-out test set:")
print(classification_report(y_test, best['model'].predict(X_test), target_names=['No Disease', 'Disease']))
print(
    "\nNote: this is the realistic ceiling for a model trained on 303 patients. "
    "No prediction from this tool should be treated as a certain diagnosis — "
    "use it as a screening aid alongside professional medical evaluation."
)

# ── Refit the scaler and the best model on ALL data (train+test) for deployment ──
# Tuning/evaluation above used a held-out split to get honest metrics.
# For the artifact we actually ship, we retrain the chosen architecture on
# the full dataset so it benefits from every available patient record.
print(f"\nRefitting '{best['name']}' on the full dataset for deployment...")
final_scaler = StandardScaler()
X_full = X_raw.copy()
X_full[numerical_columns] = final_scaler.fit_transform(X_raw[numerical_columns])

final_model = best['model']
final_model.fit(X_full, y)

# ── Save artifacts ──
print(f"\nSaving artifacts to {MODELS_DIR} ...")

with open(MODELS_DIR / "heartmodel.pkl", "wb") as f:
    pickle.dump(final_model, f)

with open(MODELS_DIR / "scaler.pkl", "wb") as f:
    pickle.dump(final_scaler, f)

feature_names = list(X_raw.columns)
with open(MODELS_DIR / "feature_names.pkl", "wb") as f:
    pickle.dump(feature_names, f)

# Refit every tuned model on the full dataset too, so "compare all models"
# in the UI reflects models trained the same way as the deployed one.
all_models = {}
for r in results:
    key = r['name'].lower().replace(' ', '_').replace('-', '_').replace('(', '').replace(')', '')
    model_copy = r['model']
    model_copy.fit(X_full, y)
    all_models[key] = {
        'model': model_copy,
        'metrics': {
            'accuracy': r['test_accuracy'],
            'precision': r['test_precision'],
            'recall': r['test_recall'],
            'f1_score': r['test_f1'],
            'cv_accuracy_mean': r['cv_accuracy_mean'],
            'cv_accuracy_std': r['cv_accuracy_std'],
            'cv_roc_auc_mean': r['cv_roc_auc_mean'],
            'roc_auc': r['test_roc_auc'],
        },
    }
with open(MODELS_DIR / "all_models.pkl", "wb") as f:
    pickle.dump(all_models, f)

model_info = {
    'best_model_name': best['name'],
    'best_model_key': best['name'].lower().replace(' ', '_').replace('-', '_').replace('(', '').replace(')', ''),
    'all_model_names': [r['name'] for r in results],
    'training_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
    'dataset_size': len(data),
    'feature_count': len(feature_names),
    'cv_accuracy_mean': best['cv_accuracy_mean'],
    'cv_accuracy_std': best['cv_accuracy_std'],
    'cv_roc_auc_mean': best['cv_roc_auc_mean'],
    'test_accuracy': best['test_accuracy'],
}
with open(MODELS_DIR / "model_info.pkl", "wb") as f:
    pickle.dump(model_info, f)

print("Done. Saved: heartmodel.pkl, scaler.pkl, feature_names.pkl, all_models.pkl, model_info.pkl")
