# %% [markdown]
# # **Business understanding**

# %% [markdown]
# | Category | Objectives |
# |---|---|
# | **Business Objectives (BOs)** | **1) Clinical support:** Classify breast tumors as **Malignant (M)** vs **Benign (B)** to assist (not replace) clinicians.<br><br>**2) Patient safety:** Prioritize **high recall (sensitivity)** for malignant cases to reduce missed cancers, while maintaining acceptable precision to limit unnecessary follow-ups.<br><br>**3) Robust performance:** Establish **generalizable performance** using cross-validation and a held-out test set, with consistent reporting of key metrics.<br><br>**4) Transparency:** Provide **interpretable outputs** (feature importance + clear evaluation metrics) so medical stakeholders understand the basis of predictions.<br><br>**5) Practical deployment**|
# | **Data Science Objectives (DSOs)** | **1)** Load & prepare data: read `wdbc.data`, assign feature names, encode target (**M→1, B→0**), check missing values.<br><br>**2)** Handle outliers using an **IQR-based** filtering approach.<br><br>**3)** Scale features using **standardization** for fair model training/comparison.<br><br>**4)** Perform EDA: target balance, correlations (heatmap), feature relationships (pairplot), and outlier visuals (boxplots).<br><br>**5)** Train and compare classifiers: **Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost**.<br><br>**6)** Evaluate using train/test split + **5-fold CV**, reporting **precision, recall, F1, confusion matrix, and ROC-AUC/ROC curves**.<br><br>**7)** Tune hyperparameters via **GridSearch** using **F1** scoring to select best models.<br><br>**8)** Provide interpretability via **feature importance** and top drivers of malignancy.<br><br>**9)** Implement and benchmark the custom **RLT Forest** against standard ensemble models. |
# 

# %% [markdown]
# **Data understanding**

# %%
import pandas as pd
import numpy as np
import time
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score, recall_score,f1_score, confusion_matrix, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from copy import deepcopy
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.inspection import permutation_importance
from sklearn.utils import resample
from scipy.stats import mode
from sklearn.metrics import make_scorer
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
from math import log
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.inspection import permutation_importance
from sklearn.utils import check_random_state
from scipy.stats import pearsonr
from itertools import product
from IPython.display import display, HTML
# Deep Learning Imports for Neural Network RLT
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
import keras.backend as K

print(f"TensorFlow version: {tf.__version__}")

# %%
%pip install tensorflow


# %%
# 1) LOAD THE DATA
cols = ['id', 'diagnosis'] + [
    # mean features
    'radius_mean','texture_mean','perimeter_mean','area_mean','smoothness_mean',
    'compactness_mean','concavity_mean','concave_points_mean','symmetry_mean','fractal_dimension_mean',
    # standard error features
    'radius_se','texture_se','perimeter_se','area_se','smoothness_se',
    'compactness_se','concavity_se','concave_points_se','symmetry_se','fractal_dimension_se',
    # worst features
    'radius_worst','texture_worst','perimeter_worst','area_worst','smoothness_worst',
    'compactness_worst','concavity_worst','concave_points_worst','symmetry_worst','fractal_dimension_worst'
]

data_path = Path("wdbc.data")
df = pd.read_csv(data_path, header=None, names=cols)

# 2) NICE OUTPUT (HTML+CSS)
rows, ncols = df.shape
vc = df["diagnosis"].value_counts()
total = int(vc.sum())

def bar_row(label, count, total):
    pct = (count / total) * 100 if total else 0
    return f"""
    <tr>
      <td style="font-weight:800;">{label}</td>
      <td style="text-align:right; font-variant-numeric: tabular-nums;">{count}</td>
      <td style="width:55%;">
        <div class="bar"><div class="fill" style="width:{pct:.1f}%"></div></div>
        <div class="pct">{pct:.1f}%</div>
      </td>
    </tr>
    """

dist_html = "".join(bar_row(k, int(v), total) for k, v in vc.items())

html = f"""
<style>
.card {{
  border:1px solid #e7e7ee; border-radius:16px; background:#fff;
  padding:16px 18px; box-shadow:0 10px 24px rgba(0,0,0,.06);
  font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial;
  max-width: 900px;
}}
.head {{
  display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:10px;
}}
.title {{ margin:0; font-size:18px; font-weight:900; }}
.tag {{
  display:inline-flex; align-items:center; gap:6px;
  padding:4px 10px; border-radius:999px; font-size:12px; font-weight:800;
  background:#f2f7ff; color:#1f5cff; border:1px solid #dbe9ff;
}}
.note {{
  margin:0 0 14px 0; color:#666; font-size:13px; line-height:1.45;
}}
.grid {{
  display:grid; grid-template-columns:repeat(3, minmax(0, 1fr));
  gap:10px; margin-bottom:10px;
}}
.kpi {{
  border:1px solid #f0f0f4; border-radius:14px; padding:10px 12px; background:#fafafa;
}}
.k {{ margin:0 0 4px 0; font-size:12px; color:#666; font-weight:800; text-transform:uppercase; letter-spacing:.04em; }}
.v {{ margin:0; font-size:20px; font-weight:950; font-variant-numeric: tabular-nums; }}
.table {{
  width:100%; border-collapse:separate; border-spacing:0;
  overflow:hidden; border-radius:14px; border:1px solid #f0f0f4;
}}
.table th, .table td {{ padding:10px 12px; font-size:13px; }}
.table th {{
  background:#f7f7fb; color:#444; text-align:left; font-weight:900;
  border-bottom:1px solid #efeff5;
}}
.table td {{ border-bottom:1px solid #f3f3f8; vertical-align:top; }}
.table tr:last-child td {{ border-bottom:none; }}
.bar {{
  height:10px; border-radius:999px; background:#eef2ff; overflow:hidden; border:1px solid #e6e9ff;
}}
.fill {{
  height:100%;
  background: linear-gradient(90deg, #6c63ff, #3ddc97);
}}
.pct {{ margin-top:6px; color:#777; font-size:12px; font-weight:700; }}
.foot {{ margin-top:10px; color:#777; font-size:12px; }}
.code {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
  background:#f7f7fb; border:1px solid #efeff5; padding:2px 8px; border-radius:999px;
}}
</style>

<div class="card">
  <div class="head">
    <h3 class="title">📦 Dataset Loaded</h3>
    <span class="tag">WDBC</span>
  </div>

  <p class="note">
    We load the dataset and verify its shape and class distribution before preprocessing and modeling.
  </p>

  <div class="grid">
    <div class="kpi">
      <p class="k">Rows</p>
      <p class="v">{rows}</p>
    </div>
    <div class="kpi">
      <p class="k">Columns</p>
      <p class="v">{ncols}</p>
    </div>
    <div class="kpi">
      <p class="k">Target</p>
      <p class="v">diagnosis <span style="font-size:12px; color:#666; font-weight:800;">(B / M)</span></p>
    </div>
  </div>

  <table class="table">
    <thead>
      <tr>
        <th style="width:15%;">Class</th>
        <th style="width:15%; text-align:right;">Count</th>
        <th>Share</th>
      </tr>
    </thead>
    <tbody>
      {dist_html}
    </tbody>
  </table>

  <div class="foot">
    Loaded from <span class="code">{data_path}</span>
  </div>
</div>
"""
display(HTML(html))

# %%
# 1. LOAD THE DATA
cols = ['id', 'diagnosis'] + [
    # mean features
    'radius_mean','texture_mean','perimeter_mean','area_mean','smoothness_mean',
    'compactness_mean','concavity_mean','concave_points_mean','symmetry_mean','fractal_dimension_mean',
    # standard error features
    'radius_se','texture_se','perimeter_se','area_se','smoothness_se',
    'compactness_se','concavity_se','concave_points_se','symmetry_se','fractal_dimension_se',
    # worst features
    'radius_worst','texture_worst','perimeter_worst','area_worst','smoothness_worst',
    'compactness_worst','concavity_worst','concave_points_worst','symmetry_worst','fractal_dimension_worst'
]

data_path = Path('wdbc.data')  
df = pd.read_csv(data_path, header=None, names=cols)

print(df.shape)
print(df['diagnosis'].value_counts())

# %%
# 2. DATA DESCRIPTION

print("\n=== DATA SHAPE ===")
print(df.shape)

print("\n=== DATA TYPES ===")
print(df.dtypes)

print("\n=== BASIC STATISTICS ===")
print(df.describe(include="all"))

# %%
# 3. DATA EXPLORATION (EDA)

# ----- Missing values -----
print("\n=== MISSING VALUES ===")
print(df.isna().sum())

# ----- Map diagnosis -----
df['diagnosis_num'] = df['diagnosis'].map({'M': 1, 'B': 0})

# ----- Target distribution -----
plt.figure(figsize=(6,4))
sns.countplot(x=df['diagnosis'])
plt.title("Target Distribution (M = Malignant, B = Benign)")
plt.show()

# ----- Correlation heatmap -----
plt.figure(figsize=(14,12))
sns.heatmap(df.drop(columns=['id','diagnosis']).corr(), cmap='coolwarm', annot=False)
plt.title("Correlation Heatmap of Numeric Features")
plt.show()

# ----- Histograms of selected important features -----
features_to_plot = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
    'compactness_mean', 'concavity_mean', 'concave_points_mean'
]

for col in features_to_plot:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()

# ----- Boxplots for distribution/outliers -----
for col in features_to_plot:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.show()

# ----- Feature vs Diagnosis -----
plt.figure(figsize=(6,4))
sns.violinplot(x='diagnosis', y='radius_mean', data=df)
plt.title("Mean Radius vs Diagnosis")
plt.show()

# ----- Pairplot -----
pairplot_cols = [
    'radius_mean','texture_mean','perimeter_mean',
    'area_mean','smoothness_mean','diagnosis'
]

sns.pairplot(df[pairplot_cols], hue='diagnosis')
plt.show()

# ----- IQR OUTLIER DETECTION -----

numeric_cols = df.drop(columns=['id','diagnosis','diagnosis_num'])

iqr_summary = []

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Count outliers
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col].count()
    outlier_percent = outliers / len(df) * 100

    iqr_summary.append({
        "Feature": col,
        "IQR": IQR,
        "Lower Bound": lower_bound,
        "Upper Bound": upper_bound,
        "Outliers Count": outliers,
        "Outliers (%)": round(outlier_percent, 2)
    })

iqr_df = pd.DataFrame(iqr_summary)

print("\n=== IQR OUTLIER SUMMARY ===")
print(iqr_df.sort_values("Outliers Count", ascending=False))

# ----- Boxplots for top outlier features -----
top_outliers = iqr_df.sort_values("Outliers Count", ascending=False).head(5)['Feature']

for col in top_outliers:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f"IQR Outlier Check: {col}")
    plt.show()

# %% [markdown]
# **Data Preparation**

# %%
# ----- Drop useless columns -----
X = df.drop(columns=['id','diagnosis','diagnosis_num'])
y = df['diagnosis'].map({'B':0,'M':1}).astype(int)

# ----- Missing values detection -----
print("Missing values for features:\n", X.isnull().sum())
print("Missing values for the target:\n", y.isnull().sum())
"""
# ----- Outlier deletion using IQR -----
Q1 = X.quantile(0.25)
Q3 = X.quantile(0.75)
IQR = Q3 - Q1
mask = ~((X < (Q1 - 1.5 * IQR)) | (X > (Q3 + 1.5 * IQR))).any(axis=1)
print("Number of outliers removed:", len(X) - mask.sum())
X = X[mask]
y = y[mask]
"""
# 4) ----- Train-test split -----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ----- Standardization -----
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# %% [markdown]
# # **Modeling**

# %% [markdown]
# # tree-based models

# %%
models = {
    'DecisionTree': Pipeline([
        ('scaler', scaler),
        ('clf', DecisionTreeClassifier(random_state=42))
    ]),
    'RandomForest': Pipeline([
        ('scaler', scaler),
        ('clf', RandomForestClassifier(n_jobs=-1, random_state=42))
    ]),
    'ExtraTrees': Pipeline([
        ('scaler', scaler),
        ('clf', ExtraTreesClassifier(n_jobs=-1, random_state=42))
    ]),
    'GradientBoosting': Pipeline([
        ('scaler', scaler),
        ('clf', GradientBoostingClassifier(random_state=42))
    ]),
    'XGBoost': Pipeline([
        ('scaler', scaler),
        ('clf', XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_jobs=-1, random_state=42))
    ])
}

# Hyperparameter grids
param_grids = {
    'DecisionTree': {
        'clf__max_depth': [None, 3, 5],
        'clf__min_samples_leaf': [2, int(len(X_train)**(1/3)), 10]
    },
    'RandomForest': {
        'clf__n_estimators': [500, 1000],
        'clf__max_features': ['sqrt', 'log2', None],
        'clf__min_samples_leaf': [2, int(len(X_train)**(1/3))],
        'clf__bootstrap': [True, False]
    },
    'ExtraTrees': {
        'clf__n_estimators': [500, 1000],
        'clf__max_features': ['sqrt', 'log2', None],
        'clf__min_samples_leaf': [2, int(len(X_train)**(1/3))]
    },
    'GradientBoosting': {
        'clf__n_estimators': [200, 500, 1000],
        'clf__learning_rate': [0.001, 0.01, 0.1],
        'clf__max_depth': [1, 3, 5],
        'clf__min_samples_leaf': [2, int(len(X_train)**(1/3))]
    },
    'XGBoost': {
        'clf__n_estimators': [200, 500, 1000],
        'clf__learning_rate': [0.001, 0.01, 0.1],
        'clf__max_depth': [1, 3, 5],
        'clf__min_child_weight': [2, int(len(X_train)**(1/3))]
    }
}

# Run GridSearchCV for each model
best_models = {}

for name, model in models.items():
    print(f"\nSearching best hyperparameters for {name}...")
    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        cv=5,
        scoring=make_scorer(f1_score),
        n_jobs=-1
    )
    grid.fit(X_train_scaled, y_train)
    
    print(f"Best hyperparameters for {name}: {grid.best_params_}")
    print(f"Best CV F1 score: {grid.best_score_:.4f}")
    
    best_models[name] = grid.best_estimator_


# %% [markdown]
# # **Evaluation**

# %%
results = []

# Evaluate each model
for name, model in models.items():
    # Train
    model.fit(X_train_scaled, y_train)

    # Predict on test set
    y_pred_test = model.predict(X_test_scaled)

    # Predict on train set (to check for overfitting)
    y_pred_train = model.predict(X_train_scaled)

    # Compute test metrics
    acc_test = accuracy_score(y_test, y_pred_test)
    prec_test = precision_score(y_test, y_pred_test)
    rec_test = recall_score(y_test, y_pred_test)
    f1_test = f1_score(y_test, y_pred_test)

    # Compute train metrics
    acc_train = accuracy_score(y_train, y_pred_train)
    prec_train = precision_score(y_train, y_pred_train)
    rec_train = recall_score(y_train, y_pred_train)
    f1_train = f1_score(y_train, y_pred_train)

    # Optional: Cross-validation F1
    cv_f1 = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='f1')

    # Store results
    results.append({
        'Model': name,
        'Train Accuracy': acc_train,
        'Test Accuracy': acc_test,
        'Train F1': f1_train,
        'Test F1': f1_test,
        'Precision': prec_test,
        'Recall': rec_test,
        'CV F1 Mean': cv_f1.mean()
    })

    # Display confusion matrix
    cm = confusion_matrix(y_test, y_pred_test)
    plt.figure(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# Convert results to DataFrame and sort by Test F1 Score
results_df = pd.DataFrame(results).sort_values(by='Test F1', ascending=False)
print("\n=== Model Comparison ===")
print(results_df)

# %%
plt.figure(figsize=(8,6))
for name, pipe in models.items():
    if hasattr(pipe, "predict_proba"):
        y_proba = pipe.predict_proba(X_test_scaled)[:,1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, y_proba):.3f})")
plt.plot([0,1],[0,1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC curves (test set)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 📊 Model Performance Summary and Selection
# 
# Several tree-based classifiers were evaluated on the **Breast Cancer Wisconsin (Diagnostic)** dataset using cross-validation, test-set metrics, ROC–AUC analysis, and confusion matrices.
# 
# ---
# 
# ### 🔍 Comparative Analysis
# 
# - **Decision Tree**  
#   The lowest test accuracy, F1 score, and ROC–AUC. It also produces both false positives and false negatives.
# 
# - **Gradient Boosting**  
#   Demonstrates strong performance but falls short of the top models, with a lower recall and a higher number of missed malignant cases.
# 
# - **Random Forest, Extra Trees, and XGBoost**  
#   These models achieve the strongest overall performance:
#   - Test Accuracy ≈ **97.4%**
#   - Test F1 Score ≈ **0.963**
#   - Precision = **1.00**
#   - Recall ≈ **0.93**
#   - Only **3 false negatives** on the test set
#   - Excellent class separation with **ROC–AUC > 0.99**
# 
# ---
# 
# ### 🏆 Final Model Selection
# 
# Among the top-performing models, **XGBoost** achieves the **highest cross-validated F1 score**, indicating superior stability and generalization across folds, while maintaining identical test performance and error characteristics.
# 
# > **Selected Model:** **XGBoost**
# 
# ---
# 
# ### 🩺 Practical Consideration
# 
# In a clinical setting, minimizing false negatives is critical. While all top models perform well, further threshold tuning could reduce missed malignant cases at the cost of a small increase in false positives.
# 
# ---
# 
# ### ✅ Conclusion
# 
# **XGBoost** offers the best balance between predictive performance, robustness, and reliability, making it the preferred model for this classification task.
# 

# %% [markdown]
# **Variable Importance Plot for XGBoost**

# %%
gb_model = models['XGBoost'].named_steps['clf']

# Get feature importances
importances = gb_model.feature_importances_

# Create a DataFrame for easier plotting
feature_names = X_train.columns  # Original feature names
feat_imp_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
})

# Sort features by importance
feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False)

# Plot
plt.figure(figsize=(10,6))
plt.barh(feat_imp_df['Feature'], feat_imp_df['Importance'], color='skyblue')
plt.gca().invert_yaxis()
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.title('Feature Importance - XGBoost')
plt.show()

# %% [markdown]
# ## 🌲 XGBoost Feature Importance Interpretation
# 
# The feature importance plot reveals a **highly concentrated reliance on a small subset of features**.
# 
# - **`perimeter_worst`** dominates the model, accounting for **approximately 50%** of the total importance.
# - **`radius_worst`** and **`concave_points_mean`** contribute moderately, while a small number of additional features provide minor support.
# - The majority of clinically relevant variables receive **near-zero importance**, indicating limited influence on the final predictions.
# 
# This strong dependence on a few correlated size-related features suggests that, despite excellent predictive performance, the model’s decisions are **not evenly distributed across the feature space**. Such concentration can reduce robustness and increase sensitivity to noise or measurement variability in the dominant features.
# 
# While XGBoost effectively captures complex nonlinear patterns, its feature usage indicates **reduced interpretability and potential vulnerability to feature-specific bias**.
# 
# In contrast, **RLT-based methods** promote more balanced feature utilization through randomized splits and regularization, leading to improved stability, reduced overfitting, and more **clinically reliable and interpretable predictions**.
# 

# %% [markdown]
# # **RLT**

# %%
def variance_impurity(y):
    return np.var(y, ddof=0) if len(y) > 0 else 0.0

def gini_impurity(y):
    if len(y) == 0:
        return 0.0
    values, counts = np.unique(y.astype(int), return_counts=True)
    ps = counts / counts.sum()
    return 1.0 - np.sum(ps ** 2)

def impurity(y, task="regression"):
    return variance_impurity(y) if task == "regression" else gini_impurity(y)

def impurity_reduction(y_parent, y_left, y_right, task="regression"):
    n = len(y_parent)
    if n == 0:
        return 0.0
    return impurity(y_parent, task) - (
        len(y_left) / n * impurity(y_left, task)
        + len(y_right) / n * impurity(y_right, task)
    )

# %%
def pd_fraction_from_mode(pd_mode):
    return {"none": 0.0, "moderate": 0.5, "aggressive": 0.8}[pd_mode]

# %%
def compute_vi_on_node_oob(
    X_df,
    y,
    task="regression",
    n_estimators=100,
    random_state=None,
    min_samples_leaf=1,
    max_depth=None,
):
    rng = np.random.default_rng(random_state)
    X = X_df.to_numpy()
    y = np.asarray(y)

    n, p = X.shape
    all_idx = np.arange(n)

    vi = np.zeros(p, dtype=float)
    counts = np.zeros(p, dtype=float)

    for _ in range(n_estimators):
        boot = rng.integers(0, n, size=n)              
        boot_unique = np.unique(boot)
        oob_mask = np.ones(n, dtype=bool)
        oob_mask[boot_unique] = False
        oob = all_idx[oob_mask]

        if oob.size == 0:
            continue

        seed = int(rng.integers(0, 2**31 - 1))
        if task == "regression":
            tree = ExtraTreeRegressor(
                splitter="random",
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=seed,
            )
        else:
            tree = ExtraTreeClassifier(
                splitter="random",
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=seed,
            )

        tree.fit(X[boot], y[boot])

        base_pred = tree.predict(X[oob])
        if task == "regression":
            base_err = np.mean((y[oob] - base_pred) ** 2)
        else:
            base_err = np.mean(y[oob] != base_pred)

        for j in range(p):
            Xp = X[oob].copy()
            rng.shuffle(Xp[:, j])                      # permute feature j on OOB
            pred = tree.predict(Xp)
            if task == "regression":
                err = np.mean((y[oob] - pred) ** 2)
            else:
                err = np.mean(y[oob] != pred)

            vi[j] += (err - base_err)
            counts[j] += 1

    vi = np.maximum(0.0, vi / np.maximum(counts, 1))
    return (
        pd.DataFrame({"Feature": X_df.columns, "Importance": vi})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


# %%
def rlt_root_node(
    X_train_scaled,
    y_train,
    feature_names,
    M,
    k,
    pd_mode,
    p0,
    nmin,
    random_state,
    task="regression",
    n_estimators_embedded=100,
    alpha=0.25
):
    X_root = pd.DataFrame(X_train_scaled, columns=feature_names)
    y_root = np.asarray(y_train)
    n, p = X_root.shape

    # VI at root (no repeats, no embedded model returned)
    importance_df = compute_vi_on_node(
        X_root,
        y_root,
        task=task,
        n_estimators=n_estimators_embedded,
        random_state=random_state
    )

    # Optional root protection (can be empty)
    p0 = int(max(0, min(p0 or 0, p)))
    protected_features = importance_df.head(p0)["Feature"].tolist() if p0 > 0 else []

    # ✅ NO muting at root (recommended)
    muted_features = []

    return {
        "importance_df": importance_df,
        "muted_features": muted_features,
        "protected_features": protected_features,
        "remaining_features": feature_names,
        "M": M,
        "k": k,
        "pd_mode": pd_mode,
        "p0": p0,
        "nmin": nmin,
        "n": n,
        "p": p,
        "task": task,
        "n_estimators_embedded": n_estimators_embedded,
        "alpha": alpha
    }


# %%
def rlt_child_node(
    X,
    y,
    feature_names,
    k,
    pd_mode,
    p0,
    nmin,
    n_estimators_embedded,
    random_state,
    muted_parent,
    protected_parent,
    task="regression",
    alpha=0.25,
    n_candidates=8,
):
    rng = np.random.default_rng(random_state)
    X_df = pd.DataFrame(X, columns=feature_names)
    y = np.asarray(y)

    if len(y) <= nmin:
        return {"is_leaf": True, "prediction": np.mean(y), "n": len(y)}

    muted_parent = list(muted_parent)
    protected_parent = list(dict.fromkeys(protected_parent))

    available = [f for f in feature_names if f not in muted_parent or f in protected_parent]
    if len(available) == 0:
        return {"is_leaf": True, "prediction": np.mean(y), "n": len(y)}

    vi_df = compute_vi_on_node_oob(
        X_df[available],
        y,
        task=task,
        n_estimators=n_estimators_embedded,
        random_state=random_state,
    )

    # ------------------ MUTING ------------------
    frac = pd_fraction_from_mode(pd_mode)
    n_mute = int(frac * len(available))
    candidates = vi_df[~vi_df["Feature"].isin(protected_parent)]
    to_mute = candidates.tail(n_mute)["Feature"].tolist()
    muted = list(set(muted_parent + to_mute))

    available = [f for f in feature_names if f not in muted or f in protected_parent]
    if len(available) == 0:
        return {"is_leaf": True, "prediction": np.mean(y), "n": len(y)}

    vi_df = vi_df[vi_df["Feature"].isin(available)]
    max_vi = vi_df["Importance"].max()
    eligibles = (
        vi_df[vi_df["Importance"] >= alpha * max_vi]["Feature"].tolist()
        if max_vi > 0
        else available
    )

    split_vars = eligibles[:k] if len(eligibles) >= k else eligibles

    # ------------------ SPLIT SEARCH ------------------
    best = None
    best_score = -np.inf

    def thresholds(v):
        qs = np.linspace(0.05, 0.95, n_candidates)
        return np.unique(np.quantile(v, qs))

    if len(split_vars) == 1:
        v = split_vars[0]
        vals = X_df[v].values
        for t in thresholds(vals):
            mask = vals <= t
            if mask.sum() == 0 or mask.sum() == len(y):
                continue
            score = impurity_reduction(y, y[mask], y[~mask], task)
            if score > best_score:
                best_score = score
                best = ("single", v, t)

    else:
        coefs = []
        for v in split_vars:
            if np.std(X_df[v]) == 0:
                sgn = 1.0
            else:
                c = pearsonr(X_df[v], y)[0]
                sgn = np.sign(c) if not np.isnan(c) else 1.0
            vi = vi_df.set_index("Feature").loc[v, "Importance"]
            coefs.append(sgn * np.sqrt(vi))

        coefs = np.array(coefs)
        coefs /= np.linalg.norm(coefs) + 1e-12
        Z = X_df[split_vars].values @ coefs

        for t in thresholds(Z):
            mask = Z <= t
            if mask.sum() == 0 or mask.sum() == len(y):
                continue
            score = impurity_reduction(y, y[mask], y[~mask], task)
            if score > best_score:
                best_score = score
                best = ("linear", split_vars, coefs, t)

    if best is None:
        return {"is_leaf": True, "prediction": np.mean(y), "n": len(y)}

    # ------------------ APPLY SPLIT ------------------
    if best[0] == "single":
        _, v, t = best
        mask = X_df[v].values <= t
        protected = list(dict.fromkeys(protected_parent + [v]))
        info = {"type": "single", "variable": v, "threshold": float(t)}
    else:
        _, vars_, coefs_, t = best
        Z = X_df[vars_].values @ coefs_
        mask = Z <= t
        protected = list(dict.fromkeys(protected_parent + vars_))
        info = {
            "type": "linear",
            "variables": vars_,
            "coefficients": coefs_.tolist(),
            "threshold": float(t),
        }

    return {
        "is_leaf": False,
        "split_info": info,
        "muted_features": muted,
        "protected_features": protected,
        "X_left": X[mask],
        "y_left": y[mask],
        "X_right": X[~mask],
        "y_right": y[~mask],
    }

# %%
def grow_rlt_tree(
    X,
    y,
    feature_names,
    k,
    pd_mode,
    p0,
    nmin,
    n_estimators_embedded,
    random_state,
    muted_parent,
    protected_parent,
    task="regression",
    alpha=0.25,
):
    node = rlt_child_node(
        X,
        y,
        feature_names,
        k,
        pd_mode,
        p0,
        nmin,
        n_estimators_embedded,
        random_state,
        muted_parent,
        protected_parent,
        task,
        alpha,
    )

    if node["is_leaf"]:
        return node

    node["left"] = grow_rlt_tree(
        node["X_left"], node["y_left"], feature_names,
        k, pd_mode, p0, nmin, n_estimators_embedded,
        random_state + 1, node["muted_features"], node["protected_features"], task, alpha
    )
    node["right"] = grow_rlt_tree(
        node["X_right"], node["y_right"], feature_names,
        k, pd_mode, p0, nmin, n_estimators_embedded,
        random_state + 2, node["muted_features"], node["protected_features"], task, alpha
    )
    return node

# %%
def fit_rlt_forest(
    X,
    y,
    feature_names,
    M,
    k,
    pd_mode,
    p0,
    nmin,
    n_estimators_embedded,
    random_state,
    task="regression",
    alpha=0.25,
):
    forest = []
    for m in range(M):
        forest.append(
            grow_rlt_tree(
                X, y, feature_names,
                k, pd_mode, p0, nmin, n_estimators_embedded,
                random_state + 1000 * m, [], [], task, alpha
            )
        )
    return forest

# %%
def predict_one_tree(tree, x_row):
    node = tree
    while not node["is_leaf"]:
        split = node["split_info"]

        if split["type"] == "single":
            var = split["variable"]
            threshold = split["threshold"]
            if x_row[var] <= threshold:
                node = node["left"]
            else:
                node = node["right"]
        else:
            vars_ = split["variables"]
            coefs = np.array(split["coefficients"])
            z = np.dot(x_row[vars_], coefs)
            if z <= split["threshold"]:
                node = node["left"]
            else:
                node = node["right"]

    return node["prediction"]


# %%
def predict_rlt_forest(forest, X_test_df):
    preds = np.zeros(len(X_test_df))

    for i in range(len(X_test_df)):
        x_row = X_test_df.iloc[i]
        preds[i] = np.mean([predict_one_tree(tree, x_row) for tree in forest])

    # binary classification via regression-style averaging
    return (preds >= 0.5).astype(int)


# %%
# Build DataFrames with column names
X_train_df = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_df  = pd.DataFrame(X_test_scaled, columns=X.columns)

# %%
# Train RLT forest
forest = fit_rlt_forest(
    X=X_train_df.values,                 
    y=y_train.values,                    
    feature_names=X.columns.tolist(),
    M=30,
    k=2,
    pd_mode="moderate",
    p0=5,
    nmin=20,
    n_estimators_embedded=50,
    random_state=42,
    task="classification"
)

# Predict
y_pred = predict_rlt_forest(forest, X_test_df)

# Evaluation
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

acc = accuracy_score(y_test, y_pred)
print("RLT Test Accuracy:", acc)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# %%
rlt_official_settings = [
    {"k": 1, "pd_mode": "none"},
    {"k": 1, "pd_mode": "moderate"},
    {"k": 1, "pd_mode": "aggressive"},

    {"k": 2, "pd_mode": "none"},
    {"k": 2, "pd_mode": "moderate"},
    {"k": 2, "pd_mode": "aggressive"},

    {"k": 5, "pd_mode": "none"},
    {"k": 5, "pd_mode": "moderate"},
    {"k": 5, "pd_mode": "aggressive"},
]


# %%
tuning_grid = {
    "M": [30, 50],
    "p0": [int(np.log(X.shape[1]))],
    "nmin": [10, 20],
    "n_estimators_embedded": [30, 50],
}

# %%
import os
print("Visible CPU cores:", os.cpu_count())


# %%
def tune_rlt_forest_fast(
    X, y, feature_names, tuning_grid, rlt_official_settings,
    random_state=42, task="classification", n_splits=5, n_jobs=-1
):
    # ---- make X,y safe as numpy arrays for indexing ----
    X_np = X.to_numpy() if isinstance(X, (pd.DataFrame, pd.Series)) else np.asarray(X)
    y_np = y.to_numpy() if isinstance(y, (pd.DataFrame, pd.Series)) else np.asarray(y).ravel()

    # splitter + fixed splits
    if task == "classification":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(splitter.split(X_np, y_np))
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(splitter.split(X_np))

    # build validation DataFrame each fold (safe & avoids your error)
    grid = list(product(
        tuning_grid["M"],
        tuning_grid["p0"],
        tuning_grid["nmin"],
        tuning_grid["n_estimators_embedded"],
    ))
    combos = [(M, p0, nmin, ET, s["k"], s["pd_mode"])
              for (M, p0, nmin, ET) in grid
              for s in rlt_official_settings]

    def eval_combo(M, p0, nmin, ET, k, pd_mode):
        scores = []
        for fold, (train_idx, val_idx) in enumerate(splits):
            X_tr = X_np[train_idx]
            y_tr = y_np[train_idx]
            X_val = X_np[val_idx]
            y_val = y_np[val_idx]

            forest = fit_rlt_forest(
                X=X_tr, y=y_tr, feature_names=feature_names,
                M=M, k=k, pd_mode=pd_mode, p0=p0, nmin=nmin,
                n_estimators_embedded=ET,
                random_state=random_state + fold,
                task=task,
            )

            X_val_df = pd.DataFrame(X_val, columns=feature_names)
            y_pred = predict_rlt_forest(forest, X_val_df)
            scores.append(accuracy_score(y_val, y_pred))

        return {
            "M": M, "k": k, "pd_mode": pd_mode, "p0": p0, "nmin": nmin,
            "n_estimators_embedded": ET,
            "mean_cv_accuracy": float(np.mean(scores)),
            "std_cv_accuracy": float(np.std(scores)),
        }

    rows = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(eval_combo)(*c) for c in combos
    )

    df_out = (pd.DataFrame(rows)
          .sort_values("mean_cv_accuracy", ascending=False)
          .reset_index(drop=True))

    df_out.to_csv("rlt_tuning_results.csv", index=False)
    return df_out

# %%
results = tune_rlt_forest_fast(
    X, y, feature_names,
    tuning_grid=tuning_grid,
    rlt_official_settings=rlt_official_settings,
    n_splits=2,
    n_jobs=-1   # all cores
)


# %%
print(results)

# %% [markdown]
# ## 🔧 RLT Hyperparameter Tuning Results and Selection
# 
# The RLT model was tuned using cross-validation over a grid of structural and regularization hyperparameters.  
# Model selection is based on **mean cross-validated accuracy** and its **stability across folds** (standard deviation).
# 
# ---
# 
# ### 🏆 Best Hyperparameter Configuration (Highest CV Accuracy)
# 
# The top-performing configuration achieves the **highest mean CV accuracy**:
# 
# - **M = 50**  
# - **k = 1**  
# - **pd_mode = none**  
# - **p0 = 3**  
# - **nmin = 10**  
# - **n_estimators_embedded = 50**  
# 
# **Performance:**
# - Mean CV Accuracy: **0.961**
# - CV Std: **0.010**
# 
# This configuration maximizes predictive performance and is selected as the **best overall model** 
# 
# 

# %%
RLTF = fit_rlt_forest(
    X=X_train_df.values,                 
    y=y_train.values,                    
    feature_names=X.columns.tolist(),
    M=50,
    k=1,
    pd_mode="none",
    p0=3,
    nmin=10,
    n_estimators_embedded=50,
    random_state=42,
    task="classification"
)
# Predict
y_pred = predict_rlt_forest(forest, X_test_df)

# Evaluation
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

acc = accuracy_score(y_test, y_pred)
print("RLT Test Accuracy:", acc)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# %% [markdown]
# # Evaluation

# %%
def get_positive_scores(model, X_):
    """
    Returns a continuous score for the positive class.
    Tries predict_proba[:,1], then decision_function, else falls back to predict().
    """
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X_)
        if p.ndim == 2 and p.shape[1] >= 2:
            return p[:, 1]
        return p.ravel()

    if hasattr(model, "decision_function"):
        s = model.decision_function(X_)
        return np.asarray(s).ravel()

    # Fallback (not ideal, but avoids crashing)
    return np.asarray(model.predict(X_)).ravel()


# %%
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_train_df.columns)
RLTpred = predict_rlt_forest(RLTF, X_test_scaled_df)

# %%
# RLT scores (continuous, for ROC/PR)
def predict_rlt_forest_scores(forest, X_test_df):
    """
    Returns probability-like scores in [0,1]:
    mean of predict_one_tree over all trees.
    X_test_df must be a pandas DataFrame (because we use .iloc).
    """
    scores = np.zeros(len(X_test_df), dtype=float)
    for i in range(len(X_test_df)):
        x_row = X_test_df.iloc[i]
        scores[i] = np.mean([predict_one_tree(tree, x_row) for tree in forest])
    return scores

# %%
# Visuals: ROC + PR
def plot_roc_and_pr(y_true, scores_a, scores_b, label_a="RLT", label_b="XGBoost"):
    # ROC
    fpr_a, tpr_a, _ = roc_curve(y_true, scores_a)
    fpr_b, tpr_b, _ = roc_curve(y_true, scores_b)

    auc_a = roc_auc_score(y_true, scores_a)
    auc_b = roc_auc_score(y_true, scores_b)

    plt.figure()
    plt.plot(fpr_a, tpr_a, label=f"{label_a} (AUC={auc_a:.3f})")
    plt.plot(fpr_b, tpr_b, label=f"{label_b} (AUC={auc_b:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves (Test Set)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    # PR
    prec_a, rec_a, _ = precision_recall_curve(y_true, scores_a)
    prec_b, rec_b, _ = precision_recall_curve(y_true, scores_b)

    ap_a = average_precision_score(y_true, scores_a)
    ap_b = average_precision_score(y_true, scores_b)

    plt.figure()
    plt.plot(rec_a, prec_a, label=f"{label_a} (AP={ap_a:.3f})")
    plt.plot(rec_b, prec_b, label=f"{label_b} (AP={ap_b:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curves (Test Set)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

# %%
X_for_rlt = X_test_scaled_df
rlt_scores_test = predict_rlt_forest_scores(RLTF, X_for_rlt)
xgb_scores_test = gb_model.predict_proba(X_test_df)[:, 1]
plot_roc_and_pr(y_test, rlt_scores_test, gb_scores_test, label_a="RLT", label_b="XGBoost")

# Confusion matrices (threshold 0.5)
rlt_pred_test = (rlt_scores_test >= 0.5).astype(int)
gb_pred_test  = (gb_scores_test  >= 0.5).astype(int)

plt.figure()
ConfusionMatrixDisplay.from_predictions(y_test, rlt_pred_test)
plt.title("Confusion Matrix — RLT (Test Set)")
plt.show()

plt.figure()
ConfusionMatrixDisplay.from_predictions(y_test, gb_pred_test)
plt.title("Confusion Matrix — XGBoost (Test Set)")
plt.show()


# %% [markdown]
# ## Test-set performance summary (RLT vs. XGBoost)
# 
# ### 1) ROC Curve (AUC)
# - **RLT: AUC = 0.999**
# - **XGBoost: AUC = 0.991**
# 
# Both models exhibit near-perfect class separation on the test set. RLT shows a small advantage in AUC, indicating slightly stronger discrimination across thresholds.
# 
# ---
# 
# ### 2) Precision–Recall Curve (Average Precision, AP)
# - **RLT: AP = 0.998**
# - **XGBoost: AP = 0.988**
# 
# Both models maintain very high precision across most recall levels. The higher AP for RLT suggests better overall precision–recall tradeoff.
# 
# ---
# 
# ### 3) Confusion matrices 
# 
# #### RLT (Test Set)
# - **TN = 72**, **FP = 0**
# - **FN = 3**,  **TP = 39**
# 
# #### XGBoost (Test Set)
# - **TN = 72**, **FP = 0**
# - **FN = 4**,  **TP = 38**
# 
# ---
# 
# ### 4) Key metrics at this threshold
# 
# | Metric | RLT | XGBoost |
# |---|---:|---:|
# | Accuracy | (72+39)/114 = **0.9737** | (72+38)/114 = **0.9649** |
# | Precision (PPV) | 39/(39+0) = **1.0000** | 38/(38+0) = **1.0000** |
# | Recall (TPR) | 39/(39+3) = **0.9286** | 38/(38+4) = **0.9048** |
# | Specificity (TNR) | 72/(72+0) = **1.0000** | 72/(72+0) = **1.0000** |
# | F1-score | **0.9630** | **0.9500** |
# 
# ---
# 
# ### 5) Interpretation / which is “better” here?
# 
# - **RLT** achieves **higher recall** and **higher F1**, while maintaining **perfect precision** and **zero false positives**. It also produces **fewer false negatives** (3 vs. 4), which is particularly important in medical diagnosis tasks where missing malignant cases is costly.
# - **XGBoost** still performs exceptionally well, but it misses one additional positive case at this threshold and has slightly lower overall classification balance (F1).
# 
# ✅ **Conclusion:** On this test set, **RLT is the stronger model overall**
# 

# %%
# --- 1) "RL gain" proxy from your node: impurity reduction of the chosen split ---
def node_gain(node, task="regression"):
    """
    Gain/reward proxy at this node = impurity reduction of the split.
    Uses node['y_left'] and node['y_right'] which you already store.
    """
    y_left = np.asarray(node["y_left"])
    y_right = np.asarray(node["y_right"])
    y_parent = np.concatenate([y_left, y_right], axis=0)
    return impurity_reduction(y_parent, y_left, y_right, task=task)


# %%
# --- 2) Accumulate gains along the path taken by ONE sample in ONE tree ---
def path_gain_one_tree(tree, x_row, task="regression"):
    """
    Returns dict feature -> accumulated gain along this sample's path.
    For linear splits, gain is distributed across variables proportional to |coef|.
    """
    gains = {}
    node = tree

    while not node["is_leaf"]:
        g = node_gain(node, task=task)
        split = node["split_info"]

        if split["type"] == "single":
            v = split["variable"]
            gains[v] = gains.get(v, 0.0) + g

            if x_row[v] <= split["threshold"]:
                node = node["left"]
            else:
                node = node["right"]

        else:  # linear
            vars_ = split["variables"]
            coefs = np.array(split["coefficients"], dtype=float)

            w = np.abs(coefs)
            w = w / (w.sum() + 1e-12)  # distribute gain
            for v, ww in zip(vars_, w):
                gains[v] = gains.get(v, 0.0) + g * float(ww)

            z = float(np.dot(x_row[vars_], coefs))
            if z <= split["threshold"]:
                node = node["left"]
            else:
                node = node["right"]

    return gains


# %%
# --- 3) Average path gains across the forest and normalize to [0,1] ---
def path_gain_forest(forest, x_row, feature_names, task="regression"):
    total = {f: 0.0 for f in feature_names}
    for tree in forest:
        g = path_gain_one_tree(tree, x_row, task=task)
        for k, v in g.items():
            total[k] += v

    # average over trees
    M = max(len(forest), 1)
    for k in total:
        total[k] /= M

    # normalize to [0,1] for weighting
    mx = max(total.values()) if total else 1.0
    if mx > 0:
        total = {k: v / mx for k, v in total.items()}
    return total


# %%
# --- 4) Local "push" per feature via replacement with background values ---
def local_feature_push(
    forest,
    x_row,
    X_background_df,
    feature_names,
    n_bg=200,
    random_state=0,
):
    """
    For each feature f:
      push[f] = base_score - mean_score( x with f replaced by background samples )
    Positive push => feature pushes score upward toward class 1.
    """
    rng = np.random.default_rng(random_state)

    base = float(predict_rlt_forest_scores(forest, pd.DataFrame([x_row]))[0])

    # sample background rows
    idx = rng.integers(0, len(X_background_df), size=min(n_bg, len(X_background_df)))
    bg = X_background_df.iloc[idx]

    pushes = {}
    for f in feature_names:
        X_pert = pd.DataFrame([x_row] * len(bg)).reset_index(drop=True)
        X_pert[f] = bg[f].to_numpy()
        pert_mean = float(predict_rlt_forest_scores(forest, X_pert).mean())
        pushes[f] = base - pert_mean

    return base, pushes



# %%
# --- 5) Build weighted explanation + heatmap ---
def explain_rlt_heatmap_one(
    forest,
    X_test_df,
    X_train_df,
    feature_names,
    i=0,
    task="regression",
    top_k=15,
    n_bg=200,
    random_state=0,
):
    """
    Weighted_impact[f] = local_push[f] * gain_weight[f]
    gain_weight[f] = normalized path gain across the forest
    """
    x_row = X_test_df.iloc[i]

    gain_w = path_gain_forest(forest, x_row, feature_names, task=task)
    base, push = local_feature_push(
        forest, x_row, X_train_df, feature_names,
        n_bg=n_bg, random_state=random_state
    )

    weighted = {f: push[f] * gain_w[f] for f in feature_names}

    # pick top_k by absolute weighted impact
    feats = sorted(feature_names, key=lambda f: abs(weighted[f]), reverse=True)[:top_k]
    vals = np.array([weighted[f] for f in feats], dtype=float)[None, :]  # 1 x K

    # plot heatmap
    plt.figure(figsize=(max(8, top_k * 0.6), 2.6))
    plt.imshow(vals, aspect="auto")
    plt.yticks([0], [f"sample {i} (score={base:.3f})"])
    plt.xticks(range(len(feats)), feats, rotation=60, ha="right")
    plt.colorbar(label="Weighted impact = (local push) × (gain weight)")
    plt.title("RLT Feature Heatmap (per prediction, weighted by split-gain)")
    plt.tight_layout()
    plt.show()

    # return a table for reporting
    return base, pd.DataFrame({
        "feature": feats,
        "gain_weight": [gain_w[f] for f in feats],
        "local_push": [push[f] for f in feats],
        "weighted_impact": [weighted[f] for f in feats],
    })

# %%
base_score, expl_table = explain_rlt_heatmap_one(
    forest=RLTF,
    X_test_df=X_test_df,
    X_train_df=X_train_df,      # background distribution (train)
    feature_names=feature_names,
    i=0,                        # index of the sample to explain
    task="classification",          # or "classification" if your y is 0/1
    top_k=15,
    n_bg=200,
    random_state=42,
)

expl_table

# %%
def explain_one_line(expl_table, score, thr=0.5, top_n=3):
    pred = 1 if score >= thr else 0
    label = "malignant" if pred == 1 else "benign"

    neg = expl_table.sort_values("weighted_impact").head(top_n)
    pos = expl_table.sort_values("weighted_impact", ascending=False).head(top_n)

    neg_txt = ", ".join([f"{r.feature} ({r.weighted_impact:+.3f})" for _, r in neg.iterrows()])
    pos_txt = ", ".join([f"{r.feature} ({r.weighted_impact:+.3f})" for _, r in pos.iterrows()])

    print(f"Score={score:.3f} → predicted {label} (threshold={thr}).")
    print(f"Main benign drivers (↓ malignant score): {neg_txt}")
    print(f"Main malignant drivers (↑ malignant score): {pos_txt}")





# %%
explain_one_line(expl_table, base_score, thr=0.5, top_n=3)

# %%
import os, json, joblib

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

joblib.dump(RLTF, os.path.join(MODELS_DIR, "RLTF.joblib"))
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))

feature_names = list(X_train_df.columns)
with open(os.path.join(MODELS_DIR, "feature_names.json"), "w") as f:
    json.dump(feature_names, f, indent=2)

print("✅ Exported to ./models/")


# %%
import pandas as pd

bg = pd.DataFrame(X_train_scaled, columns=X.columns)
bg.to_parquet("models/background_scaled.parquet", index=False)
print(f"✅ Saved models/background_scaled.parquet with {len(bg)} rows")


# %% [markdown]
# #  Neural RLT 

# %%
class NeuralRLTTree(BaseEstimator, ClassifierMixin):
    """
    Neural Network-based Randomized Learning Tree
    Uses a deep neural network instead of traditional decision tree
    """

    def __init__(self, max_features='sqrt', hidden_layers=[64, 32, 16],
                 dropout_rate=0.3, learning_rate=0.001, epochs=50,
                 batch_size=32, random_state=None):
        self.max_features = max_features
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.model = None
        self.feature_indices_ = None
        self.n_features_in_ = None
        self.classes_ = None

    def _build_model(self, input_dim, output_dim):
        """Build the neural network architecture"""
        model = Sequential()

        # Input layer
        model.add(Input(shape=(input_dim,)))

        # Hidden layers with batch normalization and dropout
        for i, units in enumerate(self.hidden_layers):
            model.add(Dense(
                units,
                activation='relu',
                kernel_initializer='he_normal',
                name=f'hidden_{i+1}'
            ))
            model.add(BatchNormalization(name=f'bn_{i+1}'))
            model.add(Dropout(self.dropout_rate, name=f'dropout_{i+1}'))

        # Output layer
        if output_dim == 2:
            model.add(Dense(1, activation='sigmoid', name='output'))
            model.compile(
                optimizer=Adam(learning_rate=self.learning_rate),
                loss='binary_crossentropy',
                metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
            )
        else:
            model.add(Dense(output_dim, activation='softmax', name='output'))
            model.compile(
                optimizer=Adam(learning_rate=self.learning_rate),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )

        return model

    def fit(self, X, y):
        """Train the neural network tree"""
        # Ensure numpy arrays
        X = np.asarray(X)
        y = np.asarray(y)

        if self.random_state is not None:
            np.random.seed(self.random_state)
            tf.random.set_seed(self.random_state)

        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]

        # Random feature selection (like traditional RLT)
        if self.max_features == 'sqrt':
            n_features = int(np.sqrt(self.n_features_in_))
        elif self.max_features == 'log2':
            n_features = int(np.log2(self.n_features_in_))
        elif isinstance(self.max_features, int):
            n_features = self.max_features
        else:
            n_features = self.n_features_in_

        n_features = max(1, min(n_features, self.n_features_in_))
        self.feature_indices_ = np.random.choice(
            self.n_features_in_,
            size=n_features,
            replace=False
        )

        # Select features (NumPy indexing)
        X_selected = X[:, self.feature_indices_]

        # Build and train model
        self.model = self._build_model(
            input_dim=n_features,
            output_dim=len(self.classes_)
        )

        # Callbacks
        early_stop = EarlyStopping(
            monitor='loss',
            patience=10,
            restore_best_weights=True,
            verbose=0
        )

        reduce_lr = ReduceLROnPlateau(
            monitor='loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=0
        )

        # Train
        self.model.fit(
            X_selected, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=[early_stop, reduce_lr],
            verbose=0,
            validation_split=0.1
        )

        return self

    def predict_proba(self, X):
        """Predict class probabilities"""
        X = np.asarray(X)
        X_selected = X[:, self.feature_indices_]

        if len(self.classes_) == 2:
            proba_class_1 = self.model.predict(X_selected, verbose=0)
            proba_class_0 = 1 - proba_class_1
            return np.hstack([proba_class_0, proba_class_1])
        else:
            return self.model.predict(X_selected, verbose=0)

    def predict(self, X):
        """Predict class labels"""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def get_feature_importance(self, X, y):
        """Calculate feature importance using permutation"""
        X = np.asarray(X)
        y = np.asarray(y)
        return permutation_importance(
            self, X, y,
            n_repeats=10,
            random_state=self.random_state,
            scoring='accuracy'
        )


print("✓ NeuralRLTTree class defined successfully")


# %%
class NeuralRLTForest(BaseEstimator, ClassifierMixin):
    """
    Neural Network-based Randomized Learning Forest
    Ensemble of Neural RLT Trees
    """

    def __init__(self, n_estimators=10, max_features='sqrt',
                 hidden_layers=[64, 32, 16], dropout_rate=0.3,
                 learning_rate=0.001, epochs=50, batch_size=32,
                 bootstrap=True, random_state=None, n_jobs=-1):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.trees_ = []
        self.classes_ = None

    def fit(self, X, y):
        """Train the neural forest (NumPy only)"""
        X = np.asarray(X)
        y = np.asarray(y)

        self.classes_ = np.unique(y)
        rng = np.random.RandomState(self.random_state)

        print(f"Training Neural RLT Forest with {self.n_estimators} trees...")

        n_samples = X.shape[0]

        for i in range(self.n_estimators):
            # Bootstrap sampling
            if self.bootstrap:
                indices = rng.choice(n_samples, size=n_samples, replace=True)
                X_boot, y_boot = X[indices], y[indices]
            else:
                X_boot, y_boot = X, y

            # Create and train tree
            tree = NeuralRLTTree(
                max_features=self.max_features,
                hidden_layers=self.hidden_layers,
                dropout_rate=self.dropout_rate,
                learning_rate=self.learning_rate,
                epochs=self.epochs,
                batch_size=self.batch_size,
                random_state=rng.randint(0, 10000)
            )

            tree.fit(X_boot, y_boot)
            self.trees_.append(tree)

            if (i + 1) % 5 == 0 or (i + 1) == self.n_estimators:
                print(f"  Trained {i + 1}/{self.n_estimators} trees")

        return self

    def predict_proba(self, X):
        """Predict class probabilities (average of all trees)"""
        X = np.asarray(X)
        all_proba = np.array([tree.predict_proba(X) for tree in self.trees_])
        return np.mean(all_proba, axis=0)

    def predict(self, X):
        """Predict class labels"""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def get_feature_importance(self, X, y):
        """Aggregate feature importance from all trees"""
        X = np.asarray(X)
        y = np.asarray(y)
        importances = []
        for tree in self.trees_:
            imp = tree.get_feature_importance(X, y)
            importances.append(imp.importances_mean)

        return np.mean(importances, axis=0)


print("✓ NeuralRLTForest class defined successfully")


# %%
# Train Neural RLT Tree
neural_rlt_tree = NeuralRLTTree(
    max_features='sqrt',
    hidden_layers=[64, 32, 16],
    dropout_rate=0.3,
    learning_rate=0.001,
    epochs=100,
    batch_size=32,
    random_state=42
)

start_time = time.time()
neural_rlt_tree.fit(X_train_scaled, y_train)
neural_tree_time = time.time() - start_time

# Predictions
y_pred_neural_tree = neural_rlt_tree.predict(X_test_scaled)
y_proba_neural_tree = neural_rlt_tree.predict_proba(X_test_scaled)[:, 1]

print(f"\n⏱️  Training time: {neural_tree_time:.2f} seconds")
print("\n📊 NEURAL RLT TREE PERFORMANCE:")
print(f"  Accuracy:  {accuracy_score(y_test, y_pred_neural_tree):.4f}")
print(f"  Precision: {precision_score(y_test, y_pred_neural_tree):.4f}")
print(f"  Recall:    {recall_score(y_test, y_pred_neural_tree):.4f}")
print(f"  F1-Score:  {f1_score(y_test, y_pred_neural_tree):.4f}")
print(f"  ROC-AUC:   {roc_auc_score(y_test, y_proba_neural_tree):.4f}")


# %%
neural_rlt_forest = NeuralRLTForest(
    n_estimators=10,
    max_features='sqrt',
    hidden_layers=[64, 32, 16],
    dropout_rate=0.3,
    learning_rate=0.001,
    epochs=50,
    batch_size=32,
    bootstrap=True,
    random_state=42
)

X_train_tf = np.asarray(X_train_scaled, dtype=np.float32)
X_test_tf  = np.asarray(X_test_scaled, dtype=np.float32)

neural_rlt_forest.fit(X_train_tf, y_train.to_numpy())
y_pred = neural_rlt_forest.predict(X_test_tf)
y_proba = neural_rlt_forest.predict_proba(X_test_tf)[:, 1]

# %% [markdown]
# # Evaluation

# %%
# ============================
# Comparison: RLT Forests
# ============================
print("=" * 75)
print("🌲 COMPARISON: Traditional RLT Forest vs Neural RLT Forest")
print("=" * 75)

comparison_data = {
    'Model': ['RLT Forest', 'Neural RLT Forest'],
    'Accuracy': [
        accuracy_score(y_test, y_pred),
        accuracy_score(y_test, y_pred_neural_forest)
    ],
    'F1-score': [
        f1_score(y_test, y_pred),
        f1_score(y_test, y_pred_neural_forest)
    ],
    'ROC-AUC': [
        roc_auc_score(y_test, y_proba),
        roc_auc_score(y_test, y_proba_neural_forest)
    ]
}

comparison_df = pd.DataFrame(comparison_data)
display(comparison_df.style
        .format("{:.4f}", subset=['Accuracy', 'F1-score', 'ROC-AUC'])
        .set_caption("Test-set Performance Comparison")
        .set_properties(**{'text-align': 'center'}))


# %%
plt.figure(figsize=(7, 5))

cm_neural_forest = confusion_matrix(y_test, y_pred_neural_forest)
sns.heatmap(cm_neural_forest, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])

plt.title('Neural RLT Forest\nConfusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.show()


# %% [markdown]
# ### 🧠 Neural RLT Forest — Confusion Matrix Interpretation
# 
# The Neural RLT Forest demonstrates **strong and clinically reliable performance** on the test set.
# 
# - **Perfect specificity:** All benign cases are correctly classified (**72 true negatives, 0 false positives**).
# - **High sensitivity:** The model correctly identifies most malignant cases (**38 true positives**), with only **4 missed cases (false negatives)**.
# - The absence of false positives indicates **excellent precision**, avoiding unnecessary alarms.
# - The small number of false negatives suggests good recall, though further threshold tuning could reduce missed malignant cases.
# 
# **Overall**, the Neural RLT Forest achieves a strong balance between accuracy and reliability, making it well-suited for medical diagnosis tasks where precision and interpretability are critical.
# 

# %%
metrics = ['Accuracy', 'F1-score', 'ROC-AUC']
x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))

bars1 = ax.bar(
    x - width/2,
    comparison_df.loc[0, metrics],
    width,
    label='RLT Forest',
    color='#4ECDC4',
    edgecolor='black'
)

bars2 = ax.bar(
    x + width/2,
    comparison_df.loc[1, metrics],
    width,
    label='Neural RLT Forest',
    color='#96CEB4',
    edgecolor='black'
)

# Labels & styling
ax.set_ylim(0.85, 1.0)
ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('Performance Comparison of RLT Forest Variants',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11)
ax.legend(frameon=False)
ax.grid(axis='y', alpha=0.3)

# Annotate bars
def annotate(bars):
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2,
            height + 0.008,
            f"{height:.4f}",
            ha='center',
            va='bottom',
            fontsize=10,
            fontweight='bold'
        )

annotate(bars1)
annotate(bars2)

plt.tight_layout()
plt.show()


# %%
# ROC Curves for all models
plt.figure(figsize=(10, 8))

# Traditional RLT Forest
fpr_rlt_forest, tpr_rlt_forest, _ = roc_curve(y_test, y_proba)
plt.plot(fpr_rlt_forest, tpr_rlt_forest, label=f'RLT Forest (AUC={roc_auc_score(y_test, y_proba):.4f})',
         linewidth=2, linestyle='--', color='#4ECDC4')
# Neural RLT Forest
fpr_neural_forest, tpr_neural_forest, _ = roc_curve(y_test, y_proba_neural_forest)
plt.plot(fpr_neural_forest, tpr_neural_forest, label=f'Neural RLT Forest (AUC={roc_auc_score(y_test, y_proba_neural_forest):.4f})',
         linewidth=2.5, color='#96CEB4')

plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Threshold')
plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
plt.title('ROC Curves: Traditional RLT vs Neural RLT', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# %% [markdown]
# ### 🏆 Model Comparison: Traditional RLT Forest vs Neural RLT Forest
# 
# Both models demonstrate **near-perfect discriminative performance**, as reflected by ROC–AUC values extremely close to 1.
# 
# - **ROC Curves:**  
#   The Traditional RLT Forest achieves a slightly higher AUC (**0.9997**) than the Neural RLT Forest (**0.9993**), indicating marginally superior class separation across thresholds.
# 
# - **Threshold-based Metrics:**  
#   The Traditional RLT Forest also outperforms the Neural variant in both **accuracy (0.9737 vs 0.9649)** and **F1-score (0.9630 vs 0.9500)**, reflecting better overall balance between precision and recall.
# 
# - **Stability and Reliability:**  
#   While the Neural RLT Forest performs strongly, its gains in model flexibility do not translate into improved test-set performance on this dataset.
# 
# ✅ **Final Selection:**  
# **Traditional RLT Forest** is the preferred model, offering **consistently higher accuracy, F1-score, and slightly superior ROC–AUC**, making it the most reliable choice for this classification task.
# 

# %% [markdown]
# # **Deployment**

# %%
from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import matplotlib.pyplot as plt

from rlt_inference import (
    predict_rlt_forest_scores,
    predict_rlt_forest_labels,
    explain_rlt_one,
)

APP_DIR = Path(__file__).parent
MODELS_DIR = APP_DIR / "models"

st.set_page_config(
    page_title="Breast Cancer Prediction (RLT Forest)",
    page_icon="🩺",
    layout="wide",
)

# -----------------------------
# Helpers
# -----------------------------

@st.cache_resource(show_spinner=False)
def load_artifacts() -> Tuple[List[Dict[str, Any]], Any, List[str], Optional[pd.DataFrame]]:
    rltf_path = MODELS_DIR / "RLTF.pkl"
    scaler_path = MODELS_DIR / "scaler.pkl"
    fn_path = MODELS_DIR / "feature_names.json"
    bg_path_parquet = MODELS_DIR / "background_scaled.parquet"
    bg_path_csv = MODELS_DIR / "background_scaled.csv"

    if not (rltf_path.exists() and scaler_path.exists() and fn_path.exists()):
        raise FileNotFoundError(
            "Missing model artifacts. Expected: models/RLTF.pkl, models/scaler.pkl, models/feature_names.json"
        )

    forest = joblib.load(rltf_path)
    scaler = joblib.load(scaler_path)
    feature_names = json.loads(fn_path.read_text(encoding="utf-8"))

    background = None
    if bg_path_parquet.exists():
        background = pd.read_parquet(bg_path_parquet)
    elif bg_path_csv.exists():
        background = pd.read_csv(bg_path_csv)

    # Ensure correct columns if background exists
    if background is not None:
        missing = [c for c in feature_names if c not in background.columns]
        if missing:
            background = None

    return forest, scaler, feature_names, background


def group_features(feature_names: List[str]) -> Dict[str, List[str]]:
    groups = {"Mean": [], "SE": [], "Worst": [], "Other": []}
    for f in feature_names:
        if f.endswith("_mean"):
            groups["Mean"].append(f)
        elif f.endswith("_se"):
            groups["SE"].append(f)
        elif f.endswith("_worst"):
            groups["Worst"].append(f)
        else:
            groups["Other"].append(f)
    return groups


def build_single_input_form(feature_names: List[str], defaults: Optional[pd.Series] = None) -> pd.DataFrame:
    groups = group_features(feature_names)

    with st.form("single_predict_form", border=True):
        st.subheader("Input features")

        for gname, feats in groups.items():
            if not feats:
                continue

            with st.expander(f"{gname} features ({len(feats)})", expanded=(gname == "Mean")):
                # 3 columns for a compact layout
                cols = st.columns(3)
                values: Dict[str, float] = {}
                for i, f in enumerate(feats):
                    with cols[i % 3]:
                        default_val = float(defaults[f]) if defaults is not None and f in defaults else 0.0
                        values[f] = st.number_input(
                            label=f,
                            value=default_val,
                            format="%.6f",
                            key=f"inp_{f}",
                        )

        submitted = st.form_submit_button("Predict", use_container_width=True)
        if not submitted:
            return pd.DataFrame(columns=feature_names)

    return pd.DataFrame([{f: float(st.session_state.get(f"inp_{f}", 0.0)) for f in feature_names}], columns=feature_names)


def scale_inputs(df: pd.DataFrame, scaler: Any, feature_names: List[str]) -> pd.DataFrame:
    X = df[feature_names].astype(float)
    Xs = scaler.transform(X)
    return pd.DataFrame(Xs, columns=feature_names)


def pretty_label(y: int) -> str:
    return "Malignant" if int(y) == 1 else "Benign"


def safe_download_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# -----------------------------
# UI
# -----------------------------

st.title("🩺 Breast Cancer Prediction — RLT Forest")
st.caption("For learning/demonstration. Not medical advice.")

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
BG_PATH = MODELS_DIR / "background_scaled.parquet"

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold", 0.0, 1.0, 0.5, 0.01)
    show_explain = st.toggle("Show explainability (if background is available)", value=True)

    st.divider()
    st.markdown("**Artifacts expected (relative to app.py):**")
    st.code(
        "models/RLTF.pkl\n"
        "models/scaler.pkl\n"
        "models/feature_names.json\n"
        "(Optional) models/background_scaled.parquet",
        language="text",
    )

    st.markdown("**Resolved paths:**")
    st.code(str(MODELS_DIR), language="text")
    st.code(str(BG_PATH), language="text")

    if BG_PATH.exists():
        st.success("✅ Found background_scaled.parquet")
    else:
        st.warning("⚠️ background_scaled.parquet NOT found at the resolved path above.")
        st.caption("Fix: put the file in the app's models/ folder (same folder as app.py).")

tab1 , tab3 = st.tabs(["🔮 Single prediction", "🧠 Explainability"])
try:
    forest, scaler, feature_names, background_scaled = load_artifacts()
except Exception as e:
    st.error(str(e))
    st.stop()

# ---- Single prediction
with tab1:
    st.write("Fill the form, or upload a single-row CSV to auto-fill values.")
    colA, colB = st.columns([1, 1])

    defaults = None
    with colA:
        upload_one = st.file_uploader("Optional: upload a CSV with 1 row", type=["csv"], key="one_csv")
        if upload_one is not None:
            try:
                df_up = pd.read_csv(upload_one)
                if len(df_up) >= 1:
                    defaults = df_up.iloc[0]
                    st.success("Loaded 1 row for defaults.")
            except Exception as ex:
                st.warning(f"Could not read CSV: {ex}")

    with colB:
        if st.button("Reset all inputs to 0", use_container_width=True):
            for f in feature_names:
                st.session_state[f"inp_{f}"] = 0.0

    df_input = build_single_input_form(feature_names, defaults=defaults)

    if not df_input.empty:
        Xs = scale_inputs(df_input, scaler, feature_names)
        scores = predict_rlt_forest_scores(forest, Xs)
        yhat = int(predict_rlt_forest_labels(scores, threshold=threshold)[0])
        score = float(scores[0])

        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction", pretty_label(yhat))
        m2.metric("Score (0–1)", f"{score:.3f}")
        m3.metric("Threshold", f"{threshold:.2f}")

        st.progress(min(max(score, 0.0), 1.0))

        st.subheader("Inputs (raw)")
        st.dataframe(df_input, use_container_width=True)

        st.subheader("Outputs")
        out_df = pd.DataFrame([{"score": score, "label": yhat, "class": pretty_label(yhat)}])
        st.dataframe(out_df, use_container_width=True)
        st.download_button("Download prediction as CSV", data=safe_download_csv(out_df), file_name="prediction.csv")

        st.session_state["last_single_scaled"] = Xs
        st.session_state["last_single_raw"] = df_input


    st.write("Upload a CSV with columns matching the feature names. You can include extra columns; they will be ignored.")
    upl = st.file_uploader("Upload CSV", type=["csv"], key="batch_csv")

    if upl is not None:
        df = pd.read_csv(upl)
        missing = [c for c in feature_names if c not in df.columns]
        if missing:
            st.error(f"Missing required columns: {missing[:8]}{' …' if len(missing)>8 else ''}")
        else:
            X = df[feature_names].astype(float)
            Xs = pd.DataFrame(scaler.transform(X), columns=feature_names)

            scores = predict_rlt_forest_scores(forest, Xs)
            labels = predict_rlt_forest_labels(scores, threshold=threshold)

            res = df.copy()
            res["rlt_score"] = scores
            res["rlt_label"] = labels
            res["rlt_class"] = [pretty_label(v) for v in labels]

            st.success(f"Scored {len(res)} rows.")
            st.dataframe(res.head(50), use_container_width=True)

            st.download_button(
                "Download scored CSV",
                data=safe_download_csv(res),
                file_name="scored_predictions.csv",
                use_container_width=True,
            )

# ---- Explainability
with tab3:
    st.write("Explanation = *local feature push* × *gain weight* (based on path split gains).")
    if not show_explain:
        st.info("Explainability is turned off in the sidebar.")
    else:
        if "last_single_scaled" not in st.session_state:
            st.info("Run a single prediction first to enable explanation.")
        else:
            if background_scaled is None:
                st.warning("No background data found. Add models/background_scaled.parquet (scaled training rows) to enable meaningful explanations.")
            Xs = st.session_state["last_single_scaled"]

            base, expl = explain_rlt_one(
                forest=forest,
                X_row_df=Xs,
                X_background_df=background_scaled,
                feature_names=feature_names,
                task="classification",
                top_k=15,
                n_bg=200,
                random_state=42,
            )

            st.subheader(f"Top drivers (score={base:.3f})")
            st.dataframe(expl, use_container_width=True)

            # simple bar plot
            fig = plt.figure()
            plt.barh(expl["feature"][::-1], expl["weighted_impact"][::-1])
            plt.xlabel("Weighted impact")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)



# %%



