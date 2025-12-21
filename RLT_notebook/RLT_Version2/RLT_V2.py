# %% [markdown]
# # Business Understanding

# %% [markdown]
# ### 1. Context and Motivation
# Modern machine learning applications frequently involve high-dimensional datasets where the relationship between input variables and the target variable is complex, sparse, and potentially non-linear. While tree-based ensemble methods such as Random Forests are widely used due to their flexibility, they rely on greedy split-selection strategies that prioritize short-term gains. This limitation can lead to poor performance in scenarios involving weak marginal effects, strong feature interactions, or correlated variables.
# 
# This project investigates **Reinforcement Learning Trees (RLT)** as an alternative tree-based framework that incorporates reinforcement learning principles to optimize long-term predictive performance. The study is structured around both **synthetic simulation scenarios** and **real-world benchmark datasets**, ensuring that conclusions are both theoretically grounded and empirically relevant. 

# %% [markdown]
# ### 2. Business Objectives
# 
# The primary business objective of this project is to evaluate whether **Reinforcement Learning Trees (RLT)** can provide **robust and consistent performance improvements** over traditional machine learning models across a wide range of data-generating processes.
# 

# %% [markdown]
# ### 3. Business Success Criteria
# The project is considered successful if Reinforcement Learning Trees:
# - Outperform traditional tree-based methods in non-linear and sparse scenarios
# - Remain competitive with linear models in linear settings
# - Demonstrate stability across diverse real-world datasets
# - Provide empirical support for their theoretical advantages

# %% [markdown]
# ### 4 Business Success Criteria
# The project is considered successful if Reinforcement Learning Trees:
# - Outperform traditional tree-based methods in non-linear and sparse scenarios
# - Remain competitive with linear models in linear settings
# - Demonstrate stability across diverse real-world datasets
# - Provide empirical support for their theoretical advantages

# %% [markdown]
# # Data Understanding

# %% [markdown]
# 
# This section provides an overview of the 10 datasets used in the study. For each dataset, we summarize its type, size, features, target variable, and any notable characteristics.
# 
# ---
# 
# #### HCV (Hepatitis C Virus Dataset)
# - **Type:** Classification  
# - **Number of instances:** ~1,685  
# - **Features:** Demographic, clinical, and laboratory attributes  
# - **Target:** Disease progression stage (categorical)  
# - **Notes:** Contains missing values; class imbalance may be present.
# 
# ---
# 
# #### Sonar
# - **Type:** Classification  
# - **Number of instances:** 208  
# - **Features:** 60 numeric attributes representing sonar signals  
# - **Target:** Rock vs. Mine (binary)  
# - **Notes:** High-dimensional relative to dataset size; all features numeric.
# 
# ---
# 
# #### WDBC (Wisconsin Diagnostic Breast Cancer)
# - **Type:** Classification  
# - **Number of instances:** 569  
# - **Features:** 30 numeric features from digitized images of breast masses  
# - **Target:** Malignant or Benign  
# - **Notes:** Well-known medical dataset; numeric features standardized.
# 
# ---
# 
# #### Concrete Compressive Strength
# - **Type:** Regression  
# - **Number of instances:** 1,030  
# - **Features:** 8 numeric features (cement, water, additives, age, etc.)  
# - **Target:** Compressive strength of concrete  
# - **Notes:** Continuous target; nonlinear relationships expected.
# 
# ---
# 
# #### SMS Spam Collection
# - **Type:** Classification (Text)  
# - **Number of instances:** 5,574  
# - **Features:** Raw SMS text messages  
# - **Target:** Spam or Ham  
# - **Notes:** Requires text preprocessing (tokenization, vectorization); unbalanced classes.
# 
# ---
# 
# #### Car Evaluation
# - **Type:** Classification  
# - **Number of instances:** 1,728  
# - **Features:** 6 categorical features (buying, maintenance, doors, persons, lug_boot, safety)  
# - **Target:** Car acceptability (unacc, acc, good, vgood)  
# - **Notes:** Nominal categorical features; small dataset.
# 
# ---
# 
# #### Auto MPG
# - **Type:** Regression  
# - **Number of instances:** 398  
# - **Features:** 7 numeric and categorical features (cylinders, displacement, horsepower, weight, acceleration, model year, origin)  
# - **Target:** Miles per gallon (MPG)  
# - **Notes:** Contains missing values for horsepower; mix of numeric and categorical features.
# 
# ---
# 
# #### Crime Dataset
# - **Type:** Regression / Classification (depending on usage)  
# - **Number of instances:** 2,000+ (depending on source)  
# - **Features:** Socioeconomic and demographic variables  
# - **Target:** Crime rate or category  
# - **Notes:** Potential for multicollinearity; mixed data types.
# 
# ---
# 
# #### Energy Cooling Load
# - **Type:** Regression  
# - **Number of instances:** 768  
# - **Features:** 8 numeric attributes related to building design (orientation, glazing area, etc.)  
# - **Target:** Cooling load (continuous)  
# - **Notes:** Features correlated; target is continuous.
# 
# ---
# 
# #### Energy Heating Load
# - **Type:** Regression  
# - **Number of instances:** 768  
# - **Features:** 8 numeric attributes related to building design  
# - **Target:** Heating load (continuous)  
# - **Notes:** Same structure as Cooling Load dataset; correlated features.
# 
# ---
# 
# **Summary:**  
# The datasets include a mix of **classification and regression problems**, numeric and categorical features, text data, and varying sizes. This diversity allows robust evaluation of **Reinforcement Learning Trees (RLT)** under different data characteristics.
# 

# %% [markdown]
# # Data Preparation

# %% [markdown]
# ## Imports

# %%
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import (
    f_classif,
    mutual_info_classif,
    SelectKBest,
    VarianceThreshold,
    RFECV,
    chi2,
    f_regression,
    mutual_info_regression
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.feature_selection import VarianceThreshold


from sklearn.datasets import load_breast_cancer
from sklearn.inspection import permutation_importance

from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter

from sklearn.impute import SimpleImputer

# %% [markdown]
# ## HCV
# OUTPUT: X_HCV **__________** y_HCV

# %%
path = "datasets_raw/hcv+data/hcvdat0.csv"

df = pd.read_csv(path)

print("Shape:", df.shape)
df.head()

# %%
df = pd.read_csv(path, na_values=["?"])
df = df.drop(columns=["Unnamed: 0"])

# %%
df.info()

# %%
TARGET_COL = "Category"   # change if your target column has another name

feature_cols = [c for c in df.columns if c != TARGET_COL]

# %%
y_raw = df[TARGET_COL]
print(y_raw.value_counts(dropna=False))
sns.countplot(x=y_raw)
plt.title("Target distribution (Category)")
plt.xticks(rotation=45)
plt.show()

# %%
num_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()

print("Numerical:", num_cols)
print("Categorical:", cat_cols)

# %%
missing_counts = df.isna().sum()
missing_ratio = df.isna().mean()

missing_table = pd.DataFrame({
    "missing_count": missing_counts,
    "missing_ratio": missing_ratio
}).sort_values("missing_ratio", ascending=False)

missing_table

# %%
plt.figure(figsize=(10,4))
sns.heatmap(df.isna(), cbar=False)
plt.title("Missing values heatmap")
plt.show()

# %%
# Numerical
df[num_cols].describe().T

# Categorical
for col in cat_cols:
    print(f"\n--- {col} ---")
    print(df[col].value_counts(dropna=False))

# %%
le_y = LabelEncoder()
y = le_y.fit_transform(y_raw)   # y is numeric now
print("Classes:", le_y.classes_)

# %%
df_proc = df.copy()

# 1) Impute numeric with median
for col in num_cols:
    median = df_proc[col].median()
    df_proc[col] = df_proc[col].fillna(median)

# 2) Impute categorical with most frequent & label encode
cat_encoders = {}
for col in cat_cols:
    mode = df_proc[col].mode(dropna=True)
    if len(mode) > 0:
        mode_val = mode.iloc[0]
        df_proc[col] = df_proc[col].fillna(mode_val)
    else:
        df_proc[col] = df_proc[col].fillna("Missing")

    le = LabelEncoder()
    df_proc[col] = le.fit_transform(df_proc[col].astype(str))
    cat_encoders[col] = le

# %%
X = df_proc[feature_cols].copy()
X.head()

# %%
vt = VarianceThreshold(threshold=0.0)
vt.fit(X)

constant_cols = [c for c, keep in zip(X.columns, vt.get_support()) if not keep]
print("Constant columns:", constant_cols)

X_fs = X.drop(columns=constant_cols)
print("Shape after dropping constants:", X_fs.shape)

# %%
K = min(15, X_fs.shape[1])  # top 15 for inspection

selector_f = SelectKBest(score_func=f_classif, k=K)
selector_f.fit(X_fs, y)

f_scores = selector_f.scores_

f_df = pd.DataFrame({
    "feature": X_fs.columns,
    "f_score": f_scores
}).sort_values("f_score", ascending=False)

print("Top ANOVA features:")
f_df.head(20)

# %%
mi_scores = mutual_info_classif(X_fs, y, random_state=42)

mi_df = pd.DataFrame({
    "feature": X_fs.columns,
    "mutual_info": mi_scores
}).sort_values("mutual_info", ascending=False)

print("Top MI features:")
mi_df.head(20)

# %%
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_fs, y)

fi_df = pd.DataFrame({
    "feature": X_fs.columns,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

fi_df.head(20)

# %%
plt.figure(figsize=(8,5))
sns.barplot(x="importance", y="feature", data=fi_df.head(15))
plt.title("Top Feature Importances (RandomForest)")
plt.tight_layout()
plt.show()

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rfecv = RFECV(
    estimator=rf,
    step=1,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

rfecv.fit(X_fs, y)

print("Optimal number of features:", rfecv.n_features_)

# %%
rfecv_support = pd.DataFrame({
    "feature": X_fs.columns,
    "selected": rfecv.support_,
    "ranking": rfecv.ranking_
}).sort_values("ranking", ascending=True)

selected_rfecv = rfecv_support[rfecv_support["selected"]]["feature"].tolist()
selected_rfecv

# %%
scores = rfecv.cv_results_["mean_test_score"]

plt.figure(figsize=(6,4))
plt.plot(range(1, len(scores)+1), scores, marker="o")
plt.xlabel("Number of features")
plt.ylabel("CV Accuracy")
plt.title("RFECV Performance vs Number of Features")
plt.grid(True)
plt.show()

# %%

y_HCV = y

import pandas as pd
from sklearn.model_selection import train_test_split

# X_fs: feature dataframe
# y: target labels (Series or array)

X_train, X_test, y_train, y_test = train_test_split(
    X_fs,
    y_HCV,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Export to CSV
X_train.to_csv("X_train_data.csv", index=False)
X_test.to_csv("X_test_data.csv", index=False)

pd.DataFrame(y_train, columns=["label"]).to_csv("y_train_data.csv", index=False)
pd.DataFrame(y_test, columns=["label"]).to_csv("y_test_data.csv", index=False)

print("✓ Stratified 80/20 splits exported successfully")



print (X_fs.shape)
print (y_HCV.shape)



# %% [markdown]
# ## Breast Cancer
# OUTPUT: X_BC **__________** y_BC

# %%
data = load_breast_cancer(as_frame=True)
df = data.frame.copy()   # all features + target
df.head()

# %%
TARGET_COL = "target"

# Map 0/1 to malignant/benign (0 = malignant, 1 = benign in this dataset)
df[TARGET_COL] = df[TARGET_COL].map({0: "malignant", 1: "benign"})
df[TARGET_COL].value_counts()

# %%
print("Shape:", df.shape)
display(df.head())
df.info()

# %%
feature_cols = [c for c in df.columns if c != TARGET_COL]

num_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df[feature_cols].select_dtypes(include=["object", "category", "bool"]).columns.tolist()
dt_cols  = df[feature_cols].select_dtypes(include=["datetime64[ns]"]).columns.tolist()

print("Numerical:", num_cols)
print("Categorical:", cat_cols)
print("Datetime:", dt_cols)

var_type_summary = pd.DataFrame({
    "feature": feature_cols,
    "dtype": [df[c].dtype for c in feature_cols],
    "is_numeric": [c in num_cols for c in feature_cols],
    "is_categorical": [c in cat_cols for c in feature_cols],
    "is_datetime": [c in dt_cols for c in feature_cols]
})
display(var_type_summary)


# %%
# Numerical
display(df[num_cols].describe().T)

# Target distribution
y = df[TARGET_COL]
print("Target distribution:")
print(y.value_counts(normalize=True))

sns.countplot(x=y)
plt.title("Target Distribution (malignant vs benign)")
plt.show()

# %%
missing_counts = df.isna().sum()
missing_ratio = df.isna().mean()

missing_table = pd.DataFrame({
    "missing_count": missing_counts,
    "missing_ratio": missing_ratio
}).sort_values("missing_ratio", ascending=False)

display(missing_table)

plt.figure(figsize=(8, 3))
sns.heatmap(df.isna(), cbar=False)
plt.title("Missing Values Heatmap")
plt.show()

# %%
def iqr_outlier_mask(series, factor=1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return (series < lower) | (series > upper)

outlier_summary = []
for col in num_cols:
    s = df[col].dropna()
    mask = iqr_outlier_mask(s)
    outlier_ratio = mask.mean()
    outlier_summary.append((col, outlier_ratio))

outlier_df = pd.DataFrame(outlier_summary, columns=["feature", "outlier_ratio"])\
                .sort_values("outlier_ratio", ascending=False)
display(outlier_df)

# %%
for col in outlier_df["feature"][:5]:  # first 5
    plt.figure(figsize=(4, 4))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.show()

# %%
corr = df[num_cols].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr, cmap="coolwarm", center=0)
plt.title("Correlation Matrix (Numerical Features)")
plt.show()

# %%
quality_rows = []

for col in feature_cols:
    miss_ratio = df[col].isna().mean()
    s = df[col].dropna()
    outlier_ratio = iqr_outlier_mask(s).mean()
    quality_rows.append({
        "feature": col,
        "dtype": df[col].dtype,
        "missing_ratio": miss_ratio,
        "outlier_ratio": outlier_ratio
    })

quality_df = pd.DataFrame(quality_rows)
display(quality_df.sort_values("missing_ratio", ascending=False))

# %%
X = df[feature_cols].copy()   # 30 numeric features
y = df[TARGET_COL]            # 'malignant'/'benign'

# Encode target to 0/1 for models
le_y = LabelEncoder()
y_enc = le_y.fit_transform(y)    # malignant/benign -> 0/1
print("Classes:", le_y.classes_)

# %%


# %%
# 1) Drop high-missing columns (not needed here but generic)
HIGH_MISS_THRESH = 0.9
high_missing = quality_df[quality_df["missing_ratio"] > HIGH_MISS_THRESH]["feature"].tolist()
print("High missing columns:", high_missing)

X.drop(columns=high_missing, inplace=True)
num_cols = [c for c in num_cols if c not in high_missing]

# 2) Drop constant columns (variance == 0)
vt = VarianceThreshold(threshold=0.0)
vt.fit(X)

constant_cols = [c for c, keep in zip(X.columns, vt.get_support()) if not keep]
print("Constant columns:", constant_cols)

X.drop(columns=constant_cols, inplace=True)
num_cols = [c for c in num_cols if c not in constant_cols]

print("Shape after cleaning:", X.shape)

# %%
print(X.isna().sum())
print (X.shape)
print (y.shape)


# %%
import pandas as pd
from sklearn.model_selection import train_test_split

# X_fs: feature dataframe
# y: target labels (Series or array)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Export to CSV
X_train.to_csv("wdbc/X_train_data.csv", index=False)
X_test.to_csv("wdbc/X_test_data.csv", index=False)

pd.DataFrame(y_train, columns=["label"]).to_csv("wdbc/y_train_data.csv", index=False)
pd.DataFrame(y_test, columns=["label"]).to_csv("wdbc/y_test_data.csv", index=False)

print("✓ Stratified 80/20 splits exported successfully")




# %%
K = min(20, X.shape[1])  # we’ll select top 20 for inspection

selector_anova = SelectKBest(score_func=f_classif, k=K)
selector_anova.fit(X, y_enc)

anova_scores = pd.DataFrame({
    "feature": X.columns,
    "score": selector_anova.scores_
}).sort_values("score", ascending=False)

print("Top ANOVA features:")
display(anova_scores.head(20))

# %%
mi_scores = mutual_info_classif(X, y_enc, discrete_features=False, random_state=42)

mi_df = pd.DataFrame({
    "feature": X.columns,
    "mi": mi_scores
}).sort_values("mi", ascending=False)

print("Top Mutual Information features:")
display(mi_df.head(20))

# %%
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)
rf.fit(X, y_enc)

importances = rf.feature_importances_

fi_df = pd.DataFrame({
    "feature": X.columns,
    "importance": importances
}).sort_values("importance", ascending=False)

print("RandomForest feature importance (top 20):")
display(fi_df.head(20))

plt.figure(figsize=(8, 6))
sns.barplot(x="importance", y="feature", data=fi_df.head(20))
plt.title("Top 20 Feature Importances (RandomForest)")
plt.tight_layout()
plt.show()

# %%
perm = permutation_importance(
    rf, X, y_enc,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

perm_df = pd.DataFrame({
    "feature": X.columns,
    "perm_importance_mean": perm.importances_mean,
    "perm_importance_std": perm.importances_std
}).sort_values("perm_importance_mean", ascending=False)

print("Permutation importance (top 20):")
display(perm_df.head(20))

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rfecv = RFECV(
    estimator=rf,
    step=1,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

rfecv.fit(X, y_enc)

print("Optimal number of features:", rfecv.n_features_)

rfecv_support = pd.DataFrame({
    "feature": X.columns,
    "selected": rfecv.support_,
    "ranking": rfecv.ranking_
}).sort_values("ranking", ascending=True)

print("RFECV selected features:")
display(rfecv_support[rfecv_support["selected"] == True])


# %%
scores = rfecv.cv_results_["mean_test_score"]
stds = rfecv.cv_results_["std_test_score"]

plt.figure(figsize=(6, 4))

plt.plot(range(1, len(scores)+1), scores, marker="o")
plt.fill_between(
    range(1, len(scores)+1),
    scores - stds,
    scores + stds,
    alpha=0.2
)

plt.xlabel("Number of features selected")
plt.ylabel("CV Accuracy")
plt.title("RFECV Performance vs Number of Features")
plt.grid(True)
plt.show()

# %%
corr_matrix = X.corr().abs()

upper = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

correlated_features = [
    column for column in upper.columns
    if any(upper[column] > 0.95)  # very strong correlation
]

print("Highly correlated features (candidate to drop):")
print(correlated_features)

# %%
TOP_N = 15

top_important = fi_df.head(TOP_N)["feature"].tolist()
selected_rfecv = rfecv_support[rfecv_support["selected"] == True]["feature"].tolist()

# Union or intersection depending on how strict you want to be.
# Union:
final_features = list(set(top_important) | set(selected_rfecv))

print("Final selected features:")
print(final_features)

X_BC_final = X[final_features].copy()
y_BC = y_enc.copy()
print("X_BC_final shape:", X_BC_final.shape)

# %% [markdown]
# ## Sms Spam Collection
# OUTPUT: X_SMS **__________** y_SMS

# %%
df = pd.read_csv(
    "datasets_raw/sms+spam+collection/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "text"]
)

df.head()

# %%
print("Shape:", df.shape)
df.info()
df.head()

# %%
df["label"].value_counts(normalize=True)

sns.countplot(x=df["label"])
plt.title("Class Distribution (ham vs spam)")
plt.show()

# %%
df.isna().sum()

# %%
df["text_len"] = df["text"].apply(len)
df["word_count"] = df["text"].apply(lambda x: len(x.split()))

df[["text_len", "word_count"]].describe()

# %%
sns.boxplot(x="label", y="text_len", data=df)
plt.title("Text Length by Label")
plt.show()

sns.boxplot(x="label", y="word_count", data=df)
plt.title("Word Count by Label")
plt.show()

# %%
all_words = " ".join(df["text"]).lower().split()
Counter(all_words).most_common(20)

# %%
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000,   # limit vocabulary
    ngram_range=(1,2)    # include bigrams → very useful for spam
)

X_tfidf = tfidf.fit_transform(df["text"])
y = df["label"]

print("TF-IDF shape:", X_tfidf.shape)

# %%
le_y = LabelEncoder()
y_enc = le_y.fit_transform(y)

# %%
K = 50  # select top 50 most informative words/bigrams

chi_selector = SelectKBest(chi2, k=K)
chi_selector.fit(X_tfidf, y_enc)

chi_scores = chi_selector.scores_
chi_features = np.array(tfidf.get_feature_names_out())

chi_df = pd.DataFrame({
    "feature": chi_features,
    "chi2_score": chi_scores
}).sort_values("chi2_score", ascending=False)

chi_df.head(20)

# %%
mi_selector = SelectKBest(mutual_info_classif, k=K)
mi_selector.fit(X_tfidf, y_enc)

mi_scores = mi_selector.scores_

mi_df = pd.DataFrame({
    "feature": chi_features,
    "mutual_info": mi_scores
}).sort_values("mutual_info", ascending=False)

mi_df.head(20)

# %%
X_small = X_tfidf[:, :300].toarray()  # take first 300 features
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_small, y_enc)

rf_importances = rf.feature_importances_

rf_df = pd.DataFrame({
    "feature": chi_features[:300],
    "importance": rf_importances
}).sort_values("importance", ascending=False)

rf_df.head(20)

# %%
top_chi = chi_df.head(50)["feature"].tolist()
top_mi = mi_df.head(50)["feature"].tolist()

final_tokens = list(set(top_chi + top_mi))
len(final_tokens), final_tokens[:10]

# %%
tfidf_final = TfidfVectorizer(
    vocabulary=final_tokens,
    stop_words="english",
    ngram_range=(1,2)
)

X_SMS_final = tfidf_final.fit_transform(df["text"])
y_SMS = y_enc.copy()
print("Final X_SMS shape:", X_SMS_final.shape)

# %% [markdown]
# 

# %% [markdown]
# ## Car Evaluation
# OUTPUT: X_Car **__________** y_Car

# %%
columns = [
    "buying", 
    "maint", 
    "doors", 
    "persons", 
    "lug_boot", 
    "safety",
    "class"
]

df = pd.read_csv("datasets_raw/car+evaluation/car.data", header=None, names=columns)

df.head()

# %%
print("Shape:", df.shape)
display(df.head())
df.info()

# %%
feature_cols = df.columns.drop("class").tolist()

cat_cols = feature_cols
num_cols = []
dt_cols = []

pd.DataFrame({
    "feature": feature_cols,
    "dtype": df[feature_cols].dtypes,
    "unique_values": [df[c].nunique() for c in feature_cols]
})

# %%
for col in cat_cols:
    print(f"\n--- {col} ---")
    print(df[col].value_counts())

# %%
df["class"].value_counts(normalize=True)

sns.countplot(x=df["class"])
plt.title("Class Distribution")
plt.show()

# %%
missing = df.isna().sum()
missing

# %%
cardinality = pd.DataFrame({
    "feature": cat_cols,
    "unique_values": [df[c].nunique() for c in cat_cols]
})
display(cardinality)

# %%
df_encoded = df.copy()
le = LabelEncoder()

for col in df_encoded.columns:
    df_encoded[col] = le.fit_transform(df_encoded[col])

# %%
X_cat = df_encoded[cat_cols]
y_cat = df_encoded["class"]

chi_selector = SelectKBest(chi2, k="all")
chi_selector.fit(X_cat, y_cat)

chi_scores = pd.DataFrame({
    "feature": cat_cols,
    "chi2_score": chi_selector.scores_
}).sort_values("chi2_score", ascending=False)

chi_scores

# %%
mi_scores = mutual_info_classif(X_cat, y_cat, discrete_features=True)

mi_df = pd.DataFrame({
    "feature": cat_cols,
    "mutual_info": mi_scores
}).sort_values("mutual_info", ascending=False)

mi_df

# %%
X = df[cat_cols].copy()
y = df["class"]

# Encode X
X_encoded = X.copy()
label_encoders = {}

for col in X.columns:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Encode y
le_y = LabelEncoder()
y_encoded = le_y.fit_transform(y)

# %%
vt = VarianceThreshold(threshold=0.0)  # detect constant features
vt.fit(X_encoded)

constant_cols = [c for c, keep in zip(X_encoded.columns, vt.get_support()) if not keep]
constant_cols

# %%
rf = RandomForestClassifier(
    n_estimators=300, 
    random_state=42, 
    n_jobs=-1
)
rf.fit(X_encoded, y_encoded)

fi_df = pd.DataFrame({
    "feature": X_encoded.columns,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

fi_df

# %%
perm = permutation_importance(
    rf, 
    X_encoded, 
    y_encoded,
    n_repeats=10, 
    random_state=42,
    n_jobs=-1
)

perm_df = pd.DataFrame({
    "feature": X_encoded.columns,
    "perm_importance_mean": perm.importances_mean,
    "perm_importance_std": perm.importances_std
}).sort_values("perm_importance_mean", ascending=False)

perm_df

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rfecv = RFECV(
    estimator=rf,
    step=1,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

rfecv.fit(X_encoded, y_encoded)

# %%
rfecv.n_features_

# %%
rfecv_features = [
    f for f, keep in zip(X_encoded.columns, rfecv.support_) if keep
]
rfecv_features

# %%
scores = rfecv.cv_results_["mean_test_score"]

plt.figure(figsize=(6,4))
plt.plot(range(1, len(scores)+1), scores, marker="o")
plt.xlabel("Number of features")
plt.ylabel("CV Accuracy")
plt.title("RFECV - Accuracy vs Number of Features")
plt.grid(True)
plt.show()

# %%
# Let's combine: top 4 features by RF importance + RFECV selection
top_features = fi_df.head(4)["feature"].tolist()

final_features = list(set(top_features) | set(rfecv_features))
final_features

# %%
X_Car = X_encoded[final_features]
y_Car = y_encoded

print("Final shape:", X_Car.shape)

# %% [markdown]
# ## Communities And Crime
# OUTPUT: X_CAC **__________** y_CAC

# %%
names_path = "datasets_raw/communities+and+crime/communities.names"

with open(names_path, "r") as f:
    lines = f.readlines()

# lines that define attributes
attr_lines = [l for l in lines if l.lower().startswith("@attribute")]

colnames = []
for line in attr_lines:
    parts = line.strip().split()
    if len(parts) >= 2:
        colnames.append(parts[1])

len(colnames), colnames[:10]

# %%
data_path = "datasets_raw/communities+and+crime/communities.data"

df = pd.read_csv(
    data_path,
    header=None,
    names=colnames,
    na_values="?"
)

df.head()

# %%
print("Shape:", df.shape)
df.info()

# %%
TARGET_COL = "ViolentCrimesPerPop"

id_cols = ["state", "county", "community", "communityname", "fold"]
id_cols = [c for c in id_cols if c in df.columns]

feature_cols = [c for c in df.columns if c not in id_cols + [TARGET_COL]]

print("ID cols:", id_cols)
print("Features:", len(feature_cols))

# %%
y = df[TARGET_COL]

y.describe()
sns.histplot(y, bins=40, kde=True)
plt.title("Distribution of ViolentCrimesPerPop")
plt.show()

# %%
missing_counts = df[feature_cols + [TARGET_COL]].isna().sum()
missing_ratio = df[feature_cols + [TARGET_COL]].isna().mean()

missing_table = pd.DataFrame({
    "missing_count": missing_counts,
    "missing_ratio": missing_ratio
}).sort_values("missing_ratio", ascending=False)

missing_table.head(20)

# %%
plt.figure(figsize=(10,4))
sns.heatmap(df[feature_cols + [TARGET_COL]].isna(), cbar=False)
plt.title("Missing Values Heatmap")
plt.show()

# %%
df[feature_cols].describe().T.head(15)

# %%
corr_with_target = df[feature_cols + [TARGET_COL]].corr()[TARGET_COL] \
                     .drop(TARGET_COL) \
                     .sort_values(ascending=False)

corr_with_target.head(20), corr_with_target.tail(20)

# %%
plt.figure(figsize=(6,10))
sns.barplot(
    x=corr_with_target.values,
    y=corr_with_target.index
)
plt.title("Correlation of Features with ViolentCrimesPerPop")
plt.tight_layout()
plt.show()

# %%
MISS_THRESH = 0.5
high_miss = missing_table[missing_table["missing_ratio"] > MISS_THRESH].index.tolist()
print("High-missing columns:", high_miss)

feature_cols_clean = [c for c in feature_cols if c not in high_miss]
len(feature_cols), len(feature_cols_clean)

# %%
X = df[feature_cols_clean].copy()
y = df[TARGET_COL]

imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

# put back to DataFrame for convenience
X_imputed = pd.DataFrame(X_imputed, columns=feature_cols_clean)

# %%
vt = VarianceThreshold(threshold=0.0)
vt.fit(X_imputed)

constant_cols = [c for c, keep in zip(X_imputed.columns, vt.get_support()) if not keep]
constant_cols

# %%
X_fs = X_imputed.drop(columns=constant_cols)
print("Shape after dropping constants:", X_fs.shape)

# %%
K = min(30, X_fs.shape[1])  # top 30 for inspection

selector_f = SelectKBest(score_func=f_regression, k=K)
selector_f.fit(X_fs, y)

f_scores = selector_f.scores_

f_df = pd.DataFrame({
    "feature": X_fs.columns,
    "f_score": f_scores
}).sort_values("f_score", ascending=False)

f_df.head(20)

# %%
mi_scores = mutual_info_regression(X_fs, y, random_state=42)

mi_df = pd.DataFrame({
    "feature": X_fs.columns,
    "mutual_info": mi_scores
}).sort_values("mutual_info", ascending=False)

mi_df.head(20)

# %%
rf = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_fs, y)

fi_df = pd.DataFrame({
    "feature": X_fs.columns,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

fi_df.head(20)

# %%
plt.figure(figsize=(8,6))
sns.barplot(
    x="importance",
    y="feature",
    data=fi_df.head(20)
)
plt.title("Top 20 Feature Importances (RandomForest)")
plt.tight_layout()
plt.show()

# %%
cv = KFold(n_splits=5, shuffle=True, random_state=42)

rfecv = RFECV(
    estimator=rf,
    step=1,
    cv=cv,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

rfecv.fit(X_fs, y)

# %%
rfecv.n_features_

# %%
rfecv_support = pd.DataFrame({
    "feature": X_fs.columns,
    "selected": rfecv.support_,
    "ranking": rfecv.ranking_,
})
selected_rfecv = rfecv_support[rfecv_support["selected"] == True]["feature"].tolist()
selected_rfecv

# %%
scores = rfecv.cv_results_["mean_test_score"]

plt.figure(figsize=(6,4))
plt.plot(range(1, len(scores)+1), scores, marker="o")
plt.xlabel("Number of features")
plt.ylabel("CV score (neg MSE)")
plt.title("RFECV Performance vs Number of Features")
plt.grid(True)
plt.show()

# %%
TOP_N = 20
top_imp = fi_df.head(TOP_N)["feature"].tolist()

final_features = list(set(top_imp) | set(selected_rfecv))
print("Final feature count:", len(final_features))
print(final_features)

# %%
X_CAC = X_fs[final_features].copy()
y_CAC = y
print("X_CAC shape:", X_CAC.shape)

# %% [markdown]
# ## Auto MPG
# OUTPUT: X_MPG **__________** y_MPG

# %%
path = "datasets_raw/auto+mpg/auto-mpg.data"

column_names = [
    "mpg",          # target
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
    "origin",
    "car_name"
]

df = pd.read_csv(
    path,
    delim_whitespace=True,
    names=column_names,
    na_values="?"
)

df.head()

# %%
df.info()

# %%
df.isna().sum()

# %%
sns.histplot(df["mpg"], bins=20, kde=True)
plt.title("MPG Distribution")
plt.show()

# %%
df.describe().T

# %%
df["origin"].value_counts()

# %%
df["car_name"].sample(10)

# %%
df = df.drop(columns=["car_name"])

# %%
num_cols = ["cylinders","displacement","horsepower","weight","acceleration","model_year","origin"]
TARGET_COL = "mpg"

# %%
df["horsepower"] = df["horsepower"].astype(float)
df["horsepower"] = df["horsepower"].fillna(df["horsepower"].median())

# %%
X = df[num_cols]
y = df[TARGET_COL]

# %%
vt = VarianceThreshold(threshold=0.0)
vt.fit(X)

constant_cols = [c for c, keep in zip(X.columns, vt.get_support()) if not keep]
constant_cols

# %%
selector_f = SelectKBest(score_func=f_regression, k='all')
selector_f.fit(X, y)

f_scores = selector_f.scores_

f_df = pd.DataFrame({
    "feature": X.columns,
    "f_score": f_scores
}).sort_values("f_score", ascending=False)

f_df

# %%
mi_scores = mutual_info_regression(X, y, random_state=42)

mi_df = pd.DataFrame({
    "feature": X.columns,
    "mutual_info": mi_scores
}).sort_values("mutual_info", ascending=False)

mi_df

# %%
rf = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)
rf.fit(X, y)

fi_df = pd.DataFrame({
    "feature": X.columns,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

fi_df

# %%
plt.figure(figsize=(7,4))
sns.barplot(x="importance", y="feature", data=fi_df)
plt.title("RandomForest Feature Importances")
plt.tight_layout()
plt.show()

# %%
cv = KFold(n_splits=5, shuffle=True, random_state=42)

rfecv = RFECV(
    estimator=rf,
    step=1,
    cv=cv,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

rfecv.fit(X, y)

print("Optimal number of features:", rfecv.n_features_)


# %%
select_df = pd.DataFrame({
    "feature": X.columns,
    "selected": rfecv.support_,
    "ranking": rfecv.ranking_
}).sort_values("ranking")

selected_features = select_df[select_df["selected"]]["feature"].tolist()
selected_features

# %%
scores = rfecv.cv_results_["mean_test_score"]

plt.figure(figsize=(6,4))
plt.plot(range(1, len(scores)+1), scores, marker="o")
plt.xlabel("Number of features")
plt.ylabel("CV neg-MSE (higher = better)")
plt.title("RFECV Performance vs # Features")
plt.grid(True)
plt.show()

# %%
TOP_N = 5
top_imp = fi_df.head(TOP_N)["feature"].tolist()

final_features = list(set(top_imp) | set(selected_features))
final_features

# %%
X_MPG = X[final_features]
y_MPG = y
X_MPG.head()

# %% [markdown]
# 

# %% [markdown]
# ## Sonar
# OUTPUT: X_Son **__________** y_Son

# %%
path = "datasets_raw/Sonar/sonar.all-data.csv"

df = pd.read_csv(path, header=None)
df.head()

# %%
feature_cols = [f"f{i}" for i in range(60)]
target_col = "label"

df.columns = feature_cols + [target_col]

# %%
df.info()
df.describe().T

# %%
sns.countplot(x=df["label"])
plt.title("Sonar Target Distribution (Rock vs Mine)")
plt.show()

print(df["label"].value_counts())

# %%
plt.figure(figsize=(12,10))
sns.heatmap(df[feature_cols].corr(), cmap="coolwarm", center=0, annot=True, fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()

# %%
le = LabelEncoder()
y = le.fit_transform(df[target_col])  # R=0, M=1
print(le.classes_)

# %%
X = df[feature_cols].copy()

# %%
f_scores, f_p = f_classif(X, y)

f_df = pd.DataFrame({
    "feature": feature_cols,
    "f_score": f_scores
}).sort_values("f_score", ascending=False)

f_df.head(15)

# %%
import pandas as pd
from sklearn.model_selection import train_test_split

# X_fs: feature dataframe
# y: target labels (Series or array)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Export to CSV
X_train.to_csv("sonar/X_train_data.csv", index=False)
X_test.to_csv("sonar/X_test_data.csv", index=False)

pd.DataFrame(y_train, columns=["label"]).to_csv("sonar/y_train_data.csv", index=False)
pd.DataFrame(y_test, columns=["label"]).to_csv("sonar/y_test_data.csv", index=False)

print("✓ Stratified 80/20 splits exported successfully")




# %%
mi = mutual_info_classif(X, y, random_state=42)

mi_df = pd.DataFrame({
    "feature": feature_cols,
    "mutual_info": mi
}).sort_values("mutual_info", ascending=False)

mi_df.head(15)

# %%
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)
rf.fit(X, y)

fi_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

fi_df.head(15)

# %%
plt.figure(figsize=(6,7))
sns.barplot(x="importance", y="feature", data=fi_df.head(20))
plt.title("Top 20 Feature Importances (RandomForest)")
plt.tight_layout()
plt.show()

# %%
K = 30

top_rf = fi_df.head(K)["feature"].tolist()
top_f = f_df.head(K)["feature"].tolist()

final_features = list(set(top_rf) | set(top_f))
print("Final feature count:", len(final_features))
final_features

# %%
X_Son = X[final_features].copy()
y_Son = y

X_Son.shape

# %% [markdown]
# ## Concrete
# OUTPUT: X_Con **__________** y_Con

# %%
path = "datasets_raw/concrete+compressive+strength/Concrete_Data.xls"

df = pd.read_excel(path)
df.head()

# %%
df.info()
df.describe().T

# %%
df.columns = [
    "cement", "blast_furnace_slag", "fly_ash", "water",
    "superplasticizer", "coarse_aggregate", "fine_aggregate",
    "age", "strength"
]

# %%
sns.histplot(df["strength"], kde=True)
plt.title("Distribution of Concrete Strength")
plt.show()

# %%
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# %%
X = df.drop("strength", axis=1)
y = df["strength"]
print (y)

# %%
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# %%
import pandas as pd
from sklearn.model_selection import train_test_split

# X_fs: feature dataframe
# y: target labels (Series or array)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)
print (y_train)

# Export to CSV
X_train.to_csv("concrete/X_train_data.csv", index=False)
X_test.to_csv("concrete/X_test_data.csv", index=False)

y_train.to_csv("concrete/y_train_data.csv", index=False)
y_test.to_csv("concrete/y_test_data.csv", index=False)

print("✓ Stratified 80/20 splits exported successfully")




# %%
f_scores, f_p = f_regression(X_scaled, y)

f_df = pd.DataFrame({
    "feature": X.columns,
    "f_score": f_scores
}).sort_values("f_score", ascending=False)

f_df

# %%
mi_scores = mutual_info_regression(X_scaled, y, random_state=42)

mi_df = pd.DataFrame({
    "feature": X.columns,
    "mutual_info": mi_scores
}).sort_values("mutual_info", ascending=False)

mi_df

# %%
rf = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_scaled, y)

fi_df = pd.DataFrame({
    "feature": X.columns,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

fi_df

# %%
plt.figure(figsize=(6,4))
sns.barplot(x="importance", y="feature", data=fi_df)
plt.title("Feature Importances (RandomForest)")
plt.tight_layout()
plt.show()

# %%
K = 5

top_rf = fi_df.head(K)["feature"].tolist()
top_f  = f_df.head(K)["feature"].tolist()

final_features = list(set(top_rf) | set(top_f))
final_features

# %%
X_Con = X_scaled[final_features]
y_Con = y
print("X_Con shape:", X_Con.shape)

# %% [markdown]
# ## Energy Efficiency
# OUTPUT: X_H_ENE **__________** y_H_ENE **___** AND **___** X_C_ENE **__________** y_C_ENE

# %%
df = pd.read_excel("datasets_raw/energy+efficiency/ENB2012_data.xlsx")
df.head()

# %%
df.columns = [
    "Relative_Compactness", "Surface_Area", "Wall_Area", "Roof_Area",
    "Overall_Height", "Orientation", "Glazing_Area",
    "Glazing_Area_Distribution",
    "Heating_Load", "Cooling_Load"
]

df.head()

# %%
df.info()
df.describe().T

# %%
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), cmap="coolwarm", center=0, annot=True, fmt=".2f")
plt.title("Correlation Heatmap - Energy Efficiency")
plt.show()

# %%
X = df.drop(["Heating_Load", "Cooling_Load"], axis=1)
y1 = df["Heating_Load"]
y2 = df["Cooling_Load"]

# %%
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# %%
f_scores_y1, _ = f_regression(X_scaled, y1)
f_scores_y2, _ = f_regression(X_scaled, y2)

f_df_y1 = pd.DataFrame({"feature": X.columns, "f_score": f_scores_y1}).sort_values("f_score", ascending=False)
f_df_y2 = pd.DataFrame({"feature": X.columns, "f_score": f_scores_y2}).sort_values("f_score", ascending=False)

f_df_y1, f_df_y2


# %%
mi_y1 = mutual_info_regression(X_scaled, y1, random_state=42)
mi_y2 = mutual_info_regression(X_scaled, y2, random_state=42)

mi_df_y1 = pd.DataFrame({"feature": X.columns, "mutual_info": mi_y1}).sort_values("mutual_info", ascending=False)
mi_df_y2 = pd.DataFrame({"feature": X.columns, "mutual_info": mi_y2}).sort_values("mutual_info", ascending=False)

mi_df_y1, mi_df_y2

# %%
rf = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_scaled, y1)
fi_df_y1 = pd.DataFrame({"feature": X.columns, "importance": rf.feature_importances_}).sort_values("importance", ascending=False)

rf.fit(X_scaled, y2)
fi_df_y2 = pd.DataFrame({"feature": X.columns, "importance": rf.feature_importances_}).sort_values("importance", ascending=False)

fi_df_y1, fi_df_y2

# %%
plt.figure(figsize=(6,4))
sns.barplot(x="importance", y="feature", data=fi_df_y1)
plt.title("RF Feature Importance – Heating Load")
plt.show()

plt.figure(figsize=(6,4))
sns.barplot(x="importance", y="feature", data=fi_df_y2)
plt.title("RF Feature Importance – Cooling Load")
plt.show()


# %%
K = 6

top_rf_y1 = fi_df_y1.head(K)["feature"].tolist()
top_rf_y2 = fi_df_y2.head(K)["feature"].tolist()

final_features_y1 = list(set(top_rf_y1))
final_features_y2 = list(set(top_rf_y2))

print(final_features_y1)
print(final_features_y2)

# %%
X_H_ENE = X_scaled[final_features_y1]
y_H_ENE = y1
print("X_H_ENE shape:", X_H_ENE.shape)

# %%
X_C_ENE = X_scaled[final_features_y2]
y_C_ENE = y2
print("X_C_ENE shape:", X_C_ENE.shape)

# %% [markdown]
# # Modeling & Eveluation 

# %% [markdown]
# ## Introduction

# %% [markdown]
# Reinforcement Learning Trees (RLT) are an advanced variation of the standard Random Forest algorithm designed to handle high-dimensional data, strong feature correlations, and complex interaction effects.<br>
# Unlike a standard Random Forest, which selects splitting variables purely at random (or greedily), RLT employs a "Reinforcement" mechanism. It uses an internal embedded model to learn variable importance at each node, allowing it to intelligently "mute" dominant variables and expose hidden relationships.

# %% [markdown]
# #### Example of one tree :

# %% [markdown]
# ![image.png](attachment:image.png)

# %% [markdown]
#                 Leaf Node ( Green ) ------------------------------------------------------------------------------------------Inter Node ( Blue ) 

# %% [markdown]
# ![image.png](attachment:image.png)

# %% [markdown]
# ## Imports & Utils

# %%
#### ---------- Requirements.txt ----------------
#numpy>=1.24
#pandas>=2.1
#scikit-learn>=1.3
#joblib>=1.3
#tqdm>=4.66
#xgboost>=1.7
#matplotlib>=3.8
#seaborn>=0.13
#scipy>=1.11 

# %%
# =========================
# Standard library
# =========================
import time
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Dict

# Ignore convergence warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# =========================
# Data handling
# =========================
import numpy as np
import pandas as pd

# =========================
# Visualization
# =========================
import matplotlib.pyplot as plt
import seaborn as sns
import textwrap

# =========================
# Scikit-learn utils
# =========================
from sklearn.base import BaseEstimator
from sklearn.utils import check_X_y, check_array
from sklearn.utils.validation import check_is_fitted

# =========================
# Preprocessing & pipeline
# =========================
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# =========================
# Model selection
# =========================
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict, ShuffleSplit

# =========================
# Metrics
# =========================
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    confusion_matrix
)

# =========================
# Models
# =========================
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from xgboost import XGBClassifier, XGBRegressor


# %%
# --- Context Manager for Progress Bar ---
@contextlib.contextmanager
def tqdm_joblib(tqdm_object):
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)
    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()

# %%
def calculate_classification_metrics(y_true, y_pred, model_name, params, training_time):
    """
    Calculates a comprehensive suite of classification metrics.
    Uses 'weighted' averages to handle potential class imbalance.
    """
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    
    # Weighted metrics handle multi-class and imbalance better than 'macro'
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # MCC is excellent for checking if the model is better than random guessing
    mcc = matthews_corrcoef(y_true, y_pred)
    
    return {
        "Pilot Strategy": model_name,
        "Accuracy": round(acc, 4),
        "Bal. Acc.": round(bal_acc, 4),
        "F1 (W)": round(f1, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "MCC": round(mcc, 4),
        "Time (s)": round(training_time, 4),
        "Best Params": params
    }

# %%
def calculate_detailed_metrics_reg(y_true, y_pred, model_name, params, training_time):
    """
    Calculates a comprehensive suite of regression metrics.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    medae = median_absolute_error(y_true, y_pred)
    max_err = max_error(y_true, y_pred)
    
    # MAPE (Handle division by zero safety)
    mask = y_true != 0
    if np.any(mask):
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
    
    return {
        "Pilot Strategy": model_name,
        "R2": round(r2, 4),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "MAPE (%)": round(mape, 2),
        "MedAE": round(medae, 4),
        "Max Error": round(max_err, 4),
        "Time (s)": round(training_time, 4),
        "Best Params": params
    }

# %% [markdown]
# ## Tree Structure

# %% [markdown]
# ### Class : Node

# %%
@dataclass
class RLTNode:
    node_id: int
    is_leaf: bool = False
    
    # Splitting info
    feature_indices: List[int] = field(default_factory=list) 
    split_weights: List[float] = field(default_factory=list)
    threshold: float = None
    
    # Tree structure
    left: 'RLTNode' = None
    right: 'RLTNode' = None
    
    # Leaf content
    prediction: float = None
    model: object = None      # Stores the Ridge/Logistic Regression object
    
    # Metadata
    muted_vars: Set[int] = field(default_factory=set)
    sample_indices: np.ndarray = None

# %% [markdown]
# ### Class : RLTBuilder

# %% [markdown]
# The RLTBuilder is the worker engine responsible for constructing exactly one single tree within the RLT ensemble. It does not manage the forest; it receives a specific bootstrap sample of data and recursively partitions it until stopping criteria are met. <br>
# Key Responsibilities:
# - Recursive Growth: It runs the main tree-building loop (_fit_recursive), moving from the root down to the leaves.
# - Reinforcement (The "Pilot" Model): At every internal node, it trains a temporary, internal Random Forest to calculate variable importance and mute (remove) weak variables from future splits in that branch.
# - Advanced Splitting: It calculates the optimal cut points, handling both standard axis-parallel splits and Linear Combinations (oblique splits) if configured.
# - Leaf Embedding ("Deep Forest"): Upon reaching a terminal node, instead of just storing a mean value, it can train and store a complex Nested Model (e.g., a mini Random Forest, Ridge Regression, or Logistic Regression) on the leaf's local data.

# %%


class RLTBuilder:
    def __init__(self, model_type, nmin, mtry, alpha,
                 nsplit, split_gen,
                 reinforcement, muting_rate, protect_n,
                 combsplit, combsplit_th,
                 embed_config,       
                 # leaf_embed_config removed
                 track_obs, 
                 # leaf_model removed (fixed to Ridge/Linear)
                 pilot_model):
        
        self.model_type = model_type
        self.nmin = nmin
        self.mtry = mtry
        self.alpha = alpha
        self.nsplit = nsplit
        self.split_gen = split_gen
        
        self.reinforcement = reinforcement
        self.muting_rate = muting_rate
        self.protect_n = protect_n
        self.embed_config = embed_config
        # self.leaf_embed_config removed
        
        self.combsplit = combsplit
        self.combsplit_th = combsplit_th
        self.track_obs = track_obs
        # self.leaf_model removed
        self.pilot_model = pilot_model
        
        self.node_count = 0

    def fit(self, X, y, sample_indices_in_bag):
        return self._fit_recursive(X, y, sample_indices_in_bag, muted_set=set(), depth=0)

    def _fit_recursive(self, X, y, current_indices, muted_set, depth):
        X_curr = X[current_indices]
        y_curr = y[current_indices]
        n_samples = len(current_indices)

        is_pure = (len(np.unique(y_curr)) == 1) if self.model_type == "classification" else (np.var(y_curr) < 1e-8)
        
        if n_samples < self.nmin or is_pure or depth > 20:
            return self._make_leaf(X_curr, y_curr, current_indices, muted_set)

        # --- REINFORCEMENT (Pilot Model) ---
        run_reinforcement = self.reinforcement and (n_samples > self.embed_config['n_th'])
        
        if run_reinforcement:
            allowed = [i for i in range(X.shape[1]) if i not in muted_set]
            if len(allowed) < 2: allowed = list(range(X.shape[1]))
            
            X_embed = X_curr[:, allowed]
            
            # =========================================================
            # DYNAMIC PILOT SELECTION
            # =========================================================
            ntrees = self.embed_config['ntrees']
            embed_est = None
            raw_imps = None
            
            # 1. Random Forest Pilot
            if self.pilot_model == "random_forest":
                if self.model_type == "regression":
                    embed_est = RandomForestRegressor(n_estimators=ntrees, max_depth=3, max_features='sqrt', n_jobs=1)
                else:
                    embed_est = RandomForestClassifier(n_estimators=ntrees, max_depth=3, max_features='sqrt', n_jobs=1)
                embed_est.fit(X_embed, y_curr)
                raw_imps = embed_est.feature_importances_

            # 2. Extra Trees Pilot
            elif self.pilot_model == "extra_trees":
                if self.model_type == "regression":
                    embed_est = ExtraTreesRegressor(n_estimators=ntrees, max_depth=3, max_features='sqrt', n_jobs=1)
                else:
                    embed_est = ExtraTreesClassifier(n_estimators=ntrees, max_depth=3, max_features='sqrt', n_jobs=1)
                embed_est.fit(X_embed, y_curr)
                raw_imps = embed_est.feature_importances_

            # 3. Decision Tree Pilot
            elif self.pilot_model == "decision_tree":
                if self.model_type == "regression":
                    embed_est = DecisionTreeRegressor(max_depth=5)
                else:
                    embed_est = DecisionTreeClassifier(max_depth=5)
                embed_est.fit(X_embed, y_curr)
                raw_imps = embed_est.feature_importances_

            # 4. Linear / Lasso Pilot
            elif self.pilot_model == "linear":
                scaler = StandardScaler()
                X_sc = scaler.fit_transform(X_embed)
                if self.model_type == "regression":
                    embed_est = Lasso(alpha=0.1, max_iter=500)
                    embed_est.fit(X_sc, y_curr)
                    raw_imps = np.abs(embed_est.coef_)
                else:
                    embed_est = LogisticRegression(penalty='l1', solver='liblinear', C=0.5, max_iter=200)
                    embed_est.fit(X_sc, y_curr)
                    if embed_est.coef_.ndim > 1:
                        raw_imps = np.sum(np.abs(embed_est.coef_), axis=0)
                    else:
                        raw_imps = np.abs(embed_est.coef_).flatten()

            # 5. ANN Pilot
            elif self.pilot_model == "ann":
                hidden_layer_sizes = (10,) 
                max_iter = 500
                scaler = StandardScaler()
                X_sc = scaler.fit_transform(X_embed)

                if self.model_type == "regression":
                    embed_est = MLPRegressor(hidden_layer_sizes=hidden_layer_sizes, 
                                             solver='lbfgs', 
                                             max_iter=max_iter, 
                                             activation='relu',
                                             random_state=None)
                else:
                    embed_est = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes, 
                                              solver='lbfgs', 
                                              max_iter=max_iter, 
                                              activation='relu',
                                              random_state=None)
                
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    try:
                        embed_est.fit(X_sc, y_curr)
                        first_layer_weights = np.abs(embed_est.coefs_[0])
                        raw_imps = np.sum(first_layer_weights, axis=1)
                    except Exception:
                        raw_imps = np.zeros(X_embed.shape[1])

            # Default fallback
            else:
                if self.model_type == "regression":
                    embed_est = RandomForestRegressor(n_estimators=ntrees, max_depth=3, n_jobs=1)
                else:
                    embed_est = RandomForestClassifier(n_estimators=ntrees, max_depth=3, n_jobs=1)
                embed_est.fit(X_embed, y_curr)
                raw_imps = embed_est.feature_importances_

            # =========================================================
            # MUTING LOGIC
            # =========================================================
            if raw_imps is None or np.sum(raw_imps) == 0:
                child_muted_set = muted_set
                candidate_pool = allowed
            else:
                VI = {allowed[i]: imp for i, imp in enumerate(raw_imps)}
                sorted_vars = sorted(VI.keys(), key=lambda k: VI[k], reverse=True)
                
                n_mute = min(max(0, len(allowed) - self.protect_n), int(len(allowed) * self.muting_rate))
                child_muted_set = muted_set.union(set(sorted_vars[-n_mute:]) if n_mute > 0 else set())
                candidate_pool = sorted_vars
                
        else:
            child_muted_set = muted_set
            candidate_pool = [i for i in range(X.shape[1]) if i not in muted_set]
            if not candidate_pool: candidate_pool = list(range(X.shape[1]))

        # --- SPLITTING ---
        n_try = min(self.mtry, len(candidate_pool))
        split_candidates = candidate_pool[:n_try] if run_reinforcement else np.random.choice(candidate_pool, n_try, replace=False)
        
        best_split = self._find_best_split(X_curr, y_curr, split_candidates)

        if best_split is None:
            return self._make_leaf(X_curr, y_curr, current_indices, muted_set)

        feat_idxs, weights, thr, left_mask, _ = best_split
        
        node = RLTNode(node_id=self.node_count)
        self.node_count += 1
        node.feature_indices = feat_idxs
        node.split_weights = weights
        node.threshold = thr
        node.muted_vars = muted_set
        
        node.left = self._fit_recursive(X, y, current_indices[left_mask], child_muted_set, depth+1)
        node.right = self._fit_recursive(X, y, current_indices[~left_mask], child_muted_set, depth+1)
        return node
    
    def _find_best_split(self, X, y, candidates):
        best_gain = -np.inf
        best_cfg = None
        iterations = max(self.nsplit, 10) if (self.combsplit > 1 and len(candidates) >= self.combsplit) else 1
        for _ in range(iterations):
            if self.combsplit > 1 and len(candidates) >= self.combsplit:
                c_vars = np.random.choice(candidates, self.combsplit, replace=False)
                c_weights = np.random.choice([-1, 1], size=self.combsplit)
                vals = np.dot(X[:, c_vars], c_weights)
                res = self._optimize_threshold(vals, y)
                if res and res[2] > best_gain:
                    best_gain = res[2]
                    best_cfg = (c_vars.tolist(), c_weights.tolist(), res[0], res[1], res[2])
            else:
                for f in candidates:
                    vals = X[:, f]
                    res = self._optimize_threshold(vals, y)
                    if res and res[2] > best_gain:
                        best_gain = res[2]
                        best_cfg = ([f], [1.0], res[0], res[1], res[2])
        return best_cfg

    def _optimize_threshold(self, values, y):
        unique_vals = np.unique(values)
        if len(unique_vals) < 2: return None
        thresholds = unique_vals
        if self.nsplit > 0 and self.split_gen == "random":
             thresholds = np.random.choice(unique_vals, size=min(self.nsplit, len(unique_vals)), replace=False)
        best = -np.inf
        best_t, best_m = None, None
        n = len(y)
        for t in thresholds:
            l_mask = values <= t
            n_l = np.sum(l_mask)
            if n_l < self.alpha * n or (n-n_l) < self.alpha * n: continue
            if n_l < self.nmin or (n-n_l) < self.nmin: continue
            if self.model_type == "regression":
                gain = np.var(y)*n - (np.var(y[l_mask])*n_l + np.var(y[~l_mask])*(n-n_l))
            else:
                def g(z): return 1.0 - np.sum((np.unique(z, return_counts=True)[1]/len(z))**2)
                gain = g(y) - ((n_l/n)*g(y[l_mask]) + ((n-n_l)/n)*g(y[~l_mask]))
            if gain > best: best, best_t, best_m = gain, t, l_mask
        return (best_t, best_m, best) if best_t is not None else None

    # ==========================================================================
    #  FIXED LEAF MODEL: RIDGE REGRESSION / LOGISTIC (Piecewise Linear)
    # ==========================================================================
    def _make_leaf(self, X_leaf, y_leaf, current_indices, muted_set):
        node = RLTNode(node_id=self.node_count, is_leaf=True)
        self.node_count += 1
        node.n_samples = len(y_leaf)
        node.muted_vars = muted_set
        if self.track_obs: node.sample_indices = current_indices

        # 1. Base Prediction (Fallback: Mean / Mode)
        if self.model_type == "regression":
            node.prediction = np.mean(y_leaf)
        else:
            vals, counts = np.unique(y_leaf, return_counts=True)
            node.prediction = vals[np.argmax(counts)]

        # 2. Safety Checks
        # Need enough samples to fit a regression line safely
        if len(y_leaf) < 5 or len(np.unique(y_leaf)) < 2:
            return node

        # 3. Fit Linear Model
        try:
            if self.model_type == "regression":
                # Check for variance in y to avoid fitting noise
                if np.std(y_leaf) > 1e-9:
                    # RIDGE REGRESSION (Piecewise Linear)
                    # alpha=1.0 is standard regularization
                    model = Ridge(alpha=1.0)
                    model.fit(X_leaf, y_leaf)
                    node.model = model
            else:
                # LOGISTIC REGRESSION (Piecewise Linear Boundary)
                if len(np.unique(y_leaf)) > 1:
                    model = LogisticRegression(max_iter=100, solver='liblinear')
                    model.fit(X_leaf, y_leaf)
                    node.model = model
        except Exception:
            # If matrix is singular or fails, we fallback to the Mean/Mode calculated above
            node.model = None

        return node

# %% [markdown]
# ### Class : RLT

# %% [markdown]
# This is the main RLT Class that the user interacts 
# 
# It combines:
# - The Data Structures (RLTNode).
# - The Worker Engine (RLTBuilder) which handles the recursion, reinforcement, linear splits, and leaf embedding.
# - The Main Estimator (RLT) using the specific corrected logic you provided (fixed muting rate, parameter handling, and parallelization).

# %%
class RLT(BaseEstimator): 
    def __init__(self, 
                 ntrees=100, 
                 model="regression",
                 
                 # --- PILOT CONFIG ---
                 # Options: "random_forest", "extra_trees", "decision_tree", "linear", "ann"
                 pilot_model="random_forest", 
                 
                 # leaf_model REMOVED (Fixed to Ridge/Linear in Builder)
                 
                 mtry=None, 
                 nmin=None, 
                 alpha=0.1, 
                 split_gen="random", 
                 nsplit=1,
                 resample_prob=0.9, 
                 replacement=True,
                 reinforcement=True,
                 muting=-1,
                 protect=None,
                 combsplit=1,
                 combsplit_th=0.25,
                 track_obs=False,
                 importance=True,
                 
                 # Pilot Config Params (Keep these for the reinforcement step)
                 embed_ntrees=50,
                 embed_mtry=0.5,
                 embed_nmin=None,
                 embed_n_th=None,
                 
                 # Leaf Config Params REMOVED (No longer needed)
                 
                 n_jobs=-1):
        
        self.ntrees = ntrees
        self.model = model
        self.pilot_model = pilot_model
        
        self.mtry = mtry
        self.nmin = nmin
        self.alpha = alpha
        self.split_gen = split_gen
        self.nsplit = nsplit
        self.resample_prob = resample_prob
        self.replacement = replacement
        
        self.reinforcement = reinforcement
        self.muting = muting
        self.protect = protect
        self.combsplit = combsplit
        self.combsplit_th = combsplit_th
        self.track_obs = track_obs
        self.importance = importance
        
        self.embed_ntrees = embed_ntrees
        self.embed_mtry = embed_mtry
        self.embed_nmin = embed_nmin
        self.embed_n_th = embed_n_th
        
        self.n_jobs = n_jobs
        self.trees_ = []

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        n_samples, n_features = X.shape
        
        # Defaults
        if self.mtry is None: self.mtry = max(1, int(n_features / 3))
        if self.nmin is None: self.nmin = max(1, int(np.log(n_samples)))
        if self.protect is None: self.protect = int(np.log(n_features))
        if self.embed_nmin is None: self.embed_nmin = int(n_samples**(1/3))
        if self.embed_n_th is None: self.embed_n_th = 4 * self.nmin
        
        # Muting Rate Calculation
        if self.muting == -1:
            if self.reinforcement:
                base_term = np.log(n_features) / n_features if n_features > 1 else 0
                offset = 0.35 
                if n_features <= 50: offset = 0.50
                if n_samples < 100: offset -= 0.10
                real_muting = max(0.0, min(0.9, base_term + offset))
            else:
                real_muting = 0.0
        else:
            real_muting = self.muting

        # Config dictionary for the Pilot model
        embed_config = {
            'ntrees': self.embed_ntrees,
            'mtry': max(1, int(self.embed_mtry * n_features)) if isinstance(self.embed_mtry, float) else self.embed_mtry,
            'nmin': self.embed_nmin,
            'n_th': self.embed_n_th
        }
        
        # Seed generation
        seeds = np.random.randint(0, 1e9, self.ntrees)
        
        # Parallel Fit
        self.trees_ = Parallel(n_jobs=self.n_jobs)(
            delayed(self._fit_single_tree)(X, y, seed, real_muting, embed_config) 
            for seed in seeds
        )
        return self

    def _fit_single_tree(self, X, y, seed, muting_rate, embed_config):
        np.random.seed(seed)
        n_samples = X.shape[0]
        sample_size = int(n_samples * self.resample_prob)
        indices = np.random.choice(n_samples, sample_size, replace=self.replacement)
        
        builder = RLTBuilder(
            model_type=self.model,
            nmin=self.nmin,
            mtry=self.mtry,
            alpha=self.alpha,
            nsplit=self.nsplit,
            split_gen=self.split_gen,
            reinforcement=self.reinforcement,
            muting_rate=muting_rate,
            protect_n=self.protect,
            combsplit=self.combsplit,
            combsplit_th=self.combsplit_th,
            embed_config=embed_config,
            # leaf_embed_config REMOVED from Builder call
            track_obs=self.track_obs,
            # leaf_model REMOVED from Builder call
            pilot_model=self.pilot_model
        )
        
        return builder.fit(X, y, indices)
    
    def predict(self, X):
        X = check_array(X)
        preds = Parallel(n_jobs=self.n_jobs)(
            delayed(self._predict_tree)(tree, X) for tree in self.trees_
        )
        preds = np.array(preds)
        
        if self.model == "regression":
            return np.mean(preds, axis=0)
        else:
            from scipy.stats import mode
            res, _ = mode(preds, axis=0, keepdims=False)
            return res
        
    def score(self, X, y, sample_weight=None):
        y_pred = self.predict(X)
        if self.model == "regression":
            return r2_score(y, y_pred, sample_weight=sample_weight)
        else:
            return accuracy_score(y, y_pred, sample_weight=sample_weight)

    def _predict_tree(self, node, X):
        return np.array([self._predict_row(node, row) for row in X])

    def _predict_row(self, node, row):
        if node.is_leaf:
            if node.model is not None:
                return node.model.predict(row.reshape(1, -1))[0]
            return node.prediction
        
        val = 0.0
        if len(node.feature_indices) == 1 and len(node.split_weights) == 1:
            val = row[node.feature_indices[0]]
        else:
            for i, idx in enumerate(node.feature_indices):
                val += row[idx] * node.split_weights[i]
                
        if val <= node.threshold:
            return self._predict_row(node.left, row)
        else:
            return self._predict_row(node.right, row)

# %% [markdown]
# ## Research

# %% [markdown]
# To systematically evaluate the behavior and performance of the considered models, we conduct experiments on **four complementary synthetic scenarios**. Using synthetic datasets allows full control over the data-generating mechanisms, making it possible to clearly assess each model’s ability to capture linearity, non-linearity, interactions, correlations, and sparsity.
# 
# The scenarios are defined as follows:
# 
# - **Scenario 1 – Classification with independent covariates and non-linear relationship**  
#   A binary classification setting where covariates are independent and uniformly distributed. The decision boundary is non-linear, designed to challenge linear classifiers and highlight the benefits of flexible models.
# 
# - **Scenario 2 – Non-linear regression model with independent covariates and threshold effect**  
#   A regression scenario with independent covariates and a non-linear response function involving interaction and threshold effects. This setup evaluates a model’s capacity to capture localized non-linear behavior.
# 
# - **Scenario 3 – Checkerboard model with strongly correlated covariates**  
#   A highly non-linear regression model with a checkerboard-like structure and strong correlations between variables. This scenario is particularly demanding and is used to test robustness to feature dependence and complex interaction patterns.
# 
# - **Scenario 4 – Linear model (Lasso benchmark)**  
#   A purely linear regression model with sparse coefficients, serving as a benchmark for Lasso and other linear regularized methods. In this setting, complex non-linear models are not expected to outperform linear approaches.
# 
# These four scenarios together provide a comprehensive and controlled framework to compare models across increasing levels of complexity, from linear to strongly non-linear and correlated settings.
# 

# %% [markdown]
# ### Synthetic datasets generation

# %% [markdown]
# #### Classification

# %% [markdown]
# **Scenario 1 :** Classification avec covariables indépendantes et relation non-linéaire

# %%
"""
Classification with Uniform[0,1] features and non-linear relationship.

Steps:
    1. X ~ Uniform[0,1]^p
    2. Non-linear checkerboard decision rule using X1, X2
    3. Binary labels {0,1}
    4. Optional label noise (flip_y)
"""

def generate_nonlinear_uniform_classification(
    n_samples=1000,
    p=5,
    seed=42,
    n_blocks=4,
    flip_y=0.05
):
    rng = np.random.default_rng(seed)

    # --- 1) Uniform features ---
    X = rng.uniform(0, 1, size=(n_samples, p))

    # --- 2) Non-linear checkerboard rule ---
    X1 = X[:, 0]
    X2 = X[:, 1]

    block_x = (X1 * n_blocks).astype(int)
    block_y = (X2 * n_blocks).astype(int)

    # XOR / checkerboard pattern
    y = (block_x + block_y) % 2   # {0,1}

    # --- 3) Label noise ---
    if flip_y > 0:
        flips = rng.random(n_samples) < flip_y
        y[flips] = 1 - y[flips]

    return X, y


# Example usage
sc1_X, sc1_y = generate_nonlinear_uniform_classification(
    n_samples=2000,
    p=8,
    n_blocks=6,
    flip_y=0.1
)

print(sc1_X.shape, sc1_y.shape)
print("Class balance:", np.bincount(sc1_y))

# %%
np.unique(sc1_y)

# %% [markdown]
# #### Regression

# %% [markdown]
# **Scenario 2 :** Modèle non-linéaire avec covariables indépendantes et effet de seuil

# %%
"""
    Scenario 2: Non-linear model with independent covariates
        X ~ Uniform[0, 1]^p
        Y = 100*(X1 - 0.5)^2 * (X2 - 0.25)_+ + ε
        ε ~ N(0, 1)
"""

def generate_scenario2(n_samples=1000, p=5, seed=42):
    
    rng = np.random.default_rng(seed)

    # Generate covariates
    X = rng.uniform(0, 1, size=(n_samples, p))

    # Extract X1 and X2 (python index: 0 and 1)
    X1 = X[:, 0]
    X2 = X[:, 1]

    # Positive part (x)_+ = max(x, 0)
    positive_part = np.maximum(X2 - 0.25, 0)

    # Noise
    eps = rng.normal(0, 1, size=n_samples)

    # Response
    Y = 100 * (X1 - 0.5)**2 * positive_part + eps

    return X, Y

# Example usage:
sc2_X, sc2_y = generate_scenario2(n_samples=2000, p=10)
print(sc2_X.shape, sc2_y.shape)

# %% [markdown]
# **Scenario 3 :** Modèle de type "checkerboard" avec fortes corrélations entre variables

# %%

"""
    Regression with strong feature correlations + checkerboard-like interactions.

    Steps:
    1. Generate strongly correlated Gaussian variables.
    2. Convert to Uniform[0,1] via Φ (Gaussian CDF).
    3. Checkerboard response:
            Y = +1 on some blocks, -1 on others, alternating.
        (like a 2D XOR generalization)
    4. Add noise N(0,1).
"""

def generate_checkerboard_regression(
    n_samples=1000, p=5, rho=0.8, seed=42, n_blocks=4
):
    

    rng = np.random.default_rng(seed)

    # --- 1) Correlated Gaussian variables ---
    # Build correlation matrix
    Sigma = rho * np.ones((p, p)) + (1 - rho) * np.eye(p)
    L = np.linalg.cholesky(Sigma)

    Z = rng.normal(size=(n_samples, p))
    X_gaussian = Z @ L.T

    # --- 2) Convert to Uniform[0,1] ---
    X = norm.cdf(X_gaussian)   # Uniform with strong dependence

    # --- 3) Checkerboard interaction using X1 and X2 only ---
    X1 = X[:, 0]
    X2 = X[:, 1]

    # Determine which block each point falls in
    block_x = (X1 * n_blocks).astype(int)
    block_y = (X2 * n_blocks).astype(int)

    # Checkerboard parity (block_x + block_y) mod 2
    pattern = ((block_x + block_y) % 2)

    # Map to +1 / -1 alternating tiles
    signal = 2 * pattern - 1  # 0→-1, 1→+1

    # --- 4) Response with nonlinearity + noise ---
    noise = rng.normal(0, 1, size=n_samples)
    Y = signal + 0.1 * noise

    return X, Y


# Example usage:
sc3_X, sc3_y = generate_checkerboard_regression(n_samples=2000, p=8, rho=0.9)
print(sc3_X.shape, sc3_y.shape)


# %% [markdown]
# **Scenario 4 :** Modèle linéaire (benchmark pour Lasso)

# %%

"""
Scenario 4: Linear regression (Lasso benchmark)
    X ~ Uniform[0,1]^p
    Y = sum_{j=1}^{n_inf} beta_j * X_j + ε
    ε ~ N(0,1)
"""
def generate_scenario4_lasso(
    n_samples=1000,
    p=10,
    n_informative=3,
    seed=42
):

    rng = np.random.default_rng(seed)

    # --- 1) Covariates ---
    X = rng.uniform(0, 1, size=(n_samples, p))

    # --- 2) Sparse linear coefficients ---
    beta = np.zeros(p)
    beta[:n_informative] = rng.uniform(2, 5, size=n_informative)

    # --- 3) Noise ---
    eps = rng.normal(0, 1, size=n_samples)

    # --- 4) Response ---
    Y = X @ beta + eps

    return X, Y, beta


# Example usage
sc4_X, sc4_y, beta_true = generate_scenario4_lasso(
    n_samples=2000,
    p=10,
    n_informative=3
)

print(sc4_X.shape, sc4_y.shape)
print("True beta:", beta_true)


# %% [markdown]
# ## RLT

# %% [markdown]
# ### Tuning : Finding the best RLT hyperparameters

# %% [markdown]
# For a Reinforcement Learning Tree (RLT) with this specific signature, the parameters fall into three categories: 
# - structural (standard random forest params), 
# - reinforcement (the "learning" part of the split selection) 
# - leaf modeling (what happens at the terminal nodes).
# To get the best performance without an explosion in training time, you should fix the computational parameters and tune the ones that control the bias-variance trade-off and the strength of the reinforcement signal.<br><br>
# **The Strategy :**
# - Fix: ntrees (set it high enough to stabilize), n_jobs, and sampling parameters like replacement.
# - Tune (Primary): mtry, nmin, and leaf_model.These have the highest impact on model architecture.
# - Tune (Secondary - RLT specific): nsplit, reinforcement, and combsplit.These control how "aggressive" the reinforcement learning aspect is.

# %% [markdown]
# #### Personalise RLT search grid params 

# %%
param_distributions = {
    # --- Structural Tree Params (Speed Optimization) ---
    # Larger leaves (50) are much faster and stabilize 'Ridge' leaf models.
    # Smaller leaves (20) capture finer details but slow things down.
    'nmin': [20, 50],         

    # 'random' is significantly faster than 'best' (which requires sorting).
    # RLT relies on randomness + reinforcement, so 'best' is often redundant.
    'split_gen': ['random'],      

    # Keep nsplit low (1) when using 'random'. Checking 3+ points per feature 
    # slows training linearly with minimal gain for RLT.
    'nsplit': [1],          

    # Standard subsampling. 0.8 is slightly faster than 0.9.
    'resample_prob': [0.7,0.9],  

    # Try standard feature counts. 
    # (Adjust '10' based on your actual feature count; sqrt(p) is standard).
    'mtry': [5, 10],          
    
    # 0.0 is standard accuracy. 0.05 provides a slight speedup by pruning early.
    'alpha': [0.0, 0.05],          

    # --- RLT Reinforcement Params (The Secret Sauce) ---
    'reinforcement': [True], 
    
    
    'pilot_model': ['random_forest', 'extra_trees', 'decision_tree', 'linear', 'ann'],
    
    # --- Muting Optimization ---
    # -1 (Auto) calculates based on dataset size (smartest).
    # 0.3 (Fixed 30%) is a good "aggressive" setting to test against Auto.
    'muting': [-1, 0.3], 
    
    # Logarithmic protection is usually best. 
    # If you have 20 features, keep 2-3 protected.
    'protect': [2, 3],
    
    # --- Complex Splitting ---
    # KEEP AT 1 for speed. 
    # Combsplit > 1 calculates linear combinations (PCA-like) at every node. 
    # It is very slow and only helps in specific "checkerboard" data structures.
    'combsplit': [1,2] 
}
cv_folds = 2
n_iter_search = 200

# %% [markdown]
# #### Gridsearch for tuning ( unused )

# %% [markdown]
# for regression models

# %%
'''from sklearn.model_selection import GridSearchCV
from sklearn.datasets import make_regression

# 1. Data
X_reg, y_reg = make_regression(n_samples=200, n_features=10, random_state=42)

# 2. Setup Model (model="regression")
rlt_reg = RLT(model="regression", n_jobs=1)

# 3. Grid Search
random_search_grid = {
    'leaf_model': ['mean', 'decision_trees', 'extra_trees', "rando_forest" ], # maybe skip RF for speed
    'muting': [0, 1, 2],
    'protect': [None, 2, 5],
    'resample_prob': [0.8],  ## mathematically the best 
    'split_gen': ['random', 'best'],
    # 5. Mtry: 'sqrt' is often too small for regression. 
    # 0.5 (half features) to 0.8 usually works best for regression problems.
    'mtry': [3,5, 8],
    'nmin': [10, 20],
    'nsplit': [1, 5]
}

gs_reg = GridSearchCV(rlt_reg, param_grid_reg, cv=3, verbose=1)
gs_reg.fit(X_reg, y_reg)

print("Best Regression R2:", gs_reg.best_score_)
print("Best Params:", gs_reg.best_params_)'''

# %% [markdown]
# for Classification models

# %%
'''from sklearn.datasets import make_classification

# 1. Data
X_clf, y_clf = make_classification(n_samples=200, n_features=10, n_classes=2, random_state=42)

# 2. Setup Model (model="classification")
# Note: You can pass n_jobs=1 here so GridSearch handles parallelization
rlt_clf = RLT(model="classification", n_jobs=1)

# 3. Grid Search
param_grid_clf = {
    'ntrees': [50, 100],
    'mtry': [2, 4],     # Integer checking specific feature counts
    'muting': [-1, 0.2] # Auto muting vs Fixed 20%
}

gs_clf = GridSearchCV(rlt_clf, param_grid_clf, cv=3, verbose=1)
gs_clf.fit(X_clf, y_clf)

print("Best Classification Accuracy:", gs_clf.best_score_)
print("Best Params:", gs_clf.best_params_)'''

# %% [markdown]
# #### Randomized search for tuning

# %% [markdown]
# We Will use this for time and resources limitations ( Total Grid Combinations : 1,280 x 2 )<br>
# We will only make 200 iterations * 2 folds = 400 fits

# %% [markdown]
# ##### Regression

# %% [markdown]
# **Run Randomized search**

# %%
# --- Data Setup ---
scenarios = {
    "Scenario 2": (sc2_X, sc2_y),
    "Scenario 3": (sc3_X, sc3_y),
    "Scenario 4": (sc4_X, sc4_y)
}

# Master Dictionary to store everything
scenario_results = {}

# --- Main Loop ---
for scenario_name, (X_curr, y_curr) in scenarios.items():
    
    print("\n" + "#"*80)
    print(f" PROCESSING: {scenario_name}")
    print("#"*80)
    
    # 1. Initialize & Run Search
    rlt_reg = RLT(n_jobs=-1, model="regression", ntrees=50)

    rs_reg = RandomizedSearchCV(
        estimator=rlt_reg,
        param_distributions=param_distributions,
        n_iter=n_iter_search,
        cv=cv_folds,
        verbose=0,
        n_jobs=-1,
        random_state=42,
        scoring='r2'
    )
    
    total_fits = n_iter_search
    print(f"1. Tuning Hyperparameters ({total_fits} fits)...")

    with tqdm_joblib(tqdm(desc=f"Searching {scenario_name}", total=total_fits, unit="fit")) as progress_bar:
        rs_reg.fit(X_curr, y_curr)

    # ==========================================================================
    #  PROCESS RESULTS
    # ==========================================================================
    df_results = pd.DataFrame(rs_reg.cv_results_)
    
    # Create cleaner grouping column
    def get_group_name(row):
        if row['param_reinforcement'] is False:
            return "NO REINFORCEMENT"
        else:
            return str(row['param_pilot_model']).upper()

    df_results['model_group'] = df_results.apply(get_group_name, axis=1)

    # Find the single best fit for each group
    best_indices = df_results.groupby('model_group')['mean_test_score'].idxmax()
    best_per_pilot_df = df_results.loc[best_indices].sort_values(by='mean_test_score', ascending=False).copy()
    
    # ==========================================================================
    #  CALCULATE FULL METRICS FOR WINNERS
    # ==========================================================================
    print("2. Calculating full metrics for the winners...")
    detailed_metrics_list = []
    
    # Iterate through the best configuration of each pilot type
    for _, row in tqdm(best_per_pilot_df.iterrows(), total=len(best_per_pilot_df), desc="Benchmarking Winners"):
        pilot_name = row['model_group']
        best_params = row['params']
        
        # 1. Re-instantiate model with the winning parameters
        # We assume RLT class handles kwargs correctly
        winner_model = RLT(n_jobs=-1, model="regression", **best_params)
        
        # 2. Generate unbiased predictions via Cross-Validation
        # This simulates test-set performance using the whole dataset
        start_time = time.time()
        y_cv_pred = cross_val_predict(winner_model, X_curr, y_curr, cv=cv_folds, n_jobs=-1)
        end_time = time.time()
        
        # 3. Calculate all metrics
        metrics = calculate_detailed_metrics_reg(
            y_curr, 
            y_cv_pred, 
            pilot_name, 
            best_params,
            training_time=(end_time - start_time)
        )
        detailed_metrics_list.append(metrics)
        
    # Create a nice DataFrame for the metrics
    benchmarks_df = pd.DataFrame(detailed_metrics_list)
    
    # Identify the Overall Best (Max R2)
    overall_best_row = benchmarks_df.loc[benchmarks_df['R2'].idxmax()]
    
    # ==========================================================================
    #  STORE RESULTS
    # ==========================================================================
    scenario_results[scenario_name] = {
        "benchmarks_df": benchmarks_df,          # <--- THIS IS WHAT YOU ASKED FOR
        "overall_best_metrics": overall_best_row.to_dict(),
        "overall_best_params": overall_best_row["Best Params"],
        "raw_cv_results": df_results
    }

    # ==========================================================================
    #  DISPLAY
    # ==========================================================================
    print(f"\n--- {scenario_name}: Detailed Benchmark ---")
    # Display columns except 'Best Params' to keep it readable
    display_cols = [c for c in benchmarks_df.columns if c != "Best Params"]
    print(benchmarks_df[display_cols].to_string(index=False))
    
    print(f"\n >> OVERALL WINNER: {overall_best_row['Pilot Strategy']} (R2: {overall_best_row['R2']})")

print("\n" + "="*80)
print(" DONE. All metrics stored in 'scenario_results'.")
print(" Access via: scenario_results['Scenario 2']['benchmarks_df']")
print("="*80)

# %% [markdown]
# **Export to CSV**

# %%
# 1. Collect all dataframes from the dictionary
all_dfs = []

for scenario_name, result_data in scenario_results.items():
    # Get the metrics dataframe
    df = result_data['benchmarks_df'].copy()
    
    # Add a column for the Scenario Name (so we know which rows belong to Sc2, Sc3, etc.)
    df.insert(0, 'Scenario', scenario_name)
    
    all_dfs.append(df)

# 2. Combine into one big DataFrame
final_df = pd.concat(all_dfs, ignore_index=True)

# 3. Flatten the "Best Params" dictionary into separate columns
# This turns {'ntrees': 50, 'alpha': 0.1} into columns: "param_ntrees", "param_alpha"
if 'Best Params' in final_df.columns:
    # Expand dictionary keys into columns
    params_expanded = final_df['Best Params'].apply(pd.Series).add_prefix('param_')
    
    # Join back to original data and drop the dictionary column
    final_df = pd.concat([final_df.drop(columns=['Best Params']), params_expanded], axis=1)

# 4. Save to CSV
output_filename = "CSV/rlt_regression_metrics.csv"
final_df.to_csv(output_filename, index=False)

print(f"✅ Success! Results saved to '{output_filename}'")
print(f"   Rows: {len(final_df)}")
print(f"   Columns: {list(final_df.columns)}")

# %% [markdown]
# ### Evaluation : RLT Regression 

# %%
# ==============================================================================
#  1. LOAD DATA
# ==============================================================================
def load_data():
    try:
        # Load only the Standard Models CSV
        df = pd.read_csv("CSV/rlt_regression_metrics.csv")
        
        # RENAME 'Model' to 'Pilot Strategy' per your request
        df.rename(columns={'Model': 'Pilot Strategy'}, inplace=True)
        
        # Sort for better plotting consistency
        df.sort_values(by=['Scenario', 'R2'], ascending=[True, False], inplace=True)
        
        return df
    except FileNotFoundError:
        print("❌ Error: 'CSV/rlt_regression_metrics.csv not found.")
        return None

# ==============================================================================
#  2. PLOTTING FUNCTION
# ==============================================================================
def create_dashboard(df):
    # Set global theme
    sns.set_theme(style="whitegrid", font_scale=1.1)
    
    # Create 2x2 Grid
    fig, axes = plt.subplots(2, 2, figsize=(30, 20))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)
    
    # Title
    fig.suptitle('RLT Models Benchmark ( Regression )', fontsize=22, weight='bold', y=0.94)

    # --- 1. R2 SCORE (Accuracy) ---
    ax1 = axes[0, 0]
    sns.barplot(
        data=df, 
        x='Scenario', 
        y='R2', 
        hue='Pilot Strategy', 
        palette='magma', 
        ax=ax1
    )
    ax1.set_title('Accuracy (R² Score) - Higher is Better', fontsize=14, weight='bold')
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel('')
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0, fontsize=9)

    # --- 2. RMSE (Error) ---
    ax2 = axes[0, 1]
    sns.barplot(
        data=df, 
        x='Scenario', 
        y='RMSE', 
        hue='Pilot Strategy', 
        palette='magma', 
        ax=ax2
    )
    ax2.set_title('Error (RMSE) - Lower is Better', fontsize=14, weight='bold')
    ax2.set_xlabel('')
    ax2.legend().remove() # Remove legend (redundant)
    
    #3 --------------- MAE
    ax3 = axes[1, 0]
    sns.barplot(
        data=df, 
        x='Scenario', 
        y='MAE', 
        hue='Pilot Strategy', 
        palette='magma', 
        ax=ax3
    )
    ax3.set_title('Mean Error (MAE) - Lower is Better', fontsize=14, weight='bold')
    ax3.set_xlabel('')
    ax3.legend().remove() # Remove legend (redundant)

    # --- 3. EFFICIENCY FRONTIER (Time vs R2) ---
    
    

    ax4 = axes[1, 1]

    

    # Horizontal bar plot: models on y-axis, time on x-axis
    sns.barplot(
        data=df,
        y='Scenario',   # Models
        x='Time (s)',         # Training time
        hue='Pilot Strategy',       # Split by scenario
        palette='magma',
        ci=None,              # No confidence interval
        ax=ax4
    )

    ax4.set_title('Training Time per Model and Scenario', fontsize=14, weight='bold')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Model')
    ax4.grid(True, axis='x', ls="--", linewidth=0.5)
    ax4.legend(title='Scenario', bbox_to_anchor=(1.02, 1), loc='upper left')

    # Save and Show
    filename = 'visualization/RLT_regression_metrics.png'
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✅ Dashboard saved to '{filename}'")
    plt.show()

# ==============================================================================
#  3. RUN
# ==============================================================================
if __name__ == "__main__":
    df = load_data()
    if df is not None:
        create_dashboard(df)

# %% [markdown]
# - Use **ensemble trees** for complex nonlinear data.
# - Use **ANN** only when marginal accuracy gains justify high cost.
# - Prefer **simpler models** when performance differences are negligible.

# %%
# ==============================================================================
#  1. DATA PREPARATION
# ==============================================================================
def get_clean_winners():
    try:
        df = pd.read_csv("CSV/rlt_regression_metrics.csv")
    except FileNotFoundError:
        print("❌ Error: CSV file not found.")
        return None

    # Find Winners
    winner_indices = df.groupby('Scenario')['R2'].idxmax()
    winners = df.loc[winner_indices].copy()
    
    # Param columns
    param_cols = [c for c in df.columns if c.startswith('param_')]
    
    # Process each row
    table_data = []
    
    for _, row in winners.iterrows():
        # 1. Format Model & R2 (Col 2)
        # We combine them to save horizontal space: "XGBoost (0.95)"
        model_str = f"{row['Pilot Strategy']}\n(R²: {row['R2']:.4f})"
        
        # 2. Format Parameters (Col 3)
        valid_params = []
        for col in param_cols:
            val = row[col]
            if pd.notna(val) and str(val) != 'nan':
                key = col.replace('param_', '')
                # Format floats nicely
                val_str = f"{val:.4g}" if isinstance(val, float) else str(val)
                valid_params.append(f"{key}={val_str}")
        
        # Join and Wrap Text
        raw_param_str = ", ".join(valid_params)
        # Wrap text every 90 characters so it fits in the wide column
        wrapped_param_str = "\n".join(textwrap.wrap(raw_param_str, width=90))
        
        table_data.append([
            row['Scenario'], 
            model_str, 
            wrapped_param_str
        ])
        
    return pd.DataFrame(table_data, columns=["Scenario", "Winner & Score", "Best Parameters"])

# ==============================================================================
#  2. PLOTTING
# ==============================================================================
def plot_custom_table(df):
    if df is None: return

    # Adjust figure size based on content
    # Height = Header + (Rows * Height_Multiplier)
    fig_height = 2 + (len(df) * 1.2) 
    fig, ax = plt.subplots(figsize=(16, fig_height)) 
    
    ax.axis('off')

    # Define Column Widths (Sum should be close to 1.0)
    # Col 1 (Scenario): 15%
    # Col 2 (Model):    20%
    # Col 3 (Params):   65%
    widths = [0.15, 0.20, 0.65]

    # Create Table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='left',
        loc='center',
        colWidths=widths
    )

    # Styling
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 4) # Make rows taller to fit wrapped text

    # Apply specific styles to cells
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#cccccc')
        cell.set_linewidth(1)
        
        # Header Row
        if row == 0:
            cell.set_text_props(weight='bold', color='white', size=12)
            cell.set_facecolor('#2c3e50') # Dark Blue/Grey
            cell.set_height(0.15)
            cell.set_text_props(horizontalalignment='center', verticalalignment='center')
        else:
            # Body Rows
            cell.set_text_props(verticalalignment='center')
            
            # Padding
            cell.set_text_props(horizontalalignment='left')
            
            # Alternating Row Colors
            if row % 2 == 0:
                cell.set_facecolor('#f9f9f9')
            else:
                cell.set_facecolor('#ffffff')

            # Center the Scenario and Model columns (0 and 1)
            if col in [0, 1]:
                cell.set_text_props(horizontalalignment='center')
                
            # Bold the Winner Name (Col 1)
            if col == 1:
                cell.set_text_props(weight='bold', color='#2e7d32') # Green

    plt.title("RLT regression Winning Models", fontsize=18, weight='bold', y=0.98)
    
    filename = "visualization/rlt_regression_winners_table.png"
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✅ Table saved as '{filename}'")
    plt.show()

# ==============================================================================
#  3. EXECUTION
# ==============================================================================
if __name__ == "__main__":
    df = get_clean_winners()
    plot_custom_table(df)

# %% [markdown]
# ##### Classification

# %% [markdown]
# **Run Randomized search ( Classification )**

# %%
# ==============================================================================
#  SETUP
# ==============================================================================
# Define your classification scenarios here
scenarios_clf = {
    "Scenario 1 (Class)": (sc1_X, sc1_y),
}

# Master Dictionary
scenario_results_clf = {}


# ==============================================================================
#  MAIN LOOP
# ==============================================================================
for scenario_name, (X_curr, y_curr) in scenarios_clf.items():
    
    print("\n" + "#"*80)
    print(f" PROCESSING: {scenario_name}")
    print("#"*80)
    
    # 1. Initialize RLT for Classification
    rlt_clf = RLT(n_jobs=-1, model="classification", ntrees=50)

    # 2. Search (Optimizing for Accuracy)
    rs_clf = RandomizedSearchCV(
        estimator=rlt_clf,
        param_distributions=param_distributions,
        n_iter=n_iter_search,
        cv=cv_folds,
        verbose=0,
        n_jobs=-1,
        random_state=42,
        scoring='accuracy' 
    )
    
    total_fits = n_iter_search * cv_folds
    
    with tqdm_joblib(tqdm(desc=f"Searching {scenario_name}", total=total_fits, unit="fit")) as progress_bar:
        rs_clf.fit(X_curr, y_curr)


    # 3. Process Results
    df_results = pd.DataFrame(rs_clf.cv_results_)
    
    def get_group_name(row):
        if row['param_reinforcement'] is False:
            return "NO REINFORCEMENT"
        else:
            return str(row['param_pilot_model']).upper()

    df_results['model_group'] = df_results.apply(get_group_name, axis=1)

    # Find best indices per group
    best_indices = df_results.groupby('model_group')['mean_test_score'].idxmax()
    best_per_pilot_df = df_results.loc[best_indices].sort_values(by='mean_test_score', ascending=False).copy()
    
    # ==========================================================================
    #  CALCULATE FULL METRICS
    # ==========================================================================
    print("Benchmarking winners...")
    detailed_metrics_list = []
    
    for _, row in tqdm(best_per_pilot_df.iterrows(), total=len(best_per_pilot_df), desc="Benchmarking"):
        pilot_name = row['model_group']
        best_params = row['params']
        
        # Re-instantiate model
        winner_model = RLT(n_jobs=-1, model="classification", **best_params)
        
        # Cross-Val Predict to get clean test-like predictions
        start_time = time.time()
        y_cv_pred = cross_val_predict(winner_model, X_curr, y_curr, cv=cv_folds, n_jobs=-1)
        end_time = time.time()
        
        # Calculate Metrics
        metrics = calculate_classification_metrics(
            y_curr, 
            y_cv_pred, 
            pilot_name, 
            best_params,
            training_time=(end_time - start_time)
        )
        detailed_metrics_list.append(metrics)
        
    benchmarks_df = pd.DataFrame(detailed_metrics_list)
    
    # Identify Overall Best (by Accuracy)
    overall_best_row = benchmarks_df.loc[benchmarks_df['Accuracy'].idxmax()]
    
    # Store
    scenario_results_clf[scenario_name] = {
        "benchmarks_df": benchmarks_df,
        "overall_best_metrics": overall_best_row.to_dict(),
        "overall_best_params": overall_best_row["Best Params"],
        "raw_cv_results": df_results
    }

    # ==========================================================================
    #  DISPLAY RESULTS
    # ==========================================================================
    print(f"\n--- {scenario_name}: Detailed Benchmark ---")
    display_cols = [c for c in benchmarks_df.columns if c != "Best Params"]
    print(benchmarks_df[display_cols].to_string(index=False))
    
    print(f"\n >> OVERALL WINNER: {overall_best_row['Pilot Strategy']} (Acc: {overall_best_row['Accuracy']})")

print("\n" + "="*80)
print(" DONE. Results stored in 'scenario_results_clf'.")
print(" Access via: scenario_results_clf['Scenario 2 (Class)']['benchmarks_df']")
print("="*80)

# %% [markdown]
# **Export to CSV**

# %%
import pandas as pd

# 1. Collect all dataframes from the dictionary
all_dfs = []

for scenario_name, result_data in scenario_results_clf.items():
    # Get the metrics dataframe
    df = result_data['benchmarks_df'].copy()
    
    # Add a column for the Scenario Name (so we know which rows belong to Sc2, Sc3, etc.)
    df.insert(0, 'Scenario', scenario_name)
    
    all_dfs.append(df)

# 2. Combine into one big DataFrame
final_df = pd.concat(all_dfs, ignore_index=True)

# 3. Flatten the "Best Params" dictionary into separate columns
# This turns {'ntrees': 50, 'alpha': 0.1} into columns: "param_ntrees", "param_alpha"
if 'Best Params' in final_df.columns:
    # Expand dictionary keys into columns
    params_expanded = final_df['Best Params'].apply(pd.Series).add_prefix('param_')
    
    # Join back to original data and drop the dictionary column
    final_df = pd.concat([final_df.drop(columns=['Best Params']), params_expanded], axis=1)

# 4. Save to CSV
output_filename = "CSV/rlt_classification_metrics.csv"
final_df.to_csv(output_filename, index=False)

print(f"✅ Success! Results saved to '{output_filename}'")
print(f"   Rows: {len(final_df)}")
print(f"   Columns: {list(final_df.columns)}")

# %% [markdown]
# ### Evaluation ( RLT Classification )

# %%
# ==============================================================================
#  1. LOAD DATA
# ==============================================================================
def load_data():
    try:
        # Load the Classification Benchmark CSV
        df = pd.read_csv("CSV/rlt_classification_metrics.csv")
        
        # RENAME 'Model' to 'Pilot Strategy' if needed (standardizing names)
        if 'Model' in df.columns:
            df.rename(columns={'Model': 'Pilot Strategy'}, inplace=True)
        
        # Sort by Scenario and Accuracy for better plotting consistency
        # We use Accuracy as the primary sorting metric here
        df.sort_values(by=['Scenario', 'Accuracy'], ascending=[True, False], inplace=True)
        
        return df
    except FileNotFoundError:
        print("❌ Error: 'CSV/rlt_classification_metrics.csv' not found.")
        return None

# ==============================================================================
#  2. PLOTTING FUNCTION
# ==============================================================================
def create_dashboard(df):
    # Set global theme
    sns.set_theme(style="whitegrid", font_scale=1.1)
    
    # Create 2x2 Grid
    fig, axes = plt.subplots(2, 2, figsize=(30, 20))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)
    
    # Title
    fig.suptitle('📊 Standard Classification Models Benchmark', fontsize=22, weight='bold', y=0.94)

    # --- 1. ACCURACY ---
    ax1 = axes[0, 0]
    sns.barplot(
        data=df, 
        x='Scenario', 
        y='Accuracy', 
        hue='Pilot Strategy', 
        palette='magma', 
        ax=ax1
    )
    ax1.set_title('Accuracy Score - Higher is Better', fontsize=14, weight='bold')
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel('')
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0, fontsize=9)

    # --- 2. F1 SCORE (Weighted) ---
    ax2 = axes[0, 1]
    sns.barplot(
        data=df, 
        x='Scenario', 
        y='F1 (W)', 
        hue='Pilot Strategy', 
        palette='magma', 
        ax=ax2
    )
    ax2.set_title('F1 Score (Weighted) - Higher is Better', fontsize=14, weight='bold')
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel('')
    ax2.legend().remove() # Remove legend (redundant)
    
    # --- 3. MCC (Matthews Correlation Coefficient) ---
    # MCC is often considered the most informative single metric
    ax3 = axes[1, 0]
    sns.barplot(
        data=df, 
        x='Scenario', 
        y='MCC', 
        hue='Pilot Strategy', 
        palette='magma', 
        ax=ax3
    )
    ax3.set_title('Matthews Correlation Coefficient (MCC) - Higher is Better', fontsize=14, weight='bold')
    ax3.set_xlabel('')
    # MCC can technically be negative, but usually 0 to 1 for decent models
    ax3.set_ylim(-0.1, 1.05) 
    ax3.legend().remove() 

    # --- 4. TRAINING TIME ---
    ax4 = axes[1, 1]
    sns.barplot(
        data=df,
        y='Scenario',         
        x='Time (s)',         
        hue='Pilot Strategy',       
        palette='magma',
        errorbar=None,              
        ax=ax4
    )

    ax4.set_title('Training Time per Model and Scenario', fontsize=14, weight='bold')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Scenario')
    ax4.grid(True, axis='x', ls="--", linewidth=0.5)
    ax4.legend(bbox_to_anchor=(1.02, 1), loc='upper left')

    # Save and Show
    filename = 'visualization/RLT_classification_metrics.png'
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✅ Dashboard saved to '{filename}'")
    plt.show()

# ==============================================================================
#  3. RUN
# ==============================================================================
if __name__ == "__main__":
    df = load_data()
    if df is not None:
        create_dashboard(df)

# %%
# ==============================================================================
#  1. DATA PREPARATION (CLASSIFICATION VERSION)
# ==============================================================================
def get_clean_winners():
    try:
        # Load Classification CSV
        df = pd.read_csv("CSV/rlt_classification_metrics.csv")
    except FileNotFoundError:
        print("❌ Error: 'CSV/rlt_classification_metrics.csv not found.")
        return None

    # Find Winners based on ACCURACY
    # (You can change 'Accuracy' to 'F1 (W)' or 'MCC' if you prefer those metrics)
    winner_indices = df.groupby('Scenario')['Accuracy'].idxmax()
    winners = df.loc[winner_indices].copy()
    
    # Param columns
    param_cols = [c for c in df.columns if c.startswith('param_')]
    
    # Process each row
    table_data = []
    
    for _, row in winners.iterrows():
        # 1. Format Model & Accuracy (Col 2)
        # Display: "XGBoost\n(Acc: 0.9512)"
        model_str = f"{row['Pilot Strategy']}\n(Acc: {row['Accuracy']:.4f})"
        
        # 2. Format Parameters (Col 3)
        valid_params = []
        for col in param_cols:
            val = row[col]
            if pd.notna(val) and str(val) != 'nan':
                key = col.replace('param_', '')
                # Format floats nicely
                val_str = f"{val:.4g}" if isinstance(val, float) else str(val)
                valid_params.append(f"{key}={val_str}")
        
        # Join and Wrap Text
        raw_param_str = ", ".join(valid_params)
        # Wrap text every 90 characters so it fits in the wide column
        wrapped_param_str = "\n".join(textwrap.wrap(raw_param_str, width=90))
        
        table_data.append([
            row['Scenario'], 
            model_str, 
            wrapped_param_str
        ])
        
    return pd.DataFrame(table_data, columns=["Scenario", "Winner & Score", "Best Parameters"])

# ==============================================================================
#  2. PLOTTING
# ==============================================================================
def plot_custom_table(df):
    if df is None: return

    # Adjust figure size based on content
    # Height = Header + (Rows * Height_Multiplier)
    fig_height = 2 + (len(df) * 1.2) 
    fig, ax = plt.subplots(figsize=(16, fig_height)) 
    
    ax.axis('off')

    # Define Column Widths (Sum should be close to 1.0)
    # Col 1 (Scenario): 15%
    # Col 2 (Model):    20%
    # Col 3 (Params):   65%
    widths = [0.15, 0.20, 0.65]

    # Create Table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='left',
        loc='center',
        colWidths=widths
    )

    # Styling
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 4) # Make rows taller to fit wrapped text

    # Apply specific styles to cells
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#cccccc')
        cell.set_linewidth(1)
        
        # Header Row
        if row == 0:
            cell.set_text_props(weight='bold', color='white', size=12)
            cell.set_facecolor('#2c3e50') # Dark Blue/Grey
            cell.set_height(0.15)
            cell.set_text_props(horizontalalignment='center', verticalalignment='center')
        else:
            # Body Rows
            cell.set_text_props(verticalalignment='center')
            cell.set_text_props(horizontalalignment='left')
            
            # Alternating Row Colors
            if row % 2 == 0:
                cell.set_facecolor('#f9f9f9')
            else:
                cell.set_facecolor('#ffffff')

            # Center the Scenario and Model columns (0 and 1)
            if col in [0, 1]:
                cell.set_text_props(horizontalalignment='center')
                
            # Bold the Winner Name (Col 1)
            if col == 1:
                cell.set_text_props(weight='bold', color='#2e7d32') # Green

    plt.title("RLT Winning Models ( Classification)", fontsize=18, weight='bold', y=0.98)
    
    filename = "visualization/rlt_classification_winners_table.png"
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✅ Table saved as '{filename}'")
    plt.show()

# ==============================================================================
#  3. EXECUTION
# ==============================================================================
if __name__ == "__main__":
    df = get_clean_winners()
    plot_custom_table(df)

# %% [markdown]
# #### Recommended Model  
# ✅ **Decision Tree pilot strategy**
# - **Highest Accuracy**: 0.535  
# - **Best Balanced Accuracy**: 0.5346  
# - **Highest F1-Weighted Score**: 0.5341  
# - **Reasonable MCC**: 0.0695 (better than ANN and Random Forest)  
# - **Moderate Training Time**: 26.65 s, much faster than ANN (376 s)  
# - **Interpretability**: Decision Tree offers easy inspection of decision rules

# %% [markdown]
# ## Base Models  

# %% [markdown]
# ### Tuning 7 base models 

# %% [markdown]
# #### Grid :

# %%
models_to_test = [
    (
        "Ridge Regression", 
        Ridge(), 
        {
            'alpha': [0.1, 1.0, 10.0]
        }
    ),
    (
        "Decision Tree", 
        DecisionTreeRegressor(random_state=42), 
        {
            'max_depth': [10, 20, None],
            'min_samples_leaf': [5, 10, 20]
        }
    ),
    (
        "Random Forest", 
        RandomForestRegressor(random_state=42, n_jobs=-1), 
        {
            'n_estimators': [100, 300],
            'max_depth': [None, 20], 
            'max_features': [1.0, 'sqrt'], 
            'min_samples_leaf': [1, 4]
        }
    ),
    (
        "Extra Trees", 
        ExtraTreesRegressor(random_state=42, n_jobs=-1), 
        {
            'n_estimators': [100, 300],
            'max_depth': [None, 20],
            'max_features': [1.0, 'sqrt'],
            'min_samples_leaf': [1, 4]
        }
    ),
    (
        "Gradient Boosting", 
        GradientBoostingRegressor(random_state=42), 
        {
            'n_estimators': [100, 300],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5],
            'subsample': [0.8, 1.0]
        }
    ),
    (
        "XGBoost", 
        XGBRegressor(random_state=42, n_jobs=-1, verbosity=0), 
        {
            'n_estimators': [100, 300],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 6],
            'colsample_bytree': [0.7, 1.0],
            'subsample': [0.8, 1.0]
        }
    ),
    (
        "Neural Network (MLP)", 
        MLPRegressor(random_state=42, max_iter=500), 
        {
            'hidden_layer_sizes': [(100,), (100, 50)],
            'activation': ['relu'],
            'solver': ['adam','lbfgs'],
            'alpha': [0.0001, 0.01],
            'learning_rate_init': [0.001, 0.01]
        }
    )
]

# %% [markdown]
# #### Regression

# %% [markdown]
# ##### Randomized search

# %%
history_master = []
N_ITER_SEARCH = 20
SEARCH_CV = 3
FINAL_CV = 5

print(f"🚀 Starting Benchmark on {len(scenarios)} Scenarios with {len(models_to_test)} Models...")

for scenario_name, (X_curr, y_curr) in scenarios.items():
    print(f"\n📂 SCENARIO: {scenario_name}")
    
    scenario_best_score = -np.inf
    scenario_winner = "None"
    
    for model_name, model_inst, param_grid in tqdm(models_to_test, desc="Training"):
        
        # 1. Tuning
        search = RandomizedSearchCV(
            estimator=model_inst,
            param_distributions=param_grid,
            n_iter=N_ITER_SEARCH,
            scoring='r2',
            cv=SEARCH_CV,
            n_jobs=-1,
            random_state=42,
            verbose=0
        )
        
        try:
            search.fit(X_curr, y_curr)
        except Exception as e:
            print(f"Skipping {model_name}: {e}")
            continue
            
        # 2. Benchmark
        start_time = time.time()
        y_pred_cv = cross_val_predict(
            search.best_estimator_, 
            X_curr, 
            y_curr, 
            cv=FINAL_CV, 
            n_jobs=-1
        )
        training_time = time.time() - start_time
        
        # 3. Metrics
        metrics = calculate_detailed_metrics_reg(
            y_curr, 
            y_pred_cv, 
            model_name,  # Passed correctly here
            search.best_params_,
            training_time
        )
        metrics['Scenario'] = scenario_name
        history_master.append(metrics)
        
        if metrics['R2'] > scenario_best_score:
            scenario_best_score = metrics['R2']
            scenario_winner = f"{model_name} (R2: {metrics['R2']})"

    print(f"🏆 Winner: {scenario_winner}")

# %% [markdown]
# **Export to CSV**

# %%
print("\n💾 SAVING CSV...")
df_results = pd.DataFrame(history_master)

if 'Best Params' in df_results.columns:
    params_df = df_results['Best Params'].apply(pd.Series).add_prefix('param_')
    df_results = pd.concat([df_results.drop(columns=['Best Params']), params_df], axis=1)

# Ensure "Model" is in the column list
main_cols = ['Scenario', 'Pilot Strategy', 'R2', 'RMSE', 'MAE', 'MAPE (%)', 'MedAE', 'Max Error', 'Time (s)']
existing_main = [c for c in main_cols if c in df_results.columns]
param_cols = [c for c in df_results.columns if c.startswith('param_')]

df_final = df_results[existing_main + param_cols]
csv_filename = "CSV/base_models_regression_metrics.csv"
df_final.to_csv(csv_filename, index=False)

print(f"✅ Saved to {csv_filename}")
print(df_final[['Scenario', 'Pilot Strategy', 'R2']].head())

# %% [markdown]
# ### Evaluation base Model ( Regression )

# %%
def load_data():
    try:
        # Load only the Standard Models CSV
        df = pd.read_csv("CSV/base_models_regression_metrics.csv")
        
        # RENAME 'Model' to 'Pilot Strategy' per your request
        df.rename(columns={'Model': 'Pilot Strategy'}, inplace=True)
        
        # Sort for better plotting consistency
        df.sort_values(by=['Scenario', 'R2'], ascending=[True, False], inplace=True)
        
        return df
    except FileNotFoundError:
        print("❌ Error: 'CSV/base_models_regression_metrics.csv' not found.")
        return None

# ==============================================================================
#  2. PLOTTING FUNCTION
# ==============================================================================
def create_dashboard(df):
    # Set global theme
    sns.set_theme(style="whitegrid", font_scale=1.1)
    
    # Create 2x2 Grid
    fig, axes = plt.subplots(2, 2, figsize=(30, 20))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)
    
    # Title
    fig.suptitle('📊 Standard ML Models Benchmark (No RLT)', fontsize=22, weight='bold', y=0.94)

    # --- 1. R2 SCORE (Accuracy) ---
    ax1 = axes[0, 0]
    sns.barplot(
        data=df, 
        x='Scenario', 
        y='R2', 
        hue='Pilot Strategy', 
        palette='viridis', 
        ax=ax1
    )
    ax1.set_title('Accuracy (R² Score) - Higher is Better', fontsize=14, weight='bold')
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel('')
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0, fontsize=9)

    # --- 2. RMSE (Error) ---
    ax2 = axes[0, 1]
    sns.barplot(
        data=df, 
        x='Scenario', 
        y='RMSE', 
        hue='Pilot Strategy', 
        palette='viridis', 
        ax=ax2
    )
    ax2.set_title('Error (RMSE) - Lower is Better', fontsize=14, weight='bold')
    ax2.set_xlabel('')
    ax2.legend().remove() # Remove legend (redundant)
    
    #3 --------------- MAE
    ax3 = axes[1, 0]
    sns.barplot(
        data=df, 
        x='Scenario', 
        y='MAE', 
        hue='Pilot Strategy', 
        palette='viridis', 
        ax=ax3
    )
    ax3.set_title('Mean Error (MAE) - Lower is Better', fontsize=14, weight='bold')
    ax3.set_xlabel('')
    ax3.legend().remove() # Remove legend (redundant)

    # --- 3. EFFICIENCY FRONTIER (Time vs R2) ---
    
    

    ax4 = axes[1, 1]

    

    # Horizontal bar plot: models on y-axis, time on x-axis
    sns.barplot(
        data=df,
        y='Scenario',   # Models
        x='Time (s)',         # Training time
        hue='Pilot Strategy',       # Split by scenario
        palette='viridis',
        ci=None,              # No confidence interval
        ax=ax4
    )

    ax4.set_title('Training Time per Model and Scenario', fontsize=14, weight='bold')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Model')
    ax4.grid(True, axis='x', ls="--", linewidth=0.5)
    ax4.legend(title='Scenario', bbox_to_anchor=(1.02, 1), loc='upper left')

    # Save and Show
    filename = 'visualization/baseModels_regression_metrics.png'
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✅ Dashboard saved to '{filename}'")
    plt.show()

# ==============================================================================
#  3. RUN
# ==============================================================================
if __name__ == "__main__":
    df = load_data()
    if df is not None:
        create_dashboard(df)

# %%
# ==============================================================================
#  1. DATA PREPARATION
# ==============================================================================
def get_clean_winners():
    try:
        df = pd.read_csv("CSV/base_models_regression_metrics.csv")
    except FileNotFoundError:
        print("❌ Error: CSV file not found.")
        return None

    # Find Winners
    winner_indices = df.groupby('Scenario')['R2'].idxmax()
    winners = df.loc[winner_indices].copy()
    
    # Param columns
    param_cols = [c for c in df.columns if c.startswith('param_')]
    
    # Process each row
    table_data = []
    
    for _, row in winners.iterrows():
        # 1. Format Model & R2 (Col 2)
        # We combine them to save horizontal space: "XGBoost (0.95)"
        model_str = f"{row['Pilot Strategy']}\n(R²: {row['R2']:.4f})"
        
        # 2. Format Parameters (Col 3)
        valid_params = []
        for col in param_cols:
            val = row[col]
            if pd.notna(val) and str(val) != 'nan':
                key = col.replace('param_', '')
                # Format floats nicely
                val_str = f"{val:.4g}" if isinstance(val, float) else str(val)
                valid_params.append(f"{key}={val_str}")
        
        # Join and Wrap Text
        raw_param_str = ", ".join(valid_params)
        # Wrap text every 90 characters so it fits in the wide column
        wrapped_param_str = "\n".join(textwrap.wrap(raw_param_str, width=90))
        
        table_data.append([
            row['Scenario'], 
            model_str, 
            wrapped_param_str
        ])
        
    return pd.DataFrame(table_data, columns=["Scenario", "Winner & Score", "Best Parameters"])

# ==============================================================================
#  2. PLOTTING
# ==============================================================================
def plot_custom_table(df):
    if df is None: return

    # Adjust figure size based on content
    # Height = Header + (Rows * Height_Multiplier)
    fig_height = 2 + (len(df) * 1.2) 
    fig, ax = plt.subplots(figsize=(16, fig_height)) 
    
    ax.axis('off')

    # Define Column Widths (Sum should be close to 1.0)
    # Col 1 (Scenario): 15%
    # Col 2 (Model):    20%
    # Col 3 (Params):   65%
    widths = [0.15, 0.20, 0.65]

    # Create Table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='left',
        loc='center',
        colWidths=widths
    )

    # Styling
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 4) # Make rows taller to fit wrapped text

    # Apply specific styles to cells
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#cccccc')
        cell.set_linewidth(1)
        
        # Header Row
        if row == 0:
            cell.set_text_props(weight='bold', color='white', size=12)
            cell.set_facecolor('#2c3e50') # Dark Blue/Grey
            cell.set_height(0.15)
            cell.set_text_props(horizontalalignment='center', verticalalignment='center')
        else:
            # Body Rows
            cell.set_text_props(verticalalignment='center')
            
            # Padding
            cell.set_text_props(horizontalalignment='left')
            
            # Alternating Row Colors
            if row % 2 == 0:
                cell.set_facecolor('#f9f9f9')
            else:
                cell.set_facecolor('#ffffff')

            # Center the Scenario and Model columns (0 and 1)
            if col in [0, 1]:
                cell.set_text_props(horizontalalignment='center')
                
            # Bold the Winner Name (Col 1)
            if col == 1:
                cell.set_text_props(weight='bold', color='#2e7d32') # Green

    plt.title("Base Models regression Winners", fontsize=18, weight='bold', y=0.98)
    
    filename = "visualization/baseModels_regression_winners_table.png"
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✅ Table saved as '{filename}'")
    plt.show()

# ==============================================================================
#  3. EXECUTION
# ==============================================================================
if __name__ == "__main__":
    df = get_clean_winners()
    plot_custom_table(df)

# %% [markdown]
# #### Classification

# %% [markdown]
# **Grid**

# %%
models_to_test = [
    (
        "Logistic Regression", 
        LogisticRegression(max_iter=1000, random_state=42), 
        {
            'C': [0.1, 1.0, 10.0, 100.0], 
            'solver': ['lbfgs', 'liblinear']
        }
    ),
    (
        "Decision Tree", 
        DecisionTreeClassifier(random_state=42), 
        {
            'criterion': ['gini', 'entropy'],
            'max_depth': [10, 20, None],
            'min_samples_leaf': [5, 10, 20]
        }
    ),
    (
        "Random Forest", 
        RandomForestClassifier(random_state=42, n_jobs=-1), 
        {
            'n_estimators': [100, 300],
            'max_depth': [None, 20], 
            'max_features': ['sqrt', 'log2'], 
            'min_samples_leaf': [1, 4]
        }
    ),
    (
        "Extra Trees", 
        ExtraTreesClassifier(random_state=42, n_jobs=-1), 
        {
            'n_estimators': [100, 300],
            'max_depth': [None, 20],
            'min_samples_leaf': [1, 4]
        }
    ),
    (
        "Gradient Boosting", 
        GradientBoostingClassifier(random_state=42), 
        {
            'n_estimators': [100, 300],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5],
            'subsample': [0.8, 1.0]
        }
    ),
    (
        "XGBoost", 
        XGBClassifier(random_state=42, n_jobs=-1, verbosity=0, use_label_encoder=False), 
        {
            'n_estimators': [100, 300],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 6],
            'colsample_bytree': [0.7, 1.0],
            'subsample': [0.8, 1.0]
        }
    ),
    (
        "Neural Network (MLP)", 
        MLPClassifier(random_state=42, max_iter=500), 
        {
            'hidden_layer_sizes': [(100,), (100, 50)],
            'activation': ['relu'],
            'solver': ['adam', 'lbfgs'], 
            'alpha': [0.0001, 0.01],
            'learning_rate_init': [0.001, 0.01]
        }
    )
]

# %% [markdown]
# **Run**

# %%


# ==============================================================================
#  3. MAIN BENCHMARK LOOP
# ==============================================================================

history_master = []
N_ITER_SEARCH = 50
SEARCH_CV = 3
FINAL_CV = 5
scenarios_clf = {
    "Scenario 1 (Class)": (sc1_X, sc1_y),
}

print(f"🚀 Starting CLASSIFICATION Benchmark on {len(scenarios)} Scenarios...")

for scenario_name, (sc1_X, sc1_y) in scenarios_clf.items():
    print(f"\n📂 SCENARIO: {scenario_name}")
    
    scenario_best_score = 0.0
    scenario_winner = "None"
    
    for model_name, model_inst, param_grid in tqdm(models_to_test, desc="Training"):
        
        # 1. Randomized Search
        search = RandomizedSearchCV(
            estimator=model_inst,
            param_distributions=param_grid,
            n_iter=N_ITER_SEARCH,
            scoring='accuracy', 
            cv=SEARCH_CV,
            n_jobs=-1,
            random_state=42,
            verbose=0
        )
        
        try:
            search.fit(X_curr, y_curr)
        except Exception as e:
            print(f"Skipping {model_name}: {e}")
            continue
            
        # 2. Benchmark Best Model
        start_time = time.time()
        y_pred_cv = cross_val_predict(
            search.best_estimator_, 
            X_curr, 
            y_curr, 
            cv=FINAL_CV, 
            n_jobs=-1
        )
        training_time = time.time() - start_time
        
        # 3. Calculate Metrics (Using your custom function)
        metrics = calculate_classification_metrics(
            y_curr, 
            y_pred_cv, 
            model_name, 
            search.best_params_,
            training_time
        )
        metrics['Scenario'] = scenario_name
        history_master.append(metrics)
        
        # Track Winner (by Accuracy)
        if metrics['Accuracy'] > scenario_best_score:
            scenario_best_score = metrics['Accuracy']
            scenario_winner = f"{model_name} (Acc: {metrics['Accuracy']:.4f})"

    print(f"🏆 Winner: {scenario_winner}")

# %% [markdown]
# **Export to CSV**

# %%
print("\n💾 PROCESSING RESULTS & SAVING CSV...")
df_results = pd.DataFrame(history_master)

# Expand "Best Params" dictionary into columns
if 'Best Params' in df_results.columns:
    params_df = df_results['Best Params'].apply(pd.Series).add_prefix('param_')
    df_results = pd.concat([df_results.drop(columns=['Best Params']), params_df], axis=1)

# Define column order matching your metrics function keys
# Note: "Pilot Strategy" is used here because your function returns that key
main_cols = [
    'Scenario', 'Pilot Strategy', 
    'Accuracy', 'Bal. Acc.', 'F1 (W)', 'Precision', 'Recall', 'MCC', 
    'Time (s)'
]

# Ensure columns exist before selecting
existing_main = [c for c in main_cols if c in df_results.columns]
param_cols = [c for c in df_results.columns if c.startswith('param_')]

df_final = df_results[existing_main + param_cols]

csv_filename = "CSV/baseModels_classification_metrics.csv"
df_final.to_csv(csv_filename, index=False)

print(f"✅ Saved to {csv_filename}")
print(df_final[['Scenario', 'Pilot Strategy', 'Accuracy', 'MCC']].head())

# %% [markdown]
# ### Evaluation base Models Metrics 

# %%
# ==============================================================================
#  1. LOAD DATA
# ==============================================================================
def load_data():
    try:
        # Load the Classification Benchmark CSV
        df = pd.read_csv("CSV/baseModels_classification_metrics.csv")
        
        # RENAME 'Model' to 'Pilot Strategy' if needed (standardizing names)
        if 'Model' in df.columns:
            df.rename(columns={'Model': 'Pilot Strategy'}, inplace=True)
        
        # Sort by Scenario and Accuracy for better plotting consistency
        # We use Accuracy as the primary sorting metric here
        df.sort_values(by=['Scenario', 'Accuracy'], ascending=[True, False], inplace=True)
        
        return df
    except FileNotFoundError:
        print("❌ Error: 'CSV/baseModels_classification_metrics.csv' not found.")
        return None

# ==============================================================================
#  2. PLOTTING FUNCTION
# ==============================================================================
def create_dashboard(df):
    # Set global theme
    sns.set_theme(style="whitegrid", font_scale=1.1)
    
    # Create 2x2 Grid
    fig, axes = plt.subplots(2, 2, figsize=(30, 20))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)
    
    # Title
    fig.suptitle('📊 Standard Classification Models Benchmark', fontsize=22, weight='bold', y=0.94)

    # --- 1. ACCURACY ---
    ax1 = axes[0, 0]
    sns.barplot(
        data=df, 
        x='Scenario', 
        y='Accuracy', 
        hue='Pilot Strategy', 
        palette='viridis', 
        ax=ax1
    )
    ax1.set_title('Accuracy Score - Higher is Better', fontsize=14, weight='bold')
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel('')
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0, fontsize=9)

    # --- 2. F1 SCORE (Weighted) ---
    ax2 = axes[0, 1]
    sns.barplot(
        data=df, 
        x='Scenario', 
        y='F1 (W)', 
        hue='Pilot Strategy', 
        palette='viridis', 
        ax=ax2
    )
    ax2.set_title('F1 Score (Weighted) - Higher is Better', fontsize=14, weight='bold')
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel('')
    ax2.legend().remove() # Remove legend (redundant)
    
    # --- 3. MCC (Matthews Correlation Coefficient) ---
    # MCC is often considered the most informative single metric
    ax3 = axes[1, 0]
    sns.barplot(
        data=df, 
        x='Scenario', 
        y='MCC', 
        hue='Pilot Strategy', 
        palette='viridis', 
        ax=ax3
    )
    ax3.set_title('Matthews Correlation Coefficient (MCC) - Higher is Better', fontsize=14, weight='bold')
    ax3.set_xlabel('')
    # MCC can technically be negative, but usually 0 to 1 for decent models
    ax3.set_ylim(-0.1, 1.05) 
    ax3.legend().remove() 

    # --- 4. TRAINING TIME ---
    ax4 = axes[1, 1]
    sns.barplot(
        data=df,
        y='Scenario',         
        x='Time (s)',         
        hue='Pilot Strategy',       
        palette='viridis',
        errorbar=None,              
        ax=ax4
    )

    ax4.set_title('Training Time per Model and Scenario', fontsize=14, weight='bold')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Scenario')
    ax4.grid(True, axis='x', ls="--", linewidth=0.5)
    ax4.legend(bbox_to_anchor=(1.02, 1), loc='upper left')

    # Save and Show
    filename = 'visualization/baseModels_classification_metrics.png'
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✅ Dashboard saved to '{filename}'")
    plt.show()

# ==============================================================================
#  3. RUN
# ==============================================================================
if __name__ == "__main__":
    df = load_data()
    if df is not None:
        create_dashboard(df)

# %%
# ==============================================================================
#  1. DATA PREPARATION (CLASSIFICATION VERSION)
# ==============================================================================
def get_clean_winners():
    try:
        # Load Classification CSV
        df = pd.read_csv("CSV/baseModels_classification_metrics.csv")
    except FileNotFoundError:
        print("❌ Error: 'CSV/baseModels_classification_metrics.csv' not found.")
        return None

    # Find Winners based on ACCURACY
    # (You can change 'Accuracy' to 'F1 (W)' or 'MCC' if you prefer those metrics)
    winner_indices = df.groupby('Scenario')['Accuracy'].idxmax()
    winners = df.loc[winner_indices].copy()
    
    # Param columns
    param_cols = [c for c in df.columns if c.startswith('param_')]
    
    # Process each row
    table_data = []
    
    for _, row in winners.iterrows():
        # 1. Format Model & Accuracy (Col 2)
        # Display: "XGBoost\n(Acc: 0.9512)"
        model_str = f"{row['Pilot Strategy']}\n(Acc: {row['Accuracy']:.4f})"
        
        # 2. Format Parameters (Col 3)
        valid_params = []
        for col in param_cols:
            val = row[col]
            if pd.notna(val) and str(val) != 'nan':
                key = col.replace('param_', '')
                # Format floats nicely
                val_str = f"{val:.4g}" if isinstance(val, float) else str(val)
                valid_params.append(f"{key}={val_str}")
        
        # Join and Wrap Text
        raw_param_str = ", ".join(valid_params)
        # Wrap text every 90 characters so it fits in the wide column
        wrapped_param_str = "\n".join(textwrap.wrap(raw_param_str, width=90))
        
        table_data.append([
            row['Scenario'], 
            model_str, 
            wrapped_param_str
        ])
        
    return pd.DataFrame(table_data, columns=["Scenario", "Winner & Score", "Best Parameters"])

# ==============================================================================
#  2. PLOTTING
# ==============================================================================
def plot_custom_table(df):
    if df is None: return

    # Adjust figure size based on content
    # Height = Header + (Rows * Height_Multiplier)
    fig_height = 2 + (len(df) * 1.2) 
    fig, ax = plt.subplots(figsize=(16, fig_height)) 
    
    ax.axis('off')

    # Define Column Widths (Sum should be close to 1.0)
    # Col 1 (Scenario): 15%
    # Col 2 (Model):    20%
    # Col 3 (Params):   65%
    widths = [0.15, 0.20, 0.65]

    # Create Table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='left',
        loc='center',
        colWidths=widths
    )

    # Styling
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 4) # Make rows taller to fit wrapped text

    # Apply specific styles to cells
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#cccccc')
        cell.set_linewidth(1)
        
        # Header Row
        if row == 0:
            cell.set_text_props(weight='bold', color='white', size=12)
            cell.set_facecolor('#2c3e50') # Dark Blue/Grey
            cell.set_height(0.15)
            cell.set_text_props(horizontalalignment='center', verticalalignment='center')
        else:
            # Body Rows
            cell.set_text_props(verticalalignment='center')
            cell.set_text_props(horizontalalignment='left')
            
            # Alternating Row Colors
            if row % 2 == 0:
                cell.set_facecolor('#f9f9f9')
            else:
                cell.set_facecolor('#ffffff')

            # Center the Scenario and Model columns (0 and 1)
            if col in [0, 1]:
                cell.set_text_props(horizontalalignment='center')
                
            # Bold the Winner Name (Col 1)
            if col == 1:
                cell.set_text_props(weight='bold', color='#2e7d32') # Green

    plt.title("base models Winning Classification", fontsize=18, weight='bold', y=0.98)
    
    filename = "visualization/baseModels_classification_winners_table.png"
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"✅ Table saved as '{filename}'")
    plt.show()

# ==============================================================================
#  3. EXECUTION
# ==============================================================================
if __name__ == "__main__":
    df = get_clean_winners()
    plot_custom_table(df)

# %% [markdown]
# ## Benchmark ( RLT VS BaseModels )
# **we will take the best RLT that performed in both scenarios and compare it with the best base model performence**

# %% [markdown]
# ### Regression
# 

# %% [markdown]
# **Real scenarios DataSet**

# %%
dataset_names_reg = ["AutoMPG","crime","concrete","energy_cooling_load","energy_heating_load"]  

# %% [markdown]
# **Best RLT Modell ( Random Forest )** 

# %%
rlt_regression = RLT(n_jobs=-1, 
              model="regression",
              split_gen ="random",
              resample_prob=0.9,
              reinforcement = True,
              protect=2,
              pilot_model = "random_forest",
              nsplit =1 ,
              nmin=20,
              muting=-1,
              mtry=5,
              combsplit=1,
              alpha=0.05,
            )

# %% [markdown]
# **Best BaseModel ( XGBoost )**

# %%
BaseModel_regression = XGBRegressor(
                random_state=42, 
                n_jobs=-1, 
                n_estimators=300,
                min_sample_leaf=1,
                max_depth = 6,
                subsample=1,
                learning_rate=0.05,
                colsample_bytree=1
            ) 

# %%


# Placeholder for metrics
metrics_list = []

# Loop over regression datasets
for dataset in dataset_names_reg:  # <-- list of regression dataset names
    # ---------------------------
    # Load dataset
    # ---------------------------
    X_train = pd.read_csv(f"datasets/regression/{dataset}/X_train_data.csv")
    X_test  = pd.read_csv(f"datasets/regression/{dataset}/X_test_data.csv")

    y_train = pd.read_csv(f"datasets/regression/{dataset}/y_train_data.csv").values.ravel()
    y_test  = pd.read_csv(f"datasets/regression/{dataset}/y_test_data.csv").values.ravel()
    
    # ============================
    # Train & evaluate RLT model
    # ============================
    start_time = time.time()
    rlt_regression.fit(X_train, y_train)
    y_pred_rlt = rlt_regression.predict(X_test)
    rlt_time = time.time() - start_time

    metrics1 = calculate_detailed_metrics_reg(
        y_true=y_test, 
        y_pred=y_pred_rlt, 
        model_name="RLT", 
        params=rlt_clf.get_params(), 
        training_time=rlt_time
    )
    metrics1['dataset_name'] = dataset
    metrics_list.append(metrics1)

    # ============================
    # Train & evaluate XGB model
    # ============================
    start_time = time.time()
    BaseModel_regression.fit(X_train, y_train)
    y_pred_xgb = BaseModel_regression.predict(X_test)
    xgb_time = time.time() - start_time

    metrics2 = calculate_detailed_metrics_reg(
        y_true=y_test, 
        y_pred=y_pred_xgb, 
        model_name="XGBRegressor", 
        params=BaseModel_regression.get_params(), 
        training_time=xgb_time
    )
    metrics2['dataset_name'] = dataset
    metrics_list.append(metrics2)

# ============================
# Create comparison DataFrame
# ============================
metrics_df = pd.DataFrame(metrics_list)
print(metrics_df)
metrics_df.to_csv("CSV/all_regression_datasets_metrics_rlt(rf)VSXGB.csv", index=False)

# Set style
sns.set_style("whitegrid")

# Melt metrics_df for easier plotting (optional if Pilot Strategy is already present)
# But we can directly use metrics_df

# Create vertical subplots (2 rows, 1 column)
fig, axes = plt.subplots(2, 1, figsize=(16, 12))  # Taller figure for vertical layout
fig.suptitle("Regression Model Comparison Across Datasets", fontsize=18)

# ========================
# R2 Score Comparison
# ========================
sns.barplot(
    x='dataset_name', 
    y='R2', 
    hue='Pilot Strategy', 
    data=metrics_df, 
    ax=axes[0],
    palette="tab10"
)
axes[0].set_title("R2 Score")
axes[0].set_xlabel("Dataset")
axes[0].set_ylabel("R2")
axes[0].legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')

# ========================
# RMSE Comparison
# ========================
sns.barplot(
    x='dataset_name', 
    y='RMSE', 
    hue='Pilot Strategy', 
    data=metrics_df, 
    ax=axes[1],
    palette="tab10"
)
axes[1].set_title("RMSE")
axes[1].set_xlabel("Dataset")
axes[1].set_ylabel("RMSE")
axes[1].legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout(rect=[0, 0, 0.85, 0.95])
plt.show()

# %% [markdown]
# **Interpretation:**  
# 
# RLT captures most of the variance in the data and remains highly competitive, particularly on low-to-medium complexity datasets.
# The results demonstrate that **Reinforced Linear Trees (RLT)** are a strong and competitive alternative to gradient boosting methods:
# 
# - **Outperforms XGB on AutoMPG and Crime**
# - **Comparable performance across most datasets**
# - **Lower median and maximum errors in several cases**
# - **Greater interpretability due to linear leaves and pilot-guided splits**

# %% [markdown]
# ### Classification

# %% [markdown]
# **Real scenarios DataSet**

# %%
dataset_names_clf = ["HCV","wdbc","sonar","sms","car"]  

# %% [markdown]
# **Best RLT Modell ( Decision_tree )** 

# %%
rlt_clf = RLT(n_jobs=-1, 
              model="classification",
              split_gen ="random",
              resample_prob=0.7,
              reinforcement = True,
              protect=2,
              pilot_model = "decision_tree",
              nsplit =1 ,
              nmin=20,
              muting=-1,
              mtry=5,
              combsplit=1,
              alpha=0.05,
              ntrees=50
            )

# %% [markdown]
# **Best BaseModel ( XGBoost )**

# %%
BaseModel_clf = XGBClassifier(random_state=42, 
                n_jobs=-1, 
                verbosity=0, 
                use_label_encoder=False,
                max_depth=6,
                n_estimators=300,
                subsample=0.8,
                learning_rate=0.05,
                colsample_bytree=1  
            ) 

# %%

# Placeholder for metrics
metrics_list = []

# Dictionary to store confusion matrices per dataset per model
conf_matrix_dict = {}

for dataset in dataset_names_clf: 
    X_train = pd.read_csv(f"datasets/classification/{dataset}/X_train_data.csv")
    X_test  = pd.read_csv(f"datasets/classification/{dataset}/X_test_data.csv")

    y_train = pd.read_csv(f"datasets/classification/{dataset}/y_train_data.csv").values.ravel()
    y_test  = pd.read_csv(f"datasets/classification/{dataset}/y_test_data.csv").values.ravel()
    
    
    
    
    print(f"unique classesfor {dataset} :", len(np.unique(y_train)))  # number of distinct classes

    # ============================
    # Train & evaluate RLT model
    # ============================
    
    BaseModel_clf = XGBClassifier(random_state=42, 
                n_jobs=-1, 
                verbosity=0, 
                use_label_encoder=False,
                max_depth=6,
                n_estimators=300,
                subsample=0.8,
                learning_rate=0.05,
                colsample_bytree=1  
            ) 

    start_time = time.time()
    rlt_clf.fit(X_train, y_train)
    y_pred_rlt = rlt_clf.predict(X_test)
    rlt_time = time.time() - start_time

    metrics1 = calculate_classification_metrics(
        y_true=y_test, 
        y_pred=y_pred_rlt, 
        model_name="RLT", 
        params=rlt_clf.get_params(), 
        training_time=rlt_time
    )
    metrics1['dataset_name'] = dataset
    metrics_list.append(metrics1)

    # Store confusion matrix
    conf_matrix_dict.setdefault(dataset, {})['RLT'] = confusion_matrix(y_test, y_pred_rlt)

    # ============================
    # Train & evaluate XGB model
    # ============================
    start_time = time.time()
    BaseModel_clf.fit(X_train, y_train)
    y_pred_xgb = BaseModel_clf.predict(X_test)
    xgb_time = time.time() - start_time
    
    metrics2 = calculate_classification_metrics(
        y_true=y_test, 
        y_pred=y_pred_xgb, 
        model_name="XGBClassifier", 
        params=BaseModel_clf.get_params(), 
        training_time=xgb_time
    )
    metrics2['dataset_name'] = dataset
    metrics_list.append(metrics2)

    # Store confusion matrix
    conf_matrix_dict[dataset]['XGB'] = confusion_matrix(y_test, y_pred_xgb)

# ============================
# Create comparison DataFrame
# ============================
metrics_df = pd.DataFrame(metrics_list)
print(metrics_df)
metrics_df.to_csv("CSV/all_classification_datasets_metrics_rlt(dt)VSXGB.csv", index=False)


# ============================
# Example: Plot confusion matrices
# ============================
sns.set_style("whitegrid")

for dataset in dataset_names_clf:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Confusion Matrices - {dataset}", fontsize=16)
    
    for i, model in enumerate(['RLT', 'XGB']):
        cm = conf_matrix_dict[dataset][model]
        sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", ax=axes[i])
        axes[i].set_title(model)
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

# %%
sns.set_style("whitegrid")
palette = "Set2"

# Create a figure with 4 subplots: 3 vertical stacked + 1 horizontal below or aside
fig, axes = plt.subplots(4, 1, figsize=(10, 14))  # 4 rows, 1 column
fig.subplots_adjust(hspace=0.4)

# ========================
# Accuracy
# ========================
sns.barplot(
    x="dataset_name", y="Accuracy", hue="Pilot Strategy", 
    data=metrics_df, ax=axes[0], palette=palette
)
axes[0].set_title("Accuracy Comparison")
axes[0].set_xlabel("")
axes[0].set_ylabel("Accuracy")
axes[0].legend(title="Model", loc="lower left")

# ========================
# Recall
# ========================
sns.barplot(
    x="dataset_name", y="Recall", hue="Pilot Strategy", 
    data=metrics_df, ax=axes[1], palette=palette
)
axes[1].set_title("Recall Comparison")
axes[1].set_xlabel("")
axes[1].set_ylabel("Recall")
axes[1].legend_.remove()  # Remove redundant legend

# ========================
# F1 Score
# ========================
sns.barplot(
    x="dataset_name", y="F1 (W)", hue="Pilot Strategy", 
    data=metrics_df, ax=axes[2], palette=palette
)
axes[2].set_title("F1 Score Comparison")
axes[2].set_xlabel("Dataset")
axes[2].set_ylabel("F1 Score")
axes[2].legend_.remove()

# ========================
# Training Time (Horizontal)
# ========================
sns.barplot(
    x="Time (s)", y="dataset_name", hue="Pilot Strategy",
    data=metrics_df, ax=axes[3], palette=palette, orient="h"
)
axes[3].set_title("Training Time Comparison")
axes[3].set_xlabel("Time (s)")
axes[3].set_ylabel("Dataset")
axes[3].legend(title="Model", loc="best")

plt.tight_layout()
plt.show()


# %% [markdown]
# **Conclusion**
# 
# - **RLT outperforms XGB**:
#   - WDBC
#   - HCV
# - **XGBClassifier outperforms RLT**:
#   - Sonar
#   - SMS
#   - Car
# - **Comparable performance**:
#   - None (clear winner exists per dataset)
# 
# The results demonstrate that **Reinforced Linear Trees (RLT)** are a strong and interpretable classifier for well-structured datasets, offering competitive accuracy and MCC values.
# 


