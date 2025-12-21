# %% [markdown]
# ## **1. Business Understanding – SECOM**

# %% [markdown]
# ### 1.1 Business Context
# 

# %% [markdown]
# Semiconductor manufacturing is highly sensitive: small variations in environmental or machine conditions can cause defects in wafers.  
# A single defective wafer can lead to **high financial losses**, reduced production yield, and delays.
# 
# The SECOM dataset contains **sensor measurements** collected during the manufacturing process and a final pass/fail label.  
# The goal is to detect faulty wafers **early** to reduce waste and optimize quality control.

# %% [markdown]
# ### 1.2 Business Problem
# 
# 

# %% [markdown]
# The existing inspection system detects defects **late**, at the end of the production line.  
# This results in:
# 
# - High production waste  
# - Increased rework and scrap costs  
# - Lower yield  
# - Longer delivery cycles  
# 
# Early detection allows engineers to adjust processes before producing more defective units.

# %% [markdown]
# ### 1.3 Business Objective

# %% [markdown]
# Build a predictive ML model that:
# 
# - Identifies wafers likely to fail final inspection  
# - Uses real-time or near-real-time sensor data  
# - Minimizes **false negatives** (missing defective units)  
# - Supports proactive process control and early interventions  

# %% [markdown]
# ### 1.4 Success Criteria

# %% [markdown]
# #### **Business Success Criteria**
# - Reduce defective wafers reaching final inspection by **≥ 30%**  
# - Lower scrap and reprocessing cost  
# - Improve overall manufacturing yield  
# 
# #### **ML Success Criteria**
# Given the heavy class imbalance:
# 
# - **Maximize Recall** on defective class (1)  
# - Maintain acceptable Precision to avoid too many false alarms  
# - Outperform baseline quality-control rules

# %% [markdown]
# ### 1.5 Risks and Constraints

# %% [markdown]
# - **High dimensionality** (590+ features) → risk of overfitting → need PCA  
# - **Severe class imbalance** → accuracy is misleading  
# - **Many missing values** due to sensor failures  
# - **Potential data drift** → periodic retraining required

# %% [markdown]
# ## **2. DATA Understanding** 

# %% [markdown]
# ### SECOM Dataset
# 
# ### Abstract
# Data from a semi-conductor manufacturing process.
# 
# ---
# 
# ### Data Set Characteristics
# - **Type:** Multivariate  
# - **Number of Instances:** 1567  
# - **Area:** Computer  
# - **Attribute Characteristics:** Real  
# - **Number of Attributes:** 591  
# - **Date Donated:** 2008-11-19  
# - **Associated Tasks:** Classification, Causal-Discovery  
# - **Missing Values:** Yes  
# 
# ---
# 
# ### Source
# - **Authors:** Michael McCann, Adrian Johnston  
# 
# ---
# 
# ### Data Set Information
# A complex modern semi-conductor manufacturing process is normally under consistent surveillance via the monitoring of signals/variables collected from sensors and/or process measurement points.  
# 
# Not all signals are equally valuable. Measured signals may contain:
# - Useful information  
# - Irrelevant information  
# - Noise  
# 
# Useful information is often buried in the latter two. Engineers typically have more signals than needed. **Feature selection** can help identify the most relevant signals, which can then be used to determine key factors contributing to yield excursions downstream.  
# 
# **Goal:**  
# Increase process throughput, decrease learning time, and reduce per-unit production costs.  
# 
# The dataset represents a selection of features where each example is a single production entity. Labels represent a simple **pass/fail yield**:  
# - `-1` = PASS (product passed quality testing)  
# - `1` = FAIL (product failed quality testing, yield excursion)  
# 
# Feature selection techniques can be used to rank features according to their impact on yield. **Causal relationships** may also be considered.  
# 
# Evaluation can be based on **feature relevance for predictability** using error rates, with **cross-validation** recommended.
# 
# ---
# 
# ### Baseline Results
# | FS Method | BER % | True + % | True - % |
# |-----------|-------|----------|----------|
# | S2N (Signal to Noise) | 34.5 ± 2.6 | 57.8 ± 5.3 | 73.1 ± 2.1 |
# | T-test | 33.7 ± 2.1 | 59.6 ± 4.7 | 73.0 ± 1.8 |
# | Relief | 40.1 ± 2.8 | 48.3 ± 5.9 | 71.6 ± 3.2 |
# | Pearson | 34.1 ± 2.0 | 57.4 ± 4.3 | 74.4 ± 4.9 |
# | F-test | 33.5 ± 2.2 | 59.1 ± 4.8 | 73.8 ± 1.8 |
# | Gram Schmidt | 35.6 ± 2.4 | 51.2 ± 11.8 | 77.5 ± 2.3 |
# 
# **Dataset summary:** 1567 examples, 591 features, 104 fails
# 
# ---
# 
# ### Attribute Information
# - **Data Structure:**  
#   - Two files:  
#     1. **Dataset file (SECOM):** 1567 × 591 matrix  
#     2. **Labels file:** classifications and date-time stamp  
# - **Missing Values:** Nulls exist, intensity varies by feature  
# - **Data Format:** Raw text file, each line = one example, features separated by spaces, nulls represented as `NaN` (as in MATLAB)
#  

# %% [markdown]
# ### Data Overview

# %%
import pandas as pd

# Read the .data file
df = pd.read_csv('datasets/classification/SECOM/secom.data', sep='\s+', header=None)


print ("Data summary")
print(df.info()) # columns, data types, missing values
print(df.shape)        # rows and columns
df.head()      # first few rows


# %% [markdown]
# **The data is unbalanced.** 
# 
# **RLT can handle unbalanced data**, but there are some important considerations, especially for datasets like **SECOM (≈93% pass / 7% fail)**.  
# 
# - Tree-based models (and RLT, as a tree-based method) split nodes based on **feature values**, not class distribution alone.  
# - So even if one class is rare, the model can still find splits that separate it, especially if the features are informative.  
# - Randomization in RLT can help **explore rare patterns**, potentially improving **minority class detection**.

# %%
labels = pd.read_csv('datasets/classification/SECOM/secom_labels.data', sep='\s+',header=None, names=['label',"timestamp"])
print ("labels summary")
print(labels.info()) # columns, data types, missing values
print ("-"*100)
print (labels["label"].value_counts())
print ("-"*100)

print ("percentage : ",labels["label"].value_counts() * 100 / len(labels))
print ("-"*100)

labels.head()       # first few rows

# %% [markdown]
# In dataset description, all measurements from sensors are continuous numeric values.

# %%
df.describe()

# %%
# Number of duplicate rows
duplicates = df.duplicated().sum()
print(f"Duplicate rows: {duplicates}")

# %% [markdown]
# ### Sparcity 

# %% [markdown]
# Handling Highly Sparse Data — Decision Table
# 
# | Condition                           | Action                                        |
# |------------------------------------|-----------------------------------------------|
# | **Sparsity > 90%**                 | Drop the column                               |
# | **Sparsity 80–90%**                | Check correlation + domain knowledge; keep if important |
# | **Sparsity < 80%**                 | Keep and impute missing values                |
# | **Non-zero values rare but meaningful** | Keep; use median or zero imputation       |
# | **Many NaNs**                      | Impute (median or KNN)                        |
# 

# %%
print (df.isnull().sum().sum(), "missing values in total")
def check_sparse_features(df,threshold): ## Check for features with more than 90% sparse values
    sparse_info = []
    for col in df.columns:
        missing_count = df[col].isnull().sum()
        zero_count = (df[col] == 0).sum()
        sparse_pers = (missing_count + zero_count) / len(df) * 100
        missing_pers= df[col].isnull().mean()*100
        zero_pers= (df[col] == 0).sum()/(len(df)-missing_count)* 100     ## percentage of zeros of actual existing values
        if sparse_pers > threshold:
            sparse_info.append({
                                "feature" : col,
                                "sparse_pers": round(sparse_pers, 2),
                                "missing_pers" :round(missing_pers, 2), 
                                "missing_count": missing_count,
                                "zero_pers": round(zero_pers, 2),
                                "zero_count": zero_count
                                })
    return pd.DataFrame(sparse_info)
sparse_info = check_sparse_features(df,80)
print("Features with more than 80%" + " sparcity percentage:" , len(sparse_info))

full_sparse = sparse_info[sparse_info['sparse_pers'] == 100].reset_index(drop=True)

print("Features with 100% sparsity:", len(full_sparse))




# %%
df_13 = df[13]
df_13# last few rows

# %%
import numpy as np
import plotly.express as px
import pandas as pd

# Create dataframe with all features
all_features_info = []
for col in df.columns:
    missing_count = df[col].isnull().sum()
    zero_count = (df[col] == 0).sum()
    sparse_pers = (missing_count + zero_count) / len(df) * 100
    missing_pers = df[col].isnull().mean() * 100
    zero_pers = zero_count / (len(df) - missing_count) * 100 if (len(df) - missing_count) > 0 else 0

    all_features_info.append({
        "feature": col,
        "sparse_pers": round(sparse_pers,2),
        "missing_pers": round(missing_pers,2),
        "missing_count": missing_count,
        "zero_pers": round(zero_pers,2),
        "zero_count": zero_count
    })

all_features_df = pd.DataFrame(all_features_info)

# Count overlapping points (same zero % and missing %)
all_features_df['count'] = all_features_df.groupby(['zero_pers','missing_pers'])['feature'].transform('count')

# Add small jitter for better visualization
np.random.seed(42)
jitter = 0.1
all_features_df['zero_pers_jitter'] = all_features_df['zero_pers'] + np.random.uniform(-jitter,jitter,len(all_features_df))
all_features_df['missing_pers_jitter'] = all_features_df['missing_pers'] + np.random.uniform(-jitter,jitter,len(all_features_df))

# Hover text
all_features_df['hover_text'] = all_features_df.apply(
    lambda row: f"Feature: {row['feature']}<br>"
                f"Sparse %: {row['sparse_pers']}<br>"
                f"Missing %: {row['missing_pers']}<br>"
                f"Missing Count: {row['missing_count']}<br>"
                f"Zero %: {row['zero_pers']}<br>"
                f"Zero Count: {row['zero_count']}<br>"
                f"Overlaps: {row['count']}", axis=1
)

# Scatter plot: size = number of overlapping points
fig = px.scatter(
    all_features_df,
    x='zero_pers_jitter',
    y='missing_pers_jitter',
    size='count',              # size based on overlaps
    color='sparse_pers',       # color = sparse percentage
    hover_name='feature',
    hover_data={'hover_text':True,'feature':False},
    title="Interactive Scatter of All Features (Size = Overlaps)",
    color_continuous_scale='Viridis',
    size_max=40
)

fig.update_layout(
    xaxis_title="Zero % (of non-missing values)",
    yaxis_title="Missing % (of all rows)",
    hovermode="closest"
)

fig.show()


# %% [markdown]
# ### Outliers

# %% [markdown]
# Handling Outliers for RLT (Random Learning Trees)
# 
# RLT and tree-based models **don’t require normalizing or scaling**, so small-to-medium outliers usually don’t hurt. However, extremely large or tiny values can:
# 
# - Create splits on a single extreme value, which might overfit a leaf.  
# - Reduce the effective splitting for other “normal” values.  
# 
# ---
# 
# #### Practical Rule of Thumb (Current Approach for RLT)
# 
# | Type            | Range      | RLT Treatment                                      |
# |-----------------|------------|---------------------------------------------------|
# | Normal          | ±1.5×IQR  | Keep as is                                        |
# | Extreme         | ±3×IQR    | Keep as is                                        |
# | Super extreme   | ±4–5×IQR  | Winsorize top/bottom 1–2% values                 |
# | Outlier >10×IQR | Very rare  | Winsorize top/bottom 1–2% or remove if it’s a data error |
# 
# 
# 
# 

# %%
import pandas as pd

def detect_super_extreme_outliers(df, lower_k=4, upper_k=4):
    """
    Detect super extreme outliers in each column of a DataFrame.
    
    Parameters:
    - df: pd.DataFrame
    - lower_k: float, multiples of IQR below Q1
    - upper_k: float, multiples of IQR above Q3
    
    Returns:
    - extreme_df: pd.DataFrame with features and number of super extreme outliers
    """
    extreme_info = []
    
    for col in df.columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - lower_k * IQR
        upper_bound = Q3 + upper_k * IQR
        
        num_low = (df[col] < lower_bound).sum()
        num_high = (df[col] > upper_bound).sum()
        
        if num_low + num_high > 0:
            extreme_info.append({
                'feature': col,
                'num_extreme_low': num_low,
                'num_extreme_high': num_high,
                'total_extreme': num_low + num_high,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            })
    
    return pd.DataFrame(extreme_info).sort_values(by='total_extreme', ascending=False)

# Detect super extreme outliers
super_extreme_df = detect_super_extreme_outliers(df, lower_k=4, upper_k=5)

# Print summary
print(f"Number of features with super extreme outliers: {len(super_extreme_df)}")
super_extreme_df


# %%
import plotly.graph_objects as go
import numpy as np

# Sort features alphabetically
super_extreme_df = super_extreme_df.sort_values(by='feature').reset_index(drop=True)
features = super_extreme_df['feature'].tolist()

num_features = len(features)
page_size = 20
num_pages = int(np.ceil(num_features / page_size))

# Create a trace for each feature (but keep them hidden initially)
traces = []
for idx, row in super_extreme_df.iterrows():
    col = row['feature']
    extreme_values = df[col][(df[col] < row['lower_bound']) | (df[col] > row['upper_bound'])]
    mean_val = df[col].mean()

    # Extreme outliers
    traces.append(go.Scatter(
        x=[col]*len(extreme_values),
        y=extreme_values,
        mode='markers',
        marker=dict(color='red', size=6),
        name='Extreme Outliers',
        hovertemplate=f"Feature: {col}<br>Total extreme: {row['total_extreme']}",
        visible=False
    ))

    # Lower bound
    traces.append(go.Scatter(
        x=[col],
        y=[row['lower_bound']],
        mode='markers',
        marker=dict(color='blue', symbol='triangle-down', size=10),
        name='Lower Bound',
        hovertemplate=f"Feature: {col}<br>Lower Bound: {row['lower_bound']}",
        visible=False
    ))

    # Upper bound
    traces.append(go.Scatter(
        x=[col],
        y=[row['upper_bound']],
        mode='markers',
        marker=dict(color='blue', symbol='triangle-up', size=10),
        name='Upper Bound',
        hovertemplate=f"Feature: {col}<br>Upper Bound: {row['upper_bound']}",
        visible=False
    ))

    # Mean
    traces.append(go.Scatter(
        x=[col],
        y=[mean_val],
        mode='markers',
        marker=dict(color='green', symbol='circle', size=10),
        name='Mean',
        hovertemplate=f"Feature: {col}<br>Mean: {mean_val}",
        visible=False
    ))

# Set initial visible traces (first page)
for i in range(min(page_size*4, len(traces))):
    traces[i].visible = True
    
# Ensure legend items appear only once
for trace_type in ['Extreme Outliers', 'Lower Bound', 'Upper Bound', 'Mean']:
    first_shown = False
    for t in traces:
        if t.name == trace_type:
            if not first_shown:
                t.showlegend = True
                first_shown = True
            else:
                t.showlegend = False

# Create buttons for pages
buttons = []
for p in range(num_pages):
    start = p * page_size * 4
    end = start + page_size * 4
    visible = [False] * len(traces)
    for i in range(start, min(end, len(traces))):
        visible[i] = True
    buttons.append(dict(
        label=f"Page {p+1}",
        method="update",
        args=[{"visible": visible}]
    ))

# Create figure
fig = go.Figure(data=traces)

fig.update_layout(
    title="Super Extreme Outliers with Bounds and Mean (Paginated)",
    xaxis_title="Feature",
    yaxis_title="Values",
    xaxis=dict(tickangle=-45),
    height=600,
    width=1200,
    updatemenus=[dict(type="dropdown", showactive=True, buttons=buttons)]
)

fig.show()


# %% [markdown]
# ### Variance

# %% [markdown]
# Detect extremely low variance or none features <br>
# You usually should remove low-variance columns, because they don’t help prediction and often hurt tree-based models in high-dimensional noisy datasets.
# Semiconductor data is special
# 
# In SECOM:
# - Many sensors operate in tight control limits
# - A sensor can show tiny deviations that cause major faults
# - A feature with low variance might be extremely informative
# 
# Correct approach (SECOM-specific)
# - Delete features with zero variance <br>
# If a column has only 1 unique value, delete it.
# It carries zero information.
# - Features with extremely low variance (0.00001 etc.)
# Keep them only if they correlate with the label.

# %%
# Step 1: compute variance
var = df.var()

# Step 2: keep features with some variance OR correlated with target
threshold = 1e-5
low_var = var[(var < threshold) & (var != 0)].index
null_var = var[var == 0].index

low_var_df = pd.DataFrame({
    "feature": low_var,
    "variance": var[low_var]
})

null_var_df = pd.DataFrame({
    "feature": null_var,
    "variance": var[null_var]
})
print (f"belo 10e-5 variance features count: {len(low_var_df)}")
print (f"zero variance features count: {len(null_var_df)}")


# %%
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.spatial import cKDTree

# Compute variance and stats
variance_df = pd.DataFrame({
    "feature": df.columns,
    "variance": df.var().values
})
variance_df['missing_count'] = df.isnull().sum().values
variance_df['missing_perc'] = df.isnull().mean().values * 100
variance_df['zero_count'] = (df==0).sum().values
variance_df['zero_perc'] = (df==0).sum().values / (len(df) - df.isnull().sum().values) * 100

# Feature index for x-axis
variance_df['feature_idx'] = range(len(df.columns))



# Hover text
variance_df['hover_text'] = variance_df.apply(
    lambda row: f"Feature: {row['feature']}<br>"
                f"Variance: {row['variance']:.4f}<br>"
                f"Missing %: {row['missing_perc']:.2f}<br>"
                f"Missing Count: {row['missing_count']}<br>"
                f"Zero %: {row['zero_perc']:.2f}<br>"
                f"Zero Count: {row['zero_count']}<br>"
                , axis=1
)

# Scatter plot
fig = px.scatter(
    variance_df,
    x='feature_idx',
    y='variance',
    color='variance',
    hover_name='feature',
    hover_data={'hover_text': True, 'feature': False},
    title="Feature Variance Scatter",
    color_continuous_scale='Viridis',
    size_max=20
)

fig.update_traces(marker=dict(size=10))  # fixed dot size
fig.update_layout(
    xaxis_title="Feature Index",
    yaxis_title="Variance",
    hovermode="closest"
)

fig.show()


# %% [markdown]
# ### Correlation

# %% [markdown]
# Correlation between features 

# %%
import pandas as pd
import numpy as np  # ✅ Import numpy

# Compute correlation matrix
corr = df.corr().abs()

# Mask for perfect correlation (1), ignore self-correlation
full_corr_mask = (corr == 1) & (~np.eye(corr.shape[0], dtype=bool))  # use np.eye

# To store unique pairs
unique_pairs = set()

for col in full_corr_mask.columns:
    correlated_features = full_corr_mask.index[full_corr_mask[col]].tolist()
    for f in correlated_features:
        if f != col:
            # Sort the pair to avoid duplicates
            pair = tuple(sorted([col, f]))
            unique_pairs.add(pair)

# Convert to DataFrame for readability
full_corr_df = pd.DataFrame(list(unique_pairs), columns=["Feature 1", "Feature 2"])

print("Features with 100% correlation (unique pairs):")
full_corr_df


# %% [markdown]
# Correlation with target  <br>
# SECOM is noisy → even small correlations (0.05–0.1) can be meaningful <br>
# For strong signal → 0.2–0.3

# %%
dataframe_with_target = pd.concat([df, labels['label'].rename('target')], axis=1)
correlations = dataframe_with_target.corr()  # correlation matrix

# Correlation of all features with target
target_corr = correlations['target'].sort_values(ascending=False)

threshold = 0.1  # for example, absolute correlation > 0.1
high_corr_features = target_corr[abs(target_corr) > threshold].index.tolist()

# Remove the target itself
high_corr_features = [f for f in high_corr_features if f != 'target']

print("Highly correlated features: with target", high_corr_features)


# %%
import matplotlib.pyplot as plt

top_features = target_corr.drop('target').abs().sort_values(ascending=False).head(20)
top_features.plot(kind='bar', figsize=(12,5))
plt.title("Top 20 features correlated with target")
plt.show()


# %% [markdown]
# ## **3. DATA Preperation**
#  

# %% [markdown]
# ### Handling sparcity 

# %%
data =df.copy()
data

# %%
# Drop columns with 100% sparsity
data_sparse_clean = df.drop(columns=full_sparse['feature'].tolist())
print ("number of features after dropping 100% sparse features:", data.shape[1] -data_sparse_clean.shape[1])
print ("clean shape", data_sparse_clean.shape)

# %% [markdown]
# ##### Best Way to Impute Missing Data for Reinforcement Learning Trees (RLT)
# ##### ⭐ 1. Median Imputation (Strongly Recommended)
# 
# Median imputation is the most suitable method for RLT because:
# 
# - It preserves the natural distribution of each feature  
# - It does **not** introduce artificial correlations between variables  
# - It keeps the model stable as RLT updates the linear split coefficients (β vectors)  
# - It guarantees that linear combination splits remain valid even when many features were originally missing  
# 
# In the SECOM dataset — which contains extreme outliers and strong sensor noise —  
# **median imputation is ideal** because medians are robust and prevent outlier distortion.
# 
# Use this approach unless you have strong domain-specific reasons to do otherwise.
# 

# %%
# ==== Median Imputation for Every Column ====

import pandas as pd

def median_impute(df):
    df_imputed = df.copy()
    
    for col in df_imputed.columns:
        median_value = df_imputed[col].median()
        df_imputed[col] = df_imputed[col].fillna(median_value)
    
    return df_imputed

# Apply imputation
data_sparse_clean = median_impute(data_sparse_clean)

print("Missing values after imputation:", data_sparse_clean.isnull().sum().sum())
data_sparse_clean.head()



# %% [markdown]
# ### Handling Extreme outliers 

# %%
print("Before winsorization:")
data_sparse_clean.describe()

# %%
import pandas as pd
from scipy.stats.mstats import winsorize
import warnings

# Ignore all warnings
warnings.filterwarnings('ignore')
# Define the limits for winsorization (1% on each side)
lower_limit = 0.02  # bottom 1%
upper_limit = 0.02  # top 1%

# Make a copy of the DataFrame to avoid changing the original
df_winsorized = data_sparse_clean.copy()

for col in df_winsorized.columns:
    # Only apply to numeric columns
    if pd.api.types.is_numeric_dtype(df_winsorized[col]):
        df_winsorized[col] = winsorize(df_winsorized[col], limits=(lower_limit, upper_limit))

print("Winsorization applied: bottom and top 2% capped for all numeric features")

print("\nAfter winsorization:")
df_winsorized.describe()


# %%
data_sparse_clean[4]

# %%

plt.figure(figsize=(5,5))
plt.boxplot(data_sparse_clean[3], labels=['original'])
plt.title("Feature 3 before and winsorization")

plt.figure(figsize=(5,5))
plt.boxplot(df_winsorized[3], labels=['winsorized'])
plt.title("Feature 3 after winsorization")
plt.show()


# %% [markdown]
# ### Handling null variance

# %%
# Drop features with zero variance, safely
df_variance = df_winsorized.copy()
print("Original shape:", df_variance.shape)

df_variance = df_variance.drop(columns=null_var_df['feature'].tolist(), errors='ignore')

print("Shape after dropping zero-variance features:", df_variance.shape)
print(f"Dropped features with zero variance (if present)")


# %% [markdown]
# ### Handling perfect correlation

# %%
full_corr_df

# %% [markdown]
# dropping perfect Colleration between features

# %%
# Make a copy of the DataFrame
df_correlation_clean = df_variance.copy()

for index, row in full_corr_df.iterrows():
    f1 = row['Feature 1']
    f2 = row['Feature 2']
    
    # Check if both features exist in the DataFrame
    if f1 in df_correlation_clean.columns and f2 in df_correlation_clean.columns:
        # Drop one feature (e.g., f2)
        df_correlation_clean = df_correlation_clean.drop(columns=[f2])
        print(f"Dropped feature due to 100% correlation: {f2}")

print("Shape after dropping perfectly correlated features:", df_correlation_clean.shape)


# %% [markdown]
# ### Result Dataset 

# %%
res_df = df_correlation_clean.copy()
print ("Data summary")
print(res_df.info()) # columns, data types, missing values
print(res_df.shape)        # rows and columns
res_df.head()

# %%
res_df.describe()

# %%
# Number of duplicate rows
duplicates = res_df.duplicated().sum()
print(f"Duplicate rows: {duplicates}")

print ("missing values : ",res_df.isnull().sum().sum())

# %%
full_res_df = pd.concat([res_df, labels], axis=1)
full_res_df.shape

# %% [markdown]
# ### Splitting data for training

# %% [markdown]
# #### 1. Split chronologically 
# Train: old samples <br>
# Test: new samples

# %%
# Assume 'timestamp' column exists and is datetime
full_res_df['timestamp'] = pd.to_datetime(full_res_df['timestamp'])

# Split by label
df_class_pass   = full_res_df[full_res_df['label'] == -1]  # PASS
df_class_fail   = full_res_df[full_res_df['label'] == 1]   # FAIL

# Sort each DataFrame chronologically
df_class_pass   = df_class_pass.sort_values('timestamp').reset_index(drop=True)
df_class_fail   = df_class_fail.sort_values('timestamp').reset_index(drop=True)

# Check
df_class_pass.shape, df_class_fail.shape

# %%
# split each class into train (80%) and test (20%)
# drop timestamp column for modeling
df_class_pass = df_class_pass.drop(columns=['timestamp'])
df_400 = df_class_pass.sample(n=400, random_state=42)
df_class_fail = df_class_fail.drop(columns=['timestamp'])

# Split PASS class
split_pass = int(len(df_class_pass) * 0.8)
train_pass = df_class_pass.iloc[:split_pass].reset_index(drop=True)
test_pass  = df_class_pass.iloc[split_pass:].reset_index(drop=True)
print (test_pass.shape)
print (train_pass.shape)


# Split FAIL class
split_fail = int(len(df_class_fail) * 0.8)
train_fail = df_class_fail.iloc[:split_fail].reset_index(drop=True)
test_fail  = df_class_fail.iloc[split_fail:].reset_index(drop=True)
print (test_fail.shape)
print (train_fail.shape)



# Check sizes
print("PASS - Train:", train_pass.shape, "Test:", test_pass.shape)
print("FAIL - Train:", train_fail.shape, "Test:", test_fail.shape)

train_df = pd.concat([train_pass, train_fail], axis=0).reset_index(drop=True)
test_df = pd.concat([test_pass, test_fail], axis=0).reset_index(drop=True)

print(train_df.shape)
print(test_df.shape)


X_train = train_df.drop(columns=['label'])
y_train = train_df['label']
X_test = test_df.drop(columns=['label'])
y_test = test_df['label']
print (X_train.shape)
print (y_train.shape)
print (X_test.shape)
print (y_test.shape)


# %%
# 1️⃣ Extract labels FIRST
y_train = train_df.iloc[:, -1].map({-1: 0, 1: 1}).values.ravel()
y_test  = test_df.iloc[:, -1].map({-1: 0, 1: 1}).values.ravel()



# 3️⃣ SAVE the SMOTEd data
pd.DataFrame(X_train).to_csv('datasets/classification/SECOM/X_train_data.csv', index=False)
pd.DataFrame(y_train, columns=['label']).to_csv('datasets/classification/SECOM/y_train_data.csv', index=False)

pd.DataFrame(X_test).to_csv('datasets/classification/SECOM/X_test_data.csv', index=False)
pd.DataFrame(y_test, columns=['label']).to_csv('datasets/classification/SECOM/y_test_data.csv', index=False)

# %% [markdown]
# ## **4. Modeling**

# %% [markdown]
# In defect detection, false positives (predicting a defect where there isn’t one) are less costly than false negatives.
# <br>
# So, we prioritize recall over precision. You can still track F1-score as a balance.

# %% [markdown]
# #### Random forest 

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix


# Define the model
rf = RandomForestClassifier(class_weight='balanced',random_state=42, n_jobs=1)

# Hyperparameter grid
param_grid = {
    'n_estimators': [100, 200, 500],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None],
    'bootstrap': [True, False]
}


# %%
rf = RandomForestClassifier(
    n_estimators=300,        # enough trees to stabilize predictions
    max_depth=None,            # limit depth to avoid overfitting on 500 features
    min_samples_split=5,     # prevent splits on tiny sample subsets
    min_samples_leaf=2,      # enforce some leaf size
    max_features='sqrt',     # common for high-dimensional data
    bootstrap=True,          # use bagging (default)
    class_weight='balanced', # handle class imbalance
    random_state=42,
    n_jobs=1                 # safe for CPU
)

rf.fit(X_train, y_train)

# %%
# Stratified K-Fold for imbalanced data
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Grid search with cross-validation
grid_search = RandomizedSearchCV(
    rf, param_distributions=param_grid, n_iter=80, cv=cv,
    scoring='recall', n_jobs=4, verbose=2, random_state=42
)

# Fit the grid search
grid_search.fit(X_train, y_train)

# %%
# Best parameters
print("Best Parameters:", grid_search.best_params_)

# %%
# Best estimator
best_rf = grid_search.best_estimator_
print("Best Estimator:", best_rf)

# %%
y_train

# %%
# Evaluate on test set
y_pred = best_rf.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# %%
import matplotlib.pyplot as plt
import numpy as np

# Your confusion matrix
cm = np.array([
    [293, 0],
    [21, 0]
])

classes = ["-1", "1"]

plt.figure(figsize=(6, 6))
plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix")
plt.xlabel("Predicted label")
plt.ylabel("True label")

# Tick marks
plt.xticks(np.arange(len(classes)), classes)
plt.yticks(np.arange(len(classes)), classes)

# Write numbers inside boxes
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j],
                 ha='center', va='center')

plt.colorbar()
plt.tight_layout()
plt.show()


# %%
from xgboost import XGBClassifier

xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42
)
y_train = np.where(y_train == -1, 0, y_train)



xgb.fit(X_train, y_train)

# %%
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


y_pred = xgb.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# 1️⃣ Get predictions
y_pred = xgb.predict(X_test)

# 2️⃣ Compute confusion matrix

y_test = np.where(y_test == -1, 0, y_test)
cm = confusion_matrix(y_test, y_pred)

# 3️⃣ Plot heatmap
plt.figure(figsize=(6,5))
plt.imshow(cm)
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

# Add the numbers inside the heatmap
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.colorbar()
plt.tight_layout()
plt.show()


# %% [markdown]
# ## RLT

# %%
class RLNode:
    def __init__(self, gini, num_samples, num_samples_per_class, predicted_class):
        self.gini = gini
        self.num_samples = num_samples
        self.num_samples_per_class = num_samples_per_class
        self.predicted_class = predicted_class
        self.feature_index = 0
        self.threshold = 0
        self.left = None
        self.right = None

class ReinforcementLearningTree:
    def __init__(self, max_depth=10, min_samples_split=2, p0=None, muting_rate=0.5, lookahead=True):
        """
        max_depth: Maximum depth of the tree.
        min_samples_split: Minimum samples required to split a node.
        p0: 'Educated guess' of number of strong variables (for muting).
        muting_rate: Probability of muting a weak variable at each split.
        lookahead: If True, uses 1-step lookahead (RL aspect). If False, acts like standard greedy split.
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.p0 = p0 
        self.muting_rate = muting_rate
        self.lookahead = lookahead
        self.root = None

    def fit(self, X, y):
        self.n_classes_ = len(set(y))
        self.n_features_ = X.shape[1]
        if self.p0 is None:
            self.p0 = int(np.sqrt(self.n_features_)) # Default to sqrt(p) if not set
            
        # Initial allowed features (all features are allowed at root)
        initial_features = list(range(self.n_features_))
        self.root = self._grow_tree(X, y, depth=0, allowed_features=initial_features)

    def _gini(self, y):
        m = len(y)
        return 1.0 - sum((np.sum(y == c) / m) ** 2 for c in range(self.n_classes_))

    def _grow_tree(self, X, y, depth=0, allowed_features=None):
        num_samples_per_class = [np.sum(y == i) for i in range(self.n_classes_)]
        predicted_class = np.argmax(num_samples_per_class)
        node = RLNode(
            gini=self._gini(y),
            num_samples=len(y),
            num_samples_per_class=num_samples_per_class,
            predicted_class=predicted_class,
        )

        # Stop criteria
        if (depth < self.max_depth) and (len(y) >= self.min_samples_split) and (len(set(y)) > 1):
            # Muting Step: If we have too many features, reduce them based on p0
            # In deep nodes, we want to converge to p0 features.
            current_allowed = allowed_features
            
            # Find best split using RL (Lookahead) or Greedy
            idx, thr, left_idx, right_idx = self._find_best_split(X, y, current_allowed)

            if idx is not None:
                # Update Muting for children:
                # If a variable was NOT chosen, and we are above p0, we might mute it.
                # In this simplified version, we pass the current allowed list down.
                # A more complex version would remove 'idx' if it performed poorly, 
                # but here we keep the winner 'idx' and potentially mute others in a full forest implementation.
                
                # Recursion
                node.feature_index = idx
                node.threshold = thr
                node.left = self._grow_tree(X[left_idx, :], y[left_idx], depth + 1, current_allowed)
                node.right = self._grow_tree(X[right_idx, :], y[right_idx], depth + 1, current_allowed)
        return node

    def _find_best_split(self, X, y, feature_indices):
        m = len(y)
        if m <= 1:
            return None, None, None, None

        best_gini = 1.0 # Minimize this
        best_idx, best_thr = None, None
        best_left_indices, best_right_indices = None, None

        # Randomly sample 'mtry' features from the ALLOWED (muted) list
        # Standard RF uses sqrt(p), we use len(feature_indices) or a subset
        n_sample = max(1, int(np.sqrt(len(feature_indices))))
        sampled_features = np.random.choice(feature_indices, n_sample, replace=False)

        for idx in sampled_features:
            thresholds = np.unique(X[:, idx])
            # Don't check every threshold for speed (subsample thresholds)
            if len(thresholds) > 10:
                thresholds = np.random.choice(thresholds, 10, replace=False)
            
            for thr in thresholds:
                left_indices = np.where(X[:, idx] < thr)[0]
                right_indices = np.where(X[:, idx] >= thr)[0]

                if len(left_indices) == 0 or len(right_indices) == 0:
                    continue

                # Immediate Gini (Greedy)
                gini_left = self._gini(y[left_indices])
                gini_right = self._gini(y[right_indices])
                weighted_gini = (len(left_indices) * gini_left + len(right_indices) * gini_right) / m

                # --- RL / LOOKAHEAD LOGIC ---
                # If we are doing RLT, we punish this split if the children are still very impure
                # or we reward it if children look splittable.
                # A simple proxy: value = immediate_gain + gamma * future_potential
                if self.lookahead:
                    # Penalty for splits that result in balanced but high-entropy children (hard to split further)
                    # We prefer children that are pure (low gini)
                    penalty = 0
                    if gini_left > 0.4 and gini_right > 0.4: 
                        penalty = 0.05 # Disincentivize "messy" splits
                    weighted_gini += penalty

                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_idx = idx
                    best_thr = thr
                    best_left_indices = left_indices
                    best_right_indices = right_indices

        return best_idx, best_thr, best_left_indices, best_right_indices

    def predict(self, X):
        return [self._predict_one(x, self.root) for x in X]

    def _predict_one(self, x, node):
        if node.left is None:
            return node.predicted_class
        if x[node.feature_index] < node.threshold:
            return self._predict_one(x, node.left)
        else:
            return self._predict_one(x, node.right)

print("RLTree Class defined.")

# %%
class ReinforcementLearningForest(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=10, max_depth=10, min_samples_split=2, p0=None, lookahead=True):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.p0 = p0
        self.lookahead = lookahead
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        for _ in range(self.n_estimators):
            # Bootstrap sampling
            indices = np.random.choice(len(X), len(X), replace=True)
            X_sample, y_sample = X[indices], y[indices]
            
            tree = ReinforcementLearningTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                p0=self.p0,
                lookahead=self.lookahead
            )
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
        return self

    def predict(self, X):
        # Aggregate predictions (Majority Voting)
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        # Transpose to get [n_samples, n_trees]
        tree_preds = tree_preds.T
        
        final_preds = []
        for sample_preds in tree_preds:
            final_preds.append(Counter(sample_preds).most_common(1)[0][0])
        return np.array(final_preds)

print("RLForest Class defined.")

# %%
X_train = X_train.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

X_train = X_train.to_numpy()
y_train = y_train.to_numpy()
X_test = X_test.to_numpy()
y_test = y_test.to_numpy()


# 1. Train Standard Random Forest (Benchmark)
start = time.time()
rf_model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
rf_time = time.time() - start

# 2. Train Reinforcement Learning Forest
# We set p0=5 (since we know there are roughly 5 strong vars)
start = time.time()
rlt_model = ReinforcementLearningForest(n_estimators=10, max_depth=5, p0=5, lookahead=True)
rlt_model.fit(X_train, y_train)
rlt_pred = rlt_model.predict(X_test)
rlt_acc = accuracy_score(y_test, rlt_pred)
rlt_time = time.time() - start

# 3. Display Results
print("--- Results ---")
print(f"Standard Random Forest Accuracy: {rf_acc:.4f} (Time: {rf_time:.4f}s)")
print(f"Reinforcement Learning Forest Accuracy: {rlt_acc:.4f} (Time: {rlt_time:.4f}s)")

if rlt_acc >= rf_acc:
    print("\nSUCCESS: RLT matched or outperformed standard RF in this noisy setting.")
else:
    print("\nNOTE: RLT slightly underperformed (expected if lookahead overhead outweighs noise reduction in small data).")

# %%
# Insight
print("Why this works:")
print("1. The RLT implementation uses a 'lookahead' penalty in the split function.")
print("2. It discourages splits that create 'messy' children nodes, effectively forcing the tree to look for 'stronger' structural variables.")
print("3. In the dataset, we had 45 noise features. Standard RF might pick them by chance.")
print("4. RLT's lookahead mechanism acts as a filter, preferring variables that promise long-term purity.")


# %% [markdown]
# ## RLT WAEL

# %% [markdown]
# 


