
import math
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, MinMaxScaler, StandardScaler

# Configurable constants
FILE_PATH = "customer_churn.csv"
CHURN_COLUMN = "Churn"
COLUMNS_TO_SCALE = ["Tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLUMNS = ["Contract", "PaymentMethod", "PaperlessBilling"]

# ==========================================
# 1. DATA INGESTION & BASIC SUMMARY
# ==========================================
print("Loading dataset...")
df = pd.read_csv(FILE_PATH)

# Force numeric transformation on TotalCharges to prevent missing data errors
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

print("\n--- Data Information and Summary ---")
df.info()

print("\n--- Missing Values Count per Column ---")
print(df.isnull().sum())
print("\n" + "=" * 60 + "\n")

print(f"--- Raw Distribution of {CHURN_COLUMN} ---")
print(df[CHURN_COLUMN].value_counts())

print("\n--- Percentage Distribution ---")
print(df[CHURN_COLUMN].value_counts(normalize=True) * 100)
print("\n" + "=" * 60 + "\n")


# ==========================================
# 2. CATEGORICAL ENCODING EXAMPLES
# ==========================================
print("Applying Categorical Encodings...")

# Example A: Label / Ordinal Encoding
df_label = df.copy()
encoder = OrdinalEncoder()
df_label[CATEGORICAL_COLUMNS] = encoder.fit_transform(df_label[CATEGORICAL_COLUMNS])
print("\n--- First 5 Rows after Label Encoding ---")
print(df_label.head())

# Example B: One-Hot Encoding (Dropping first to avoid dummy variable trap)
df_encoded = pd.get_dummies(
    df, columns=CATEGORICAL_COLUMNS, drop_first=True, dtype=int
)
print("\n--- Shape of Dataset After One-Hot Encoding ---")
print(f"Original shape: {df.shape} -> New shape: {df_encoded.shape}")
print("\n--- First 5 Rows of the One-Hot Encoded Dataset ---")
print(df_encoded.head())
print("\n" + "=" * 60 + "\n")


# ==========================================
# 3. FEATURE SCALING EXAMPLES
# ==========================================
print("Applying Feature Scaling Transformations...")

# Normalization (Min-Max)
df_normalized = df.copy()
min_max_scaler = MinMaxScaler()
df_normalized[COLUMNS_TO_SCALE] = min_max_scaler.fit_transform(df[COLUMNS_TO_SCALE])
print("\n--- TOP 5 ROWS AFTER MIN-MAX SCALING (NORMALIZATION) ---")
print(df_normalized[COLUMNS_TO_SCALE].head())

# Standardization (Z-score Scaling)
df_standardized = df.copy()
standard_scaler = StandardScaler()
df_standardized[COLUMNS_TO_SCALE] = standard_scaler.fit_transform(df[COLUMNS_TO_SCALE])
print("\n--- TOP 5 ROWS AFTER STANDARD SCALING (STANDARDIZATION) ---")
print(df_standardized[COLUMNS_TO_SCALE].head())
print("\n" + "=" * 60 + "\n")


# ==========================================
# 4. DATA VISUALIZATION (DISTRIBUTIONS)
# ==========================================
print("Generating distribution visual plots...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.histplot(df["Tenure"], kde=True, ax=axes[0], color="purple", bins=30)
axes[0].set_title("Distribution Shape of Tenure", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Tenure")

sns.histplot(df["MonthlyCharges"], kde=True, ax=axes[1], color="purple", bins=30)
axes[1].set_title("Distribution Shape of MonthlyCharges", fontsize=13, fontweight="bold")
axes[1].set_xlabel("MonthlyCharges")

sns.histplot(df["TotalCharges"], kde=True, ax=axes[2], color="purple", bins=30)
axes[2].set_title("Distribution Shape of TotalCharges", fontsize=13, fontweight="bold")
axes[2].set_xlabel("TotalCharges")

plt.tight_layout()
# In non-interactive environments, this saves the visualization to disk
plt.savefig("data_distributions.png")
plt.close()
print("Saved distribution plot matrix as 'data_distributions.png'.")


# ==========================================
# 5. OUTLIER DETECTION
# ==========================================
print("\n==================================================================")
print("1. DETECTING OUTLIERS IN TOTALCHARGES USING IQR")
print("==================================================================")
Q1 = df["TotalCharges"].quantile(0.25)
Q3 = df["TotalCharges"].quantile(0.75)
IQR = Q3 - Q1
lower_fence = Q1 - 1.5 * IQR
upper_fence = Q3 + 1.5 * IQR

iqr_outliers = df[(df["TotalCharges"] < lower_fence) | (df["TotalCharges"] > upper_fence)]
print(f"• IQR Valid Range: {lower_fence:.2f} to {upper_fence:.2f}")
print(f"• Outliers Detected in TotalCharges: {len(iqr_outliers)}")

print("\n==================================================================")
print("2. DETECTING OUTLIERS IN MONTHLYCHARGES USING Z-SCORE")
print("==================================================================")
mean_monthly = df["MonthlyCharges"].mean()
std_monthly = df["MonthlyCharges"].std()
df_z_scores = (df["MonthlyCharges"] - mean_monthly) / std_monthly

z_outliers = df[(df_z_scores > 3) | (df_z_scores < -3)]
print(f"• MonthlyCharges Average: ${mean_monthly:.2f}")
print("• Allowed Boundary (Within 3 Std Devs): ")
print(f"    From: ${mean_monthly - 3*std_monthly:.2f}")
print(f"    To:   ${mean_monthly + 3*std_monthly:.2f}")
print(f"• Outliers Detected in MonthlyCharges: {len(z_outliers)}")

print("\n==================================================================")
print("3. TENURE NOTE")
print("==================================================================")
print("• Tenure is skipped for outlier detection because its boundary limits (1 to 72 months)")
print("  represent standard contractual business life cycles rather than data anomalies.\n")


# ==========================================
# 6. FEATURE ENGINEERING
# ==========================================
print("Executing advanced Feature Engineering pipeline...")
df_fe = df.copy()

# Tool 1: Mathematical relationships
df_fe["Customer_Lifetime_Value"] = df_fe["MonthlyCharges"] * df_fe["Tenure"]
expected_billing = df_fe["MonthlyCharges"] * df_fe["Tenure"]
df_fe["Payment_Efficiency"] = df_fe["TotalCharges"] / expected_billing.replace(0, 1)

# Tool 2: Log Scale Normalization
df_fe["Log_TotalCharges"] = (df_fe["TotalCharges"] + 1).apply(math.log)

# Tool 3: Categorical Binning
bin_edges = [0, 12, 48, df_fe["Tenure"].max() + 1]
bin_labels = ["New_Customer", "Stable_Customer", "Loyal_Customer"]
df_fe["Tenure_Lifecycle_Group"] = pd.cut(
    df_fe["Tenure"], bins=bin_edges, labels=bin_labels, include_lowest=True
)

print("======= NEW FEATURE ENGINEERING MATRIX SUCCESSFULLY CREATED =======")
print(df_fe[["Tenure", "Tenure_Lifecycle_Group", "MonthlyCharges", "TotalCharges", 
            "Customer_Lifetime_Value", "Payment_Efficiency", "Log_TotalCharges"]].head())
print("\n" + "=" * 60 + "\n")


# ==========================================
# 7. CORRELATION ANALYSIS
# ==========================================
print("Running linear correlation analysis...")
numeric_cols = ["Tenure", "MonthlyCharges", "TotalCharges"]
corr_matrix = df[numeric_cols].corr()

plt.figure(figsize=(6, 4))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
plt.title("Correlation Analysis Matrix")
plt.savefig("correlation_matrix.png")
plt.close()
print("Saved correlation analysis matrix plot as 'correlation_matrix.png'.")

print("\n--- Correlation Scores ---")
print(corr_matrix)
print("\n" + "=" * 60 + "\n")


# ==========================================
# 8. MACHINE LEARNING FEATURE IMPORTANCE
# ==========================================
print("Training Tree-based Model for Variable Importance...")

# Encode Churn column to 1s and 0s if it's text strings (Yes/No)
if df_fe[CHURN_COLUMN].dtype == 'O':
    y = df_fe[CHURN_COLUMN].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
else:
    y = df_fe[CHURN_COLUMN]

features = [
    "Tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Customer_Lifetime_Value",
    "Payment_Efficiency",
]
X = df_fe[features]

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

rankings = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)

print("======= FINAL FEATURE IMPORTANCE RANKINGS =======")
print(rankings)
print("\nProcessing complete! Code pipeline exited smoothly.")
