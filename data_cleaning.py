import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load dataset
print("Loading data...")
df = pd.read_csv('satisfied_customer.csv')

# Basic cleaning
print("Cleaning data...")
# Drop unnamed index column if present
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)

# Check for missing values and handle them
if df.isnull().sum().sum() > 0:
    print("Missing values found, handling...")
    df = df.dropna()

# Display basic info
print(f"\nDataset shape: {df.shape}")
print(f"\nColumn names:\n{df.columns.tolist()}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nSatisfaction distribution:\n{df['satisfaction'].value_counts()}")
print(f"\nBasic statistics:\n{df.describe()}")

# Ensure numeric columns
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nNumeric columns identified: {numeric_cols}")

# Separate features and target
X = df.drop('satisfaction', axis=1)
y = df['satisfaction']

print(f"\nFeature shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split data with stratification
print("\nSplitting data (80-20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)

print(f"Train set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")

# Apply SMOTE to handle class imbalance
print("\nApplying SMOTE to training data...")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"Train set shape after SMOTE: {X_train_res.shape}")
print(f"Class distribution after SMOTE:\n{pd.Series(y_train_res).value_counts()}")

# Scale features
print("\nScaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)

# Save cleaned data and preprocessing objects
print("\nSaving cleaned data and preprocessing objects...")
pd.DataFrame(X_train_scaled, columns=X.columns).to_csv('X_train_processed.csv', index=False)
pd.DataFrame(X_test_scaled, columns=X.columns).to_csv('X_test_processed.csv', index=False)
pd.Series(y_train_res).to_csv('y_train_processed.csv', index=False, header=False)
pd.Series(y_test).to_csv('y_test_processed.csv', index=False, header=False)

df.to_csv('cleaned_customer.csv', index=False)
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(X.columns, 'feature_names.pkl')

print("\nData cleaning and preprocessing complete!")
print("Files saved:")
print("- cleaned_customer.csv")
print("- X_train_processed.csv")
print("- X_test_processed.csv")
print("- y_train_processed.csv")
print("- y_test_processed.csv")
print("- scaler.pkl")
print("- feature_names.pkl")