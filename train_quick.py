import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("CUSTOMER SATISFACTION PREDICTION - MODEL TRAINING")
print("=" * 70)

# Load processed data
print("\nLoading processed data...")
X_train = pd.read_csv('X_train_processed.csv')
X_test = pd.read_csv('X_test_processed.csv')
y_train = pd.read_csv('y_train_processed.csv', header=None).values.ravel()
y_test = pd.read_csv('y_test_processed.csv', header=None).values.ravel()

print(f"✓ Training set shape: {X_train.shape}")
print(f"✓ Test set shape: {X_test.shape}")

# Train Gradient Boosting (Best and Fastest)
print("\n" + "=" * 70)
print("Training Gradient Boosting Classifier...")
print("=" * 70)

gb_model = GradientBoostingClassifier(n_estimators=50, random_state=42, max_depth=5)
gb_model.fit(X_train, y_train)
gb_pred = gb_model.predict(X_test)
gb_acc = accuracy_score(y_test, gb_pred)
gb_prec = precision_score(y_test, gb_pred, average='weighted')
gb_rec = recall_score(y_test, gb_pred, average='weighted')
gb_f1 = f1_score(y_test, gb_pred, average='weighted')

print(f"\nGradient Boosting Results:")
print(f"  Accuracy:  {gb_acc:.4f}")
print(f"  Precision: {gb_prec:.4f}")
print(f"  Recall:    {gb_rec:.4f}")
print(f"  F1-Score:  {gb_f1:.4f}")

# Train Random Forest for comparison
print("\n" + "=" * 70)
print("Training Random Forest Classifier...")
print("=" * 70)

rf_model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
rf_prec = precision_score(y_test, rf_pred, average='weighted')
rf_rec = recall_score(y_test, rf_pred, average='weighted')
rf_f1 = f1_score(y_test, rf_pred, average='weighted')

print(f"\nRandom Forest Results:")
print(f"  Accuracy:  {rf_acc:.4f}")
print(f"  Precision: {rf_prec:.4f}")
print(f"  Recall:    {rf_rec:.4f}")
print(f"  F1-Score:  {rf_f1:.4f}")

# Select best model
print("\n" + "=" * 70)
print("MODEL SELECTION")
print("=" * 70)

if gb_acc >= rf_acc:
    best_model = gb_model
    best_name = "Gradient Boosting"
    best_acc = gb_acc
    best_pred = gb_pred
else:
    best_model = rf_model
    best_name = "Random Forest"
    best_acc = rf_acc
    best_pred = rf_pred

print(f"\n✓ Best Model: {best_name}")
print(f"✓ Accuracy: {best_acc:.4f}")

# Detailed evaluation
print("\n" + "=" * 70)
print(f"DETAILED EVALUATION - {best_name}")
print("=" * 70)
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, best_pred)
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, best_pred))

# Save model
print("\n" + "=" * 70)
print("SAVING MODEL")
print("=" * 70)

try:
    joblib.dump(best_model, 'satisfaction_model.pkl')
    print("✓ Model saved: satisfaction_model.pkl")
    
    with open('model_info.txt', 'w') as f:
        f.write(f"Best Model: {best_name}\n")
        f.write(f"Accuracy: {best_acc:.4f}\n")
        f.write(f"Training Date: {pd.Timestamp.now()}\n")
        f.write(f"Precision: {best_model.score(X_test, y_test):.4f}\n")
    
    print("✓ Model info saved: model_info.txt")
    print("\n✓ TRAINING COMPLETE AND SUCCESSFUL!")
    print("=" * 70)
    
except Exception as e:
    print(f"✗ Error saving model: {e}")
