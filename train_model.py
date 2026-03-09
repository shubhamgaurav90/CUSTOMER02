import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load processed data
print("Loading processed data...")
X_train = pd.read_csv('X_train_processed.csv')
X_test = pd.read_csv('X_test_processed.csv')
y_train = pd.read_csv('y_train_processed.csv', header=None).values.ravel()
y_test = pd.read_csv('y_test_processed.csv', header=None).values.ravel()

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")

# Train multiple models and compare
models = {
    'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=50, random_state=42),
}

best_model = None
best_score = 0
best_name = None
results = {}

print("\nTraining models...")
print("=" * 70)

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    results[name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'model': model
    }
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Check if best model
    if accuracy > best_score:
        best_score = accuracy
        best_model = model
        best_name = name

print("\n" + "=" * 70)
print(f"\nBest Model: {best_name}")
print(f"Best Accuracy: {best_score:.4f}")

# Detailed evaluation of best model
print("\n" + "=" * 70)
print(f"Detailed Evaluation of {best_name}:")
print("=" * 70)

y_pred_best = best_model.predict(X_test)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_best))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best))

# Save best model
print("\nSaving best model...")
joblib.dump(best_model, 'satisfaction_model.pkl')
print("Model saved as 'satisfaction_model.pkl'")

# Save model info
with open('model_info.txt', 'w') as f:
    f.write(f"Best Model: {best_name}\n")
    f.write(f"Accuracy: {best_score:.4f}\n")
    f.write(f"Training Date: {pd.Timestamp.now()}\n")

print("\nTraining complete!")
print("Model files saved successfully.")

print("\nTraining models...")
print("=" * 70)

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    results[name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'model': model
    }
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Check if best model
    if accuracy > best_score:
        best_score = accuracy
        best_model = model
        best_name = name

print("\n" + "=" * 70)
print(f"\nBest Model: {best_name}")
print(f"Best Accuracy: {best_score:.4f}")

# Detailed evaluation of best model
print("\n" + "=" * 70)
print(f"Detailed Evaluation of {best_name}:")
print("=" * 70)

y_pred_best = best_model.predict(X_test)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_best))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best))

# Save best model
print("\nSaving best model...")
joblib.dump(best_model, 'satisfaction_model.pkl')
print("Model saved as 'satisfaction_model.pkl'")

# Save model info
with open('model_info.txt', 'w') as f:
    f.write(f"Best Model: {best_name}\n")
    f.write(f"Accuracy: {best_score:.4f}\n")
    f.write(f"Training Date: {pd.Timestamp.now()}\n")

print("\nTraining complete!")
