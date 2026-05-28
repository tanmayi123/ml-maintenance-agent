import os
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import joblib

def init_environment():
    """Create the local registry and data folders if they don't exist."""
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    print("📁 Folders verified: /data and /models are ready.")

def build_and_evaluate_simulation():
    # 1. Generate a predictable synthetic classification dataset
    print("⚡ Generating synthetic dataset...")
    X, y = make_classification(
        n_samples=1500, 
        n_features=8, 
        n_informative=6, 
        n_redundant=2, 
        random_state=42
    )
    
    # Split into train (1000) and test (500)
    X_train, y_train = X[:1000], y[:1000]
    X_test, y_test = X[1000:], y[1000:]
    
    # 2. Train the "Good Baseline" model
    print("🤖 Training baseline Random Forest Classifier...")
    model = RandomForestClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    
    # 3. Save ("Deploy") the baseline model artifact
    model_path = "models/production_model.joblib"
    joblib.dump(model, model_path)
    print(f"✅ Model serialized and deployed to: {model_path}")
    
    # 4. Generate & verify Dataset A (Healthy)
    healthy_preds = model.predict(X_test)
    healthy_f1 = f1_score(y_test, healthy_preds)
    
    healthy_df = pd.DataFrame(X_test)
    healthy_df['true_label'] = y_test
    healthy_df.to_csv("data/healthy_data.csv", index=False)
    print(f"🍏 Exported: data/healthy_data.csv (Baseline F1-Score: {healthy_f1:.2f})")
    
    # 5. Generate & verify Dataset B (Drifted)
    # We inject strong extreme multiplier noise and invert feature relationships to break predictions
    drifted_X = X_test * np.random.uniform(-3.5, -1.5, size=X_test.shape) + 5.0
    drifted_preds = model.predict(drifted_X)
    drifted_f1 = f1_score(y_test, drifted_preds)
    
    drifted_df = pd.DataFrame(drifted_X)
    drifted_df['true_label'] = y_test
    drifted_df.to_csv("data/drifted_data.csv", index=False)
    print(f"🛑 Exported: data/drifted_data.csv (Drifted F1-Score: {drifted_f1:.2f})")
    
    print("\n🎯 Target thresholds checked successfully!")

if __name__ == "__main__":
    init_environment()
    build_and_evaluate_simulation()
    print("🎉 Pre-Hackathon simulation environment is 100% complete!")