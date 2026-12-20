import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import joblib
import os

def generate_synthetic_data(num_samples=1000):
    np.random.seed(42)
    
    # Features
    max_speed = np.random.uniform(0, 150, num_samples)
    vehicles_involved = np.random.randint(1, 5, num_samples)
    vru_involved = np.random.randint(0, 2, num_samples)
    fire_detected = np.random.randint(0, 2, num_samples)
    
    # Target rules (simplified)
    severity = []
    for i in range(num_samples):
        score = (max_speed[i] / 150) * 40 + (vehicles_involved[i] * 10) + (vru_involved[i] * 30) + (fire_detected[i] * 40)
        if score > 75:
            severity.append('CRITICAL')
        elif score > 50:
            severity.append('HIGH')
        elif score > 25:
            severity.append('MEDIUM')
        else:
            severity.append('LOW')
            
    df = pd.DataFrame({
        'max_speed': max_speed,
        'vehicles_involved': vehicles_involved,
        'vru_involved': vru_involved,
        'fire_detected': fire_detected,
        'severity': severity
    })
    
    return df

def train_classifiers():
    print("Generating synthetic data...")
    df = generate_synthetic_data(5000)
    
    X = df.drop('severity', axis=1)
    y = df['severity']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training XGBoost...")
    # Convert labels for XGB
    label_mapping = {'LOW': 0, 'MEDIUM': 1, 'HIGH': 2, 'CRITICAL': 3}
    y_train_xgb = y_train.map(label_mapping)
    y_test_xgb = y_test.map(label_mapping)
    
    xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
    xgb_model.fit(X_train, y_train_xgb)
    
    preds_xgb = xgb_model.predict(X_test)
    print("XGBoost Results:")
    print(classification_report(y_test_xgb, preds_xgb))
    
    print("Training MLP...")
    mlp_model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    mlp_model.fit(X_train, y_train)
    
    preds_mlp = mlp_model.predict(X_test)
    print("MLP Results:")
    print(classification_report(y_test, preds_mlp))
    
    # Save the XGBoost model as it typically performs better on tabular
    os.makedirs('models', exist_ok=True)
    joblib.dump(xgb_model, 'models/severity_classifier.joblib')
    joblib.dump(label_mapping, 'models/severity_labels.joblib')
    print("Saved best model to models/severity_classifier.joblib")

if __name__ == '__main__':
    train_classifiers()
