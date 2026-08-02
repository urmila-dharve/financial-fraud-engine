import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE

def train_pipeline():
    # Construct proper path to creditcard.csv
    data_path = os.path.join('financial-fraud-engine', 'data', 'creditcard.csv')
    
    if not os.path.exists(data_path):
        data_path = os.path.join('data', 'creditcard.csv')

    print(f"Loading dataset from: {data_path}...")
    df = pd.read_csv(data_path) 

    X = df.drop(columns=['Class'])
    y = df['Class']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Applying SMOTE to rebalance classes...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    print("Training Random Forest Classifier (this may take 1-2 minutes)...")
    model = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
    model.fit(X_train_resampled, y_train_resampled)

    # Evaluation
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n--- Model Evaluation ---")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

    # Save model file
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/fraud_model.pkl')
    print("\nModel saved successfully as 'models/fraud_model.pkl'!")

if __name__ == "__main__":
    train_pipeline()