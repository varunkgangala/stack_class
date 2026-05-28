import joblib
import pandas as pd
import os
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.data_preprocessing import preprocess_data

def train_stacking_model():
    print("⏳ Resolving file paths...")
    
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    MODEL_DIR = os.path.join(BASE_DIR, 'models')
    MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')
    
    # Check if data directory even exists
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        raise FileNotFoundError(f"❌ 'data' folder was missing! Created it at: {DATA_DIR}. Please drop your dataset inside it.")

    # 🔎 DYNAMIC FILE SEARCH (Fixes hyphens, typos, and double extensions)
    target_file = None
    possible_names = ['customer_churn.csv', 'customer-churn.csv', 'customer_churn.csv.csv', 'customer-churn.csv.csv']
    
    # Check for exact matches first
    for name in possible_names:
        if os.path.exists(os.path.join(DATA_DIR, name)):
            target_file = os.path.join(DATA_DIR, name)
            break
            
    # Fallback: scan the folder for ANY csv containing 'churn'
    if not target_file:
        for file in os.listdir(DATA_DIR):
            if 'churn' in file.lower() and file.endswith('.csv'):
                target_file = os.path.join(DATA_DIR, file)
                break

    if not target_file:
        raise FileNotFoundError(
            f"\n\n❌ ERROR: No churn CSV found inside: {DATA_DIR}\n"
            f"Please make sure your customer churn dataset file is placed inside that folder!"
        )

    print(f"✅ Found data file! Loading from: {target_file}")
    df = pd.read_csv(target_file)
    
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)
    
    base_estimators = [
        ('rf', RandomForestClassifier(n_estimators=100, random_state=42, max_depth=6)),
        ('gb', GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=4))
    ]
    
    stacking_model = StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(),
        cv=5,
        n_jobs=-1
    )
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', stacking_model)
    ])
    
    print("🚀 Training stacking architecture across cross-validation folds...")
    pipeline.fit(X_train, y_train)
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"🎉 Stacking Churn Model successfully trained and saved to: {MODEL_PATH}")

if __name__ == "__main__":
    train_stacking_model()