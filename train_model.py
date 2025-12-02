# train_model.py
import pandas as pd
import joblib
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.feature_selection import RFE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

# Load and preprocess data
def load_data():
    path = "india_rainfall_stationwise_2014_2024 (1).csv"
    try:
        df = pd.read_csv(path)
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df = df.dropna(subset=['Date'])
        return df
    except FileNotFoundError:
        print(f"Error: Dataset file '{path}' not found. Please ensure it is in the same directory as this script.")
        raise

# Feature engineering
def engineer_features(df):
    df_feat = df.copy()
    df_feat = df_feat.sort_values(['City', 'Date'])
    df_feat['Month'] = df_feat['Date'].dt.month
    # Rolling features
    for feature in ['PRECTOTCORR']:
        df_feat[f'{feature}_roll3_mean'] = df_feat.groupby('City')[feature].transform(lambda x: x.rolling(3, 1).mean())
        df_feat[f'{feature}_roll7_mean'] = df_feat.groupby('City')[feature].transform(lambda x: x.rolling(7, 1).mean())
        df_feat[f'{feature}_roll3_std'] = df_feat.groupby('City')[feature].transform(lambda x: x.rolling(3, 1).std()).fillna(0)
        df_feat[f'{feature}_roll7_std'] = df_feat.groupby('City')[feature].transform(lambda x: x.rolling(7, 1).std()).fillna(0)
    df_feat["CloudIndex"] = 1 - df_feat["CLRSKY_KT"]
    df_feat["CloudIndex_roll3_mean"] = df_feat.groupby("City")["CloudIndex"].transform(lambda x: x.rolling(3, 1).mean())
    df_feat["CloudIndex_roll7_mean"] = df_feat.groupby("City")["CloudIndex"].transform(lambda x: x.rolling(7, 1).mean())
    return df_feat

# Train and save model
def train_and_save_model():
    df = load_data()
    df_feat = engineer_features(df)
    
    # Prepare data
    X = df_feat.drop(columns=['RainTomorrow', 'Date', 'City'], errors='ignore')
    X = X.select_dtypes(include=['float64', 'int64'])
    y = df_feat['RainTomorrow']
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
    
    # RFE for feature selection
    rf_base = RandomForestClassifier(n_estimators=500, random_state=42)
    rfe_selector = RFE(rf_base, n_features_to_select=15)
    rfe_selector.fit(X_train, y_train)
    selected_features = list(X_train.columns[rfe_selector.support_])
    
    # Define models
    rf_model = RandomForestClassifier(n_estimators=500, random_state=42)
    xgb_model = XGBClassifier(n_estimators=1000, learning_rate=0.1, max_depth=5, 
                             subsample=0.8, colsample_bytree=0.8, random_state=42, 
                             eval_metric='logloss', use_label_encoder=False)
    lgb_model = LGBMClassifier(objective='binary', n_estimators=2000, learning_rate=0.05, random_state=42)
    estimators = [('rf', rf_model), ('xgb', xgb_model), ('lgb', lgb_model)]
    meta_model = LogisticRegression(solver='liblinear', random_state=42)
    
    # Train stacking model
    stacking_model = StackingClassifier(estimators=estimators, final_estimator=meta_model, cv=5, n_jobs=-1)
    stacking_model.fit(X_train[selected_features], y_train)
    
    # Save model and features
    joblib.dump(stacking_model, "stacking_model.pkl")
    joblib.dump(selected_features, "selected_features.pkl")
    
    print("Model and features saved as 'stacking_model.pkl' and 'selected_features.pkl' in the current directory:")
    print(os.getcwd())

if __name__ == "__main__":
    import os
    train_and_save_model()