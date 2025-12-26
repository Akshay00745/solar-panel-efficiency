import os
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
import lightgbm as lgb
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import RidgeCV

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_features, cat_features):
    # Pipeline for numerical data
    numeric_transformer = Pipeline([
        ('impute', SimpleImputer(strategy="median")),
        ('scaler', StandardScaler())
    ])
    
    # Pipeline for categorical data
    categorical_transformer = Pipeline([
        ('impute', SimpleImputer(strategy="most_frequent")),
        ('onehot', OneHotEncoder(sparse_output=False, drop='first'))
    ])
    
    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, cat_features)
        ]
    )
    return preprocessor
if not os.path.exists(MODEL_FILE):
    
    data = pd.read_csv("train.csv")
    data_labels = data['efficiency'].copy()
    data_features = data.drop("efficiency", axis=1)
    
    num_features = data_features.select_dtypes(include=[np.number]).columns.tolist()
    cat_features = ['feature_01', 'feature_02', 'feature_04', 'feature_18']

    pipeline = build_pipeline(num_features, cat_features)
    processed_data = pipeline.fit_transform(data_features)

    # Get correct feature names using get_feature_names_out()
    feature_names = pipeline.get_feature_names_out()
    
    # Create DataFrame with matching columns
    processed_df = pd.DataFrame(processed_data, columns=feature_names)

    base_models = [
    ('cat', CatBoostRegressor(
    iterations=3000,
    learning_rate=0.005,
    depth=8,
    l2_leaf_reg=3,
    eval_metric='RMSE',
    random_seed=42,
    verbose=100
)),
    ('lgb', lgb.LGBMRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=-1,
    random_state=42
))]
    
    # Meta-model (learns to combine base models)
    meta_model = RidgeCV()
    
    # Combine models into Stacking Regressor
    model = StackingRegressor(
        estimators=base_models,
        final_estimator=meta_model,
        n_jobs=-1
    )
    model.fit(processed_df, data_labels)

    joblib.dump(model , MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("model is trained , congrats!")

else:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("test.csv")
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data['efficiency'] = predictions
    
    input_data.to_csv("output_comb.csv", index = False)
    print("results are saved to output.csv")

sample_submission = pd.read_csv("sample_submission.csv")

# Suppose your predictions are stored in this variable:
# predictions = model.predict(transformed_input)

# Check what the column name is in the sample submission file
print(sample_submission.columns)

# Replace the target column (for example 'efficiency' or 'target') with your predictions
sample_submission[sample_submission.columns[-1]] = predictions  # Replace last column

# Save it as submission.csv
sample_submission.to_csv("submission_4.csv", index=False)