import joblib
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

logger = logging.getLogger(__name__)

class ModelPaths:
    def __init__(self, model_dir: str = "models", model_file: str = "models/kla_model.joblib"):
        self.model_dir = Path(model_dir)
        self.model_file = Path(model_file)


def build_preprocessing_pipeline(categorical_features, numeric_features, poly_degree: int = 1):
    numeric_transformers = []
    if poly_degree and poly_degree > 1:
        numeric_transformers.append((
            "poly",
            Pipeline([("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)),
                      ("scaler", StandardScaler())]),
        ))
    else:
        numeric_transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),))
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformers[0][1], numeric_features),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor

def train_and_evaluate(df: pd.DataFrame, save_model: bool = True, model_paths: Optional[ModelPaths] = None) -> Dict[str, Any]:
    if model_paths is None:
        model_paths = ModelPaths()
    model_paths.model_dir.mkdir(parents=True, exist_ok=True)
    target = "kLa"
    X = df.drop(columns=[target])
    y = df[target].values
    categorical_features = [c for c in X.columns if X[c].dtype == "object" or X[c].dtype.name == "category"]
    numeric_features = [c for c in X.columns if c not in categorical_features]
    preprocessor = build_preprocessing_pipeline(categorical_features, numeric_features, poly_degree=1)
    candidates = {}
    candidates["rf"] = Pipeline([("pre", preprocessor), ("rf", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))])
    if XGBRegressor is not None:
        candidates["xgb"] = Pipeline([("pre", preprocessor), ("xgb", XGBRegressor(n_estimators=200, random_state=42, n_jobs=1))])
    candidates["mlp"] = Pipeline([("pre", preprocessor), ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42))])
    results = {}
    best_model = None
    best_score = np.inf
    for name, pipeline in candidates.items():
        logger.info(f"Training candidate: {name}")
        scores = cross_val_score(pipeline, X, y, scoring="neg_root_mean_squared_error", cv=5, n_jobs=-1)
        mean_rmse = -scores.mean()
        results[name] = {"cv_rmse": float(mean_rmse), "cv_scores": (-scores).tolist()}
        logger.info(f"{name} CV RMSE: {mean_rmse:.4f}")
        if mean_rmse < best_score:
            best_score = mean_rmse
            best_model = pipeline
            best_name = name
    logger.info(f"Best model: {best_name} with CV RMSE {best_score:.4f}")
    best_model.fit(X, y)
    if save_model:
        joblib.dump({"model": best_model, "meta": {"feature_columns": list(X.columns)}}, model_paths.model_file)
        logger.info(f"Saved model to {model_paths.model_file}")
    preds = best_model.predict(X)
    results[best_name]["train_mae"] = float(np.mean(np.abs(y - preds)))
    results[best_name]["train_rmse"] = float(np.sqrt(np.mean((y - preds) ** 2)))
    results[best_name]["train_r2"] = float(1 - np.sum((y - preds) ** 2) / np.sum((y - np.mean(y)) ** 2))
    return {"best_name": best_name, "best_model": best_model, "results": results}
