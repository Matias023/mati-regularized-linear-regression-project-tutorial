from utils import db_connect
engine = db_connect()

# your code here
import os
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# RMSE compatible con distintas versiones de sklearn
try:
    from sklearn.metrics import root_mean_squared_error
    HAS_RMSE_FN = True
except Exception:
    HAS_RMSE_FN = False


DATA_URL = "https://breathecode.herokuapp.com/asset/internal-link?id=733&path=demographic_health_data.csv"
LOCAL_RAW_PATH = "data/raw/demographic_health_data.csv"

# ⚠️ CAMBIA ESTO por una columna REAL del dataset (y que sea numérica)
TARGET = "YOUR_TARGET_COLUMN_HERE"


def ensure_dirs():
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)


def load_data():
    """
    Carga el dataset:
    - Si existe en data/raw/, lo usa.
    - Si no, lo baja desde el link.
    """
    if os.path.exists(LOCAL_RAW_PATH):
        df = pd.read_csv(LOCAL_RAW_PATH)
        source = "local"
    else:
        df = pd.read_csv(DATA_URL)
        source = "url"
    df.columns = [c.strip() for c in df.columns]
    return df, source


def rmse(y_true, y_pred):
    if HAS_RMSE_FN:
        return root_mean_squared_error(y_true, y_pred)
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def eval_regression(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(rmse(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_preprocessor(X_train):
    num_features = X_train.select_dtypes(include=["number"]).columns.tolist()
    cat_features = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, cat_features),
        ],
        remainder="drop"
    )

    return preprocessor, num_features, cat_features


def main():
    ensure_dirs()

    df, source = load_data()
    print("Dataset cargado desde:", source)
    print("Shape:", df.shape)

    if TARGET not in df.columns:
        print("\nERROR: TARGET no existe:", TARGET)
        print("Columnas disponibles (primeras 60):")
        print(df.columns.tolist()[:60])
        print("\nSolución: edita TARGET en src/app.py con un nombre real.")
        raise SystemExit(1)

    # Validación target numérico
    if not pd.api.types.is_numeric_dtype(df[TARGET]):
        print("\nERROR: TARGET no es numérico:", TARGET)
        print("Tipo:", df[TARGET].dtype)
        print("Solución: elige un TARGET numérico.")
        raise SystemExit(1)

    # Drop filas sin target
    df = df.dropna(subset=[TARGET]).copy()

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor, num_features, cat_features = build_preprocessor(X_train)

    print("\nFeatures numéricas:", len(num_features))
    print("Features categóricas:", len(cat_features))
    print("Train:", X_train.shape, "Test:", X_test.shape)

    metrics = {
        "target": TARGET,
        "dataset_source": source,
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "models": {}
    }

    # -------------------------
    # BASELINE: LinearRegression
    # -------------------------
    base_model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", LinearRegression())
    ])

    base_model.fit(X_train, y_train)
    base_pred = base_model.predict(X_test)
    base_eval = eval_regression(y_test, base_pred)

    print("\nBASE - LinearRegression")
    print("MAE:", base_eval["mae"])
    print("RMSE:", base_eval["rmse"])
    print("R2:", base_eval["r2"])

    # CV opcional (R2)
    cv_scores = cross_val_score(base_model, X_train, y_train, cv=5, scoring="r2")
    metrics["models"]["linear_regression"] = {
        "test": base_eval,
        "cv_r2_mean": float(cv_scores.mean()),
        "cv_r2_std": float(cv_scores.std())
    }
    print("CV R2 mean:", metrics["models"]["linear_regression"]["cv_r2_mean"],
          "std:", metrics["models"]["linear_regression"]["cv_r2_std"])

    # -------------------------
    # LASSO: barrido alpha 0->20
    # -------------------------
    alphas = np.linspace(0.0, 20.0, 41)  # 0, 0.5, ..., 20
    r2_values = []

    for a in alphas:
        lasso = Pipeline(steps=[
            ("preprocess", preprocessor),
            ("model", Lasso(alpha=float(a), random_state=42, max_iter=20000))
        ])
        lasso.fit(X_train, y_train)
        pred = lasso.predict(X_test)
        r2_values.append(float(r2_score(y_test, pred)))

    best_idx = int(np.argmax(r2_values))
    best_alpha = float(alphas[best_idx])
    best_r2 = float(r2_values[best_idx])

    print("\nLASSO - Barrido alpha")
    print("Mejor alpha:", best_alpha)
    print("Mejor R2:", best_r2)

    best_lasso = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", Lasso(alpha=best_alpha, random_state=42, max_iter=20000))
    ])
    best_lasso.fit(X_train, y_train)
    best_pred = best_lasso.predict(X_test)
    best_eval = eval_regression(y_test, best_pred)

    print("\nLASSO ÓPTIMO")
    print("alpha:", best_alpha)
    print("MAE:", best_eval["mae"])
    print("RMSE:", best_eval["rmse"])
    print("R2:", best_eval["r2"])

    metrics["models"]["lasso"] = {
        "best_alpha": best_alpha,
        "best_r2_test": best_r2,
        "test": best_eval
    }

    # Guardar curva alpha->r2
    curve_df = pd.DataFrame({"alpha": alphas, "r2_test": r2_values})
    curve_path = "data/processed/lasso_r2_by_alpha.csv"
    curve_df.to_csv(curve_path, index=False)

    # Guardar métricas
    metrics_path = "data/processed/metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\nGuardado:")
    print("-", curve_path)
    print("-", metrics_path)


if __name__ == "__main__":
    main()
