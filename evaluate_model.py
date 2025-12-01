import argparse
import os
import sys
import numpy as np
import pandas as pd
from typing import Tuple

def _load_model(model_path: str):
    import keras
    return keras.models.load_model(model_path)

def _prepare_data(df: pd.DataFrame, target_col: str) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import train_test_split

    y = df[target_col].to_numpy()
    X = df.drop(columns=[target_col])

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    pipeline = Pipeline([("preprocessor", preprocessor)])
    X_trans = pipeline.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_trans, y, test_size=0.2, random_state=42
    )

    return (X_train, y_train), (X_test, y_test)

def _match_model_input_dim(X: np.ndarray, expected_dim: int) -> np.ndarray:
    current_dim = X.shape[1]
    if current_dim == expected_dim:
        return X
    if current_dim > expected_dim:
        return X[:, :expected_dim]
    pad = np.zeros((X.shape[0], expected_dim - current_dim), dtype=X.dtype)
    return np.concatenate([X, pad], axis=1)

def main():
    parser = argparse.ArgumentParser(description="Avaliar modelo Keras e imprimir métricas")
    parser.add_argument(
        "--model",
        type=str,
        default=r"c:\\Users\\2mbet\\Desktop\\eve_job\\modelo_final.keras",
        help="Caminho para o arquivo do modelo (.keras)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=r"Housing.csv",
        help="Caminho para dados em CSV contendo a coluna alvo",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="price",
        help="Nome da coluna alvo no CSV",
    )
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Modelo não encontrado: {args.model}")
        sys.exit(1)
    if not os.path.exists(args.data):
        print(f"Arquivo de dados não encontrado: {args.data}")
        sys.exit(1)

    model = _load_model(args.model)

    df = pd.read_csv(args.data)
    (X_train, y_train), (X_test, y_test) = _prepare_data(df, args.target)

    expected_dim = model.input_shape[1]
    X_train = _match_model_input_dim(X_train, expected_dim)
    X_test = _match_model_input_dim(X_test, expected_dim)

    # Detectar tipo de problema pelo formato da saída
    output_dim = model.output_shape[1]

    if output_dim == 1 and getattr(model, "loss", None) in ("mse", "mae", "mape"):
        from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
        preds = model.predict(X_test, verbose=0).reshape(-1)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        print(f"R2: {r2:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
    else:
        from sklearn.metrics import accuracy_score
        if output_dim == 1:
            preds = (model.predict(X_test, verbose=0).reshape(-1) >= 0.5).astype(int)
            y_true = y_test.astype(int)
        else:
            proba = model.predict(X_test, verbose=0)
            preds = np.argmax(proba, axis=1)
            y_true = y_test.astype(int)
        acc = accuracy_score(y_true, preds)
        print(f"Acurácia: {acc:.4f}")

if __name__ == "__main__":
    main()

