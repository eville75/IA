import pandas as pd
from data_pipeline import load_and_preprocess
from sklearn_models import train_base_models, optimize_rf, evaluate_models
from keras_model import build_model, train_model, evaluate_keras, save_model

def run():
    X_train, X_test, y_train, y_test = load_and_preprocess("Housing.csv")
    models = train_base_models(X_train, y_train)
    rf_opt, _ = optimize_rf(X_train, y_train, X_test, y_test)
    results = evaluate_models(models, X_test, y_test, rf_opt=rf_opt)
    model = build_model(X_train.shape[1])
    train_model(model, X_train, y_train, epochs=40, batch_size=32)
    keras_res = evaluate_keras(model, X_test, y_test)
    results["Keras"] = keras_res
    df = pd.DataFrame(results)
    print(df)
    save_model(model, 'modelo_final.keras')
    print('Modelo salvo com sucesso!')
    return df

if __name__ == "__main__":
    run()

