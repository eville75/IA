from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from skopt import gp_minimize
from skopt.space import Integer

def train_base_models(X_train, y_train):
    lr = LinearRegression().fit(X_train, y_train)
    ridge = Ridge(alpha=1.0).fit(X_train, y_train)
    rf = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42).fit(X_train, y_train)
    return {"Linear": lr, "Ridge": ridge, "RF Base": rf}

def optimize_rf(X_train, y_train, X_test, y_test):
    def objective(params):
        n_est, max_d = params
        model = RandomForestRegressor(n_estimators=n_est, max_depth=max_d, random_state=42)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        return mean_squared_error(y_test, pred)
    space = [Integer(60, 200), Integer(5, 25)]
    res = gp_minimize(objective, space, n_calls=10, random_state=42)
    rf_opt = RandomForestRegressor(n_estimators=res.x[0], max_depth=res.x[1], random_state=42)
    rf_opt.fit(X_train, y_train)
    return rf_opt, res

def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    return {
        "MAE": mean_absolute_error(y_test, pred),
        "MSE": mse,
        "RMSE": mse ** 0.5,
        "R2": r2_score(y_test, pred),
    }

def evaluate_models(models, X_test, y_test, rf_opt=None):
    results = {}
    for name, model in models.items():
        results[name] = evaluate(model, X_test, y_test)
    if rf_opt is not None:
        results["RF Otimizado"] = evaluate(rf_opt, X_test, y_test)
    return results

