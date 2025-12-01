from django.shortcuts import render
from django.http import JsonResponse
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

FEATURES = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "parking",
    "prefarea",
    "furnishingstatus_semi-furnished",
    "furnishingstatus_unfurnished",
    "area_bedrooms",
    "bath_stories",
]

def _prepare_scaler_stats(csv_path: str):
    df = pd.read_csv(csv_path)
    binarias = [
        "mainroad",
        "guestroom",
        "basement",
        "hotwaterheating",
        "airconditioning",
        "prefarea",
    ]
    for col in binarias:
        df[col] = df[col].map({"yes": 1, "no": 0})
    df = pd.get_dummies(df, columns=["furnishingstatus"], drop_first=True)
    if "furnishingstatus_semi-furnished" not in df.columns:
        df["furnishingstatus_semi-furnished"] = 0
    if "furnishingstatus_unfurnished" not in df.columns:
        df["furnishingstatus_unfurnished"] = 0
    df["area_bedrooms"] = df["area"] * df["bedrooms"]
    df["bath_stories"] = df["bathrooms"] * df["stories"]
    df["price_log"] = np.log(df["price"])  
    df = df.dropna()
    df = df[df["price"] < df["price"].quantile(0.98)]
    df = df[df["price"] > df["price"].quantile(0.02)]
    X = df[FEATURES].to_numpy(dtype=np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    log_min = float(df["price_log"].min())
    log_max = float(df["price_log"].max())
    return mean, std, log_min, log_max

def _preprocess_input(data: dict):
    def yn(v):
        return 1 if str(v).lower() == "yes" else 0
    def _f(v):
        try:
            return float(v)
        except Exception:
            return 0.0
    def _i(v):
        try:
            return int(v)
        except Exception:
            return 0
    area = _f(data.get("area", 0))
    bedrooms = _i(data.get("bedrooms", 0))
    bathrooms = _i(data.get("bathrooms", 0))
    stories = _i(data.get("stories", 0))
    parking = _i(data.get("parking", 0))
    mainroad = yn(data.get("mainroad"))
    guestroom = yn(data.get("guestroom"))
    basement = yn(data.get("basement"))
    hotwaterheating = yn(data.get("hotwaterheating"))
    airconditioning = yn(data.get("airconditioning"))
    prefarea = yn(data.get("prefarea"))
    furn = str(data.get("furnishingstatus", "furnished")).lower()
    semi = 1 if furn == "semi-furnished" else 0
    unf = 1 if furn == "unfurnished" else 0
    area_bedrooms = area * bedrooms
    bath_stories = bathrooms * stories
    values = [
        area,
        bedrooms,
        bathrooms,
        stories,
        mainroad,
        guestroom,
        basement,
        hotwaterheating,
        airconditioning,
        parking,
        prefarea,
        semi,
        unf,
        area_bedrooms,
        bath_stories,
    ]
    return np.array([values], dtype=np.float32)

MODEL = load_model(r"C:\\Users\\evill\\Downloads\\eve_job\\eve_job\\modelo_final.keras")
SCALER_MEAN, SCALER_STD, LOG_MIN, LOG_MAX = _prepare_scaler_stats(r"C:\\Users\\evill\\Downloads\\eve_job\\eve_job\\Housing.csv")

def form_view(request):
    return render(request, 'form.html')

def predict_view(request):
    if request.method != "POST":
        return JsonResponse({"error": "Método não permitido"}, status=405)
    try:
        data = request.POST.dict()
        if not data:
            import json
            data = json.loads(request.body.decode("utf-8"))
        X = _preprocess_input(data)
        Xs = (X - SCALER_MEAN) / SCALER_STD
        y_log = MODEL.predict(Xs).flatten()
        y_log_clipped = float(np.clip(y_log[0], LOG_MIN, LOG_MAX))
        price = float(np.exp(y_log_clipped))
        if not np.isfinite(price):
            price = float(np.exp(LOG_MAX))
        return JsonResponse({"price": price})
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=400)
