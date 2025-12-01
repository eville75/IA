import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(csv_path="Housing.csv"):
    df = pd.read_csv(csv_path)
    binarias = ['mainroad','guestroom','basement','hotwaterheating','airconditioning','prefarea']
    for col in binarias:
        df[col] = df[col].map({'yes': 1, 'no': 0})
    df = pd.get_dummies(df, columns=['furnishingstatus'], drop_first=True)
    df['area_bedrooms'] = df['area'] * df['bedrooms']
    df['bath_stories'] = df['bathrooms'] * df['stories']
    df['price_log'] = np.log(df['price'])
    df = df.dropna()
    df = df[df['price'] < df['price'].quantile(0.98)]
    df = df[df['price'] > df['price'].quantile(0.02)]
    X = df.drop(['price', 'price_log'], axis=1)
    y = df['price_log']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test

