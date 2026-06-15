import pandas as pd

import config
import preprocessing
import persistence


def load_artifacts():
    model = persistence.load_pickle(config.MODEL_PATH)
    scaler = persistence.load_pickle(config.SCALER_PATH)
    encoder = persistence.load_pickle(config.ENCODER_PATH)
    metadata = persistence.load_pickle(config.META_PATH)
    return model, scaler, encoder, metadata


def predict(samples, artifacts=None):
    if artifacts is None:
        artifacts = load_artifacts()
    model, scaler, encoder, metadata = artifacts

    df = pd.DataFrame(samples)
    df = df[metadata["feature_order"]]
    X_t = preprocessing.transform_features(
        df, metadata["numeric_cols"], metadata["categorical_cols"], scaler, encoder)
    predictions = model.predict(X_t)
    return predictions


def demo():
    artifacts = load_artifacts()
    samples = [
        {
            "type": "red", "fixed acidity": 7.4, "volatile acidity": 0.70,
            "citric acid": 0.00, "residual sugar": 1.9, "chlorides": 0.076,
            "free sulfur dioxide": 11.0, "total sulfur dioxide": 34.0,
            "density": 0.9978, "pH": 3.51, "sulphates": 0.56, "alcohol": 9.4,
        },
        {
            "type": "white", "fixed acidity": 6.3, "volatile acidity": 0.30,
            "citric acid": 0.34, "residual sugar": 1.6, "chlorides": 0.049,
            "free sulfur dioxide": 14.0, "total sulfur dioxide": 132.0,
            "density": 0.9940, "pH": 3.30, "sulphates": 0.49, "alcohol": 9.5,
        },
    ]
    predictions = predict(samples, artifacts)
    print("Modelo carregado:", artifacts[3]["model_name"])
    for i, (sample, pred) in enumerate(zip(samples, predictions)):
        print("Amostra {} ({}) -> qualidade prevista: {}".format(
            i + 1, sample["type"], pred))


if __name__ == "__main__":
    demo()
