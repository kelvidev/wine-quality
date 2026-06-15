import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder

import config


def split_xy(df, target=config.TARGET):
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def get_feature_groups(X, categorical=config.CATEGORICAL_FEATURES):
    categorical_cols = [c for c in categorical if c in X.columns]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]
    return numeric_cols, categorical_cols


def fit_transformers(X, numeric_cols, categorical_cols):
    scaler = StandardScaler()
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    scaler.fit(X[numeric_cols])
    if categorical_cols:
        encoder.fit(X[categorical_cols])
    return scaler, encoder


def transform_features(X, numeric_cols, categorical_cols, scaler, encoder):
    scaled = scaler.transform(X[numeric_cols])
    numeric_df = pd.DataFrame(scaled, columns=numeric_cols, index=X.index)
    if categorical_cols:
        encoded = encoder.transform(X[categorical_cols])
        encoded_cols = encoder.get_feature_names_out(categorical_cols)
        categorical_df = pd.DataFrame(encoded, columns=encoded_cols, index=X.index)
        return pd.concat([numeric_df, categorical_df], axis=1)
    return numeric_df
