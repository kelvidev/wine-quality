import pandas as pd

import config


def read_column_names(path=config.NAMES_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def read_wine_file(path, wine_type, columns):
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip() for c in df.columns]
    df = df[columns]
    df.insert(0, "type", wine_type)
    return df


def build_combined_dataset(red_path=config.RED_PATH, white_path=config.WHITE_PATH,
                           names_path=config.NAMES_PATH, save_path=config.COMBINED_PATH):
    columns = read_column_names(names_path)
    red = read_wine_file(red_path, "red", columns)
    white = read_wine_file(white_path, "white", columns)
    combined = pd.concat([red, white], ignore_index=True)
    combined.to_csv(save_path, index=False)
    return combined


def load_combined_dataset(path=config.COMBINED_PATH):
    return pd.read_csv(path)
