import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

RED_PATH = os.path.join(DATA_DIR, "winequality-red.csv")
WHITE_PATH = os.path.join(DATA_DIR, "winequality-white.csv")
NAMES_PATH = os.path.join(DATA_DIR, "winequality.names")
COMBINED_PATH = os.path.join(DATA_DIR, "winequality-all.csv")

MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODELS_DIR, "encoder.pkl")
META_PATH = os.path.join(MODELS_DIR, "metadata.pkl")

TARGET = "quality"
CATEGORICAL_FEATURES = ["type"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_FOLDS = 5
