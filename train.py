import math

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import config
import data_loader
import preprocessing
import persistence
import evaluate


def get_candidate_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(
            random_state=config.RANDOM_STATE),
    }


def resolve_n_splits(y):
    min_class = int(y.value_counts().min())
    return max(2, min(config.MAX_FOLDS, min_class))


def build_smote(y, n_splits):
    min_class = int(y.value_counts().min())
    fold_min = min_class - math.ceil(min_class / n_splits)
    k_neighbors = max(1, fold_min - 1)
    return SMOTE(random_state=config.RANDOM_STATE, k_neighbors=k_neighbors)


def make_pipeline(model, smote):
    return ImbPipeline([("smote", smote), ("clf", model)])


def cross_validate_models(models, X, y, smote, cv):
    scores = {}
    for name, model in models.items():
        pipeline = make_pipeline(model, smote)
        result = cross_val_score(pipeline, X, y, cv=cv, scoring="f1_macro", n_jobs=-1)
        scores[name] = (result.mean(), result.std())
    return scores


def select_best(scores):
    return max(scores.items(), key=lambda item: item[1][0])[0]


def run_training():
    df = data_loader.build_combined_dataset()
    X, y = preprocessing.split_xy(df)
    numeric_cols, categorical_cols = preprocessing.get_feature_groups(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y)

    scaler, encoder = preprocessing.fit_transformers(
        X_train, numeric_cols, categorical_cols)
    X_train_t = preprocessing.transform_features(
        X_train, numeric_cols, categorical_cols, scaler, encoder)
    X_test_t = preprocessing.transform_features(
        X_test, numeric_cols, categorical_cols, scaler, encoder)

    n_splits = resolve_n_splits(y_train)
    smote = build_smote(y_train, n_splits)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                         random_state=config.RANDOM_STATE)

    scores = cross_validate_models(get_candidate_models(), X_train_t, y_train, smote, cv)

    print("Validacao cruzada com SMOTE (StratifiedKFold k={}, k_neighbors={}, metrica=f1_macro):".format(
        n_splits, smote.k_neighbors))
    for name, (mean, std) in scores.items():
        print("  {:<18} f1_macro = {:.4f} (+/- {:.4f})".format(name, mean, std))

    best_name = select_best(scores)
    print("\nMelhor metaestimador: {}".format(best_name))

    best_pipeline = make_pipeline(get_candidate_models()[best_name], smote)
    best_pipeline.fit(X_train_t, y_train)

    print("\nDesempenho no conjunto de teste ({} amostras):".format(len(y_test)))
    results = evaluate.evaluate_model(best_pipeline, X_test_t, y_test)
    evaluate.print_evaluation(results)

    metadata = {
        "model_name": best_name,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "feature_order": list(X.columns),
        "cv_scores": scores,
    }
    persistence.save_pickle(best_pipeline, config.MODEL_PATH)
    persistence.save_pickle(scaler, config.SCALER_PATH)
    persistence.save_pickle(encoder, config.ENCODER_PATH)
    persistence.save_pickle(metadata, config.META_PATH)
    print("\nArtefatos salvos em:", config.MODELS_DIR)
    return best_pipeline, results


if __name__ == "__main__":
    run_training()
