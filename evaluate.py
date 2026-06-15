import metrics


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return metrics.compute_metrics(y_test.values, y_pred)


def print_evaluation(results):
    print("Acuracia global: {:.4f}".format(results["global_accuracy"]))
    print("Sensibilidade (macro): {:.4f}".format(results["sensitivity_macro"]))
    print("Especificidade (macro): {:.4f}".format(results["specificity_macro"]))
    print("F1-score (macro): {:.4f}".format(results["f1_macro"]))
    print("F1-score (ponderado): {:.4f}".format(results["f1_weighted"]))

    print("\nMatriz de confusao (linhas=real, colunas=previsto):")
    print("classes:", results["labels"])
    print(results["confusion_matrix"])

    print("\n{:<8}{:>14}{:>16}{:>12}".format(
        "classe", "sensibilidade", "especificidade", "f1-score"))
    for label in results["labels"]:
        print("{:<8}{:>14.4f}{:>16.4f}{:>12.4f}".format(
            label,
            results["sensitivity_per_class"][label],
            results["specificity_per_class"][label],
            results["f1_per_class"][label]))
