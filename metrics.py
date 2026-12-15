from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def calculate_metrics(y_true, y_pred):
    """Рассчитать качество и стоимость ошибок; good — положительный класс."""
    cm = confusion_matrix(y_true, y_pred, labels=["good", "bad"])

    error_cost = int(cm[0, 1] + 5 * cm[1, 0])

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label="good"),
        "recall": recall_score(y_true, y_pred, pos_label="good"),
        "f1": f1_score(y_true, y_pred, pos_label="good"),
        "error_cost": error_cost,
    }