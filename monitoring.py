from pathlib import Path
from catboost import CatBoostClassifier
import pandas as pd
from metrics import calculate_metrics
import argparse
from threading import Event
from prometheus_client import Gauge, start_http_server

def main():
    parser = argparse.ArgumentParser(description="Проверка качества модели")
    parser.add_argument(
        "--data",
        default="data/credit-g_test.csv",
        help="Путь к CSV с признаками и правильными ответами",
    )
    args = parser.parse_args()

    project_folder = Path(__file__).resolve().parent
    model_path = project_folder / "models" / "credit_model.cbm"

    model = CatBoostClassifier()
    model.load_model(str(model_path))

    print("Модель загружена:", model_path)
    print("Количество деревьев:", model.tree_count_)


    df_test = pd.read_csv(project_folder / args.data)

    X_test = df_test[model.feature_names_]
    y_test = df_test["class"]

    y_pred = model.predict(X_test).reshape(-1)

    metrics = calculate_metrics(y_test, y_pred)

    print("Метрики:", metrics)

    f1_gauge = Gauge("model_f1_score", "F1-score; positive class: good")
    f1_gauge.set(metrics["f1"])

    start_http_server(8000, addr="127.0.0.1")
    print("Метрики доступны: http://127.0.0.1:8000/metrics")

    Event().wait()

if __name__ == "__main__":
    main()