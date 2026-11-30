"""Проверка сохранённой модели на сырой выгрузке варианта 30."""

import argparse
from pathlib import Path

import joblib

from modules.data import TARGET, read_raw_csv, read_target
from modules.evaluation import regression_metrics

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_pipeline.joblib"


def run_inference(test_path):
    raw = read_raw_csv(test_path)
    frame = raw.frame()
    if len(frame) < 2:
        raise ValueError("Для расчёта R² нужны хотя бы две тестовые строки")
    y = read_target(frame)
    pipeline = joblib.load(MODEL_PATH)
    prediction = pipeline.predict(frame.drop(columns=TARGET))
    metrics = regression_metrics(y, prediction)
    formatted = "|".join(f"{name}={value:.10g}" for name, value in metrics.items())
    predictions_path = test_path.with_name(f"{test_path.stem}_predicts.csv")
    metrics_path = test_path.with_name(f"{test_path.stem}_metrics.txt")
    raw.save_predictions(predictions_path, prediction)
    metrics_path.write_text(formatted + "\n", encoding="utf-8")
    print(formatted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test_path", required=True, type=Path, help="сырой тестовый CSV")
    args = parser.parse_args()
    run_inference(args.test_path)


if __name__ == "__main__":
    main()
