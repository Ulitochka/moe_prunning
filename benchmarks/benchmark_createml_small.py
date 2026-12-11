"""Оценить sklearn на том же малом CSV, что использовал Create ML.

Глубина и доли выборок похожи, но гиперпараметры двух библиотек не полностью
эквивалентны. Этот скрипт даёт ориентир по времени, а не честное сравнение
идентичных деревьев или доказательство превосходства качества.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Чтение CSV остаётся вне fit_seconds: Swift прототип тоже отдельно
    # выводит время загрузки DataFrame и время создания модели.
    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    x_train, y_train = train.drop(columns="target").to_numpy(dtype="float32"), train["target"]
    x_test, y_test = test.drop(columns="target").to_numpy(dtype="float32"), test["target"]
    results = {}
    for trees in (1, 5):
        # class_weight=None, потому что у проверенного Create ML API нет
        # прямого аналога balanced из основной конфигурации проекта.
        model = RandomForestClassifier(
            n_estimators=trees, criterion="gini", max_depth=12,
            max_features=0.05, max_samples=0.8, bootstrap=True,
            class_weight=None, random_state=42, n_jobs=-1,
        )
        start = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        predictions = model.predict(x_test)
        results[str(trees)] = {
            "fit_seconds": fit_seconds,
            "predict_seconds": time.perf_counter() - start,
            "accuracy": accuracy_score(y_test, predictions),
            "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
