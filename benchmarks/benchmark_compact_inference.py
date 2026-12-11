"""Измерить GPU инференс после повторной загрузки компактной модели.

Так проверяется и сам формат .npz: скорость модели, оставшейся в памяти после
обучения, не доказывает, что сохранённый артефакт пригоден для использования.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from paths_cls.data_tools.feature_cache import load_feature_cache
from paths_cls.mlx_forest import MLXForestClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Время загрузки модели отделено от чтения test и компиляции Metal ядра.
    start = time.perf_counter()
    model = MLXForestClassifier.load_compact(args.model)
    load_seconds = time.perf_counter() - start
    test = load_feature_cache(
        args.cache_dir, "test", context_window=2, data_dir=args.data_dir,
        feature_column="topk_expert_ids", label_column="word_deprel",
    )
    x, y = test["x"], test["y"]
    # Разовый JIT и прогрев не включаем в пропускную способность большого
    # пакета. Для одиночного запроса ниже измеряем уже прогретый путь.
    model.predict_gpu(x[:1])
    start = time.perf_counter()
    predictions = model.predict_gpu(x)
    predict_seconds = time.perf_counter() - start
    latencies = []
    for _ in range(20):
        start = time.perf_counter()
        model.predict_gpu(x[:1])
        latencies.append(time.perf_counter() - start)
    result = {
        "model_bytes": args.model.stat().st_size,
        "load_seconds": load_seconds,
        "test_rows": len(y),
        "predict_seconds": predict_seconds,
        "rows_per_second": len(y) / predict_seconds,
        "single_row_median_ms": statistics.median(latencies) * 1000,
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(y, predictions, average="macro", zero_division=0),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
