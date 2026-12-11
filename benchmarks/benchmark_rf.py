"""Измерить исходный sklearn пайплайн без изменения его конфигурации.

CSV и числовой кэш используют одну модель и один test. Раздельные времена
показывают, какая часть выигрыша относится к подготовке данных, а какая — к
самому обучению. JSON содержит настройки и версии среды для повторного замера.
"""

import argparse
import json
import platform
import statistics
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import psutil
import sklearn
from omegaconf import OmegaConf
from sklearn.metrics import classification_report

from paths_cls.data_tools.feature_extractor import ContextFeatureExtractor
from paths_cls.data_tools.preprocessor import ClsPreprocessor
from paths_cls.data_tools.feature_cache import load_feature_cache
from paths_cls.models import build_random_forest_pipeline


class PeakMemory:
    """Периодически измерять RSS текущего процесса во время полного прогона.

    Это пиковая резидентная память процесса, а не суммарная память системы.
    Короткие пики между опросами с шагом 50 мс могут остаться незамеченными.
    """
    def __init__(self):
        self.process = psutil.Process()
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.peak = self.process.memory_info().rss
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def timed(call):
    """Вернуть результат функции и её прошедшее монотонное время в секундах."""
    start = time.perf_counter()
    value = call()
    return value, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("paths_cls/configs/random_forest.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--prune-ration", default="no")
    parser.add_argument("--layers-position", default="no")
    parser.add_argument("--save-model", type=Path)
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--latency-repeats", type=int, default=20)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    data_cfg = cfg.data_config
    preprocessor = ClsPreprocessor(args.prune_ration, args.layers_position)
    extractor = ContextFeatureExtractor(int(data_cfg.context_window))
    train_csv = args.data_dir / "word_routes_train.csv"
    test_csv = args.data_dir / "word_routes_test.csv"
    total_start = time.perf_counter()

    with PeakMemory() as memory:
        if args.feature_cache:
            # Старый --limit считает сырые CSV строки, включая пропущенные.
            # Срез готового кэша считал бы уже принятые строки и менял выборку.
            if args.train_limit or args.test_limit:
                raise ValueError("Row limits cannot be combined with --feature-cache")
            train, train_load = timed(lambda: load_feature_cache(
                args.feature_cache, "train", args.prune_ration, args.layers_position,
                int(data_cfg.context_window), args.data_dir, data_cfg.feature_column,
                data_cfg.label_column,
            ))
            test, test_load = timed(lambda: load_feature_cache(
                args.feature_cache, "test", args.prune_ration, args.layers_position,
                int(data_cfg.context_window), args.data_dir, data_cfg.feature_column,
                data_cfg.label_column,
            ))
            x_train, y_train = train["x"], train["y"]
            x_test, y_test = test["x"], test["y"]
            # load_feature_cache уже построил контекст; его время входит в
            # train_load/test_load и не должно учитываться второй раз.
            train_context = test_context = 0.0
        else:
            # Это буквальный путь существующего path_cls: разбор CSV, затем
            # ContextFeatureExtractor для train и test по отдельности.
            (x_train, y_train, train_rows), train_load = timed(
                lambda: preprocessor.load_xy_from_csv(
                    str(train_csv), data_cfg.feature_column, data_cfg.label_column, args.train_limit
                )
            )
            (x_test, y_test, test_rows), test_load = timed(
                lambda: preprocessor.load_xy_from_csv(
                    str(test_csv), data_cfg.feature_column, data_cfg.label_column, args.test_limit
                )
            )
            x_train, train_context = timed(lambda: extractor.transform(x_train, train_rows))
            x_test, test_context = timed(lambda: extractor.transform(x_test, test_rows))

        # Конструктор из проекта гарантирует те же гиперпараметры и Pipeline,
        # что и обычный запуск классификатора, включая class_weight и n_jobs.
        model = build_random_forest_pipeline(cfg.model_config)
        _, fit_seconds = timed(lambda: model.fit(x_train, y_train))
        y_pred, predict_seconds = timed(lambda: model.predict(x_test))
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

        # Первый вызов может включать разовый прогрев. Отдельно измеряем
        # одиночный запрос и большой пакет, поскольку их стоимость различна.
        model.predict(x_test[:1])
        latencies = []
        for _ in range(args.latency_repeats):
            _, elapsed = timed(lambda: model.predict(x_test[:1]))
            latencies.append(elapsed)

        save_seconds = None
        if args.save_model:
            # Сериализация полного леса даёт очень большой файл. Её время
            # записываем отдельно, чтобы можно было сравнить прогоны без неё.
            args.save_model.parent.mkdir(parents=True, exist_ok=True)
            _, save_seconds = timed(lambda: joblib.dump(model, args.save_model))

        total_seconds = time.perf_counter() - total_start

    # Сохраняем абсолютные пути и размер исходных файлов: одинаковое имя
    # конфигурации не гарантирует, что два прогона использовали одну выборку.
    result = {
        "backend": "sklearn_random_forest",
        "config": OmegaConf.to_container(cfg, resolve=True),
        "input": {
            "train_csv": str(train_csv.resolve()),
            "test_csv": str(test_csv.resolve()),
            "train_csv_bytes": train_csv.stat().st_size,
            "test_csv_bytes": test_csv.stat().st_size,
            "train_limit": args.train_limit,
            "test_limit": args.test_limit,
            "feature_cache": str(args.feature_cache.resolve()) if args.feature_cache else None,
            "prune_ration": args.prune_ration,
            "layers_position": args.layers_position,
        },
        "environment": {
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "physical_memory_bytes": psutil.virtual_memory().total,
        },
        "data": {
            "train_rows": len(y_train),
            "test_rows": len(y_test),
            "feature_dim": x_train.shape[1],
            "classes": len(np.unique(y_train)),
            "matrix_bytes": int(x_train.nbytes + x_test.nbytes),
        },
        "seconds": {
            "train_load": train_load,
            "test_load": test_load,
            "train_context": train_context,
            "test_context": test_context,
            "fit": fit_seconds,
            "predict_test": predict_seconds,
            "save_model": save_seconds,
            "total": total_seconds,
        },
        "prediction": {
            "test_rows_per_second": len(y_test) / predict_seconds,
            "single_row_median_ms": statistics.median(latencies) * 1000,
            "single_row_min_ms": min(latencies) * 1000,
            "latency_repeats": args.latency_repeats,
        },
        "memory": {"peak_rss_bytes": memory.peak},
        "quality": {
            "accuracy": report["accuracy"],
            "macro_f1": report["macro avg"]["f1-score"],
            "weighted_f1": report["weighted avg"]["f1-score"],
            "per_class": {
                label: metrics
                for label, metrics in report.items()
                if label not in {"accuracy", "macro avg", "weighted avg"}
            },
        },
        "model_path": str(args.save_model.resolve()) if args.save_model else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "data": result["data"],
        "seconds": result["seconds"],
        "peak_rss_gb": round(memory.peak / 1e9, 3),
        "macro_f1": result["quality"]["macro_f1"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
