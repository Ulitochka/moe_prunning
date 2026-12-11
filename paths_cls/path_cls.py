import argparse
import csv
import json
import logging
import os
import random
import shutil
import sys
import time
from uuid import uuid4

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from hydra.experimental import compose, initialize
from omegaconf import OmegaConf
from data_tools.preprocessor import ClsPreprocessor
from data_tools.feature_extractor import ContextFeatureExtractor
from data_tools.feature_cache import load_feature_cache

try:
    from paths_cls.models import (
        build_gradient_boosting_pipeline,
        build_logreg_pipeline,
        build_random_forest_pipeline,
    )
except ModuleNotFoundError:
    # Fallback for direct script execution from inside `paths_cls`.
    from models import (
        build_gradient_boosting_pipeline,
        build_logreg_pipeline,
        build_random_forest_pipeline,
    )


random.seed(42)
np.random.seed(42)



class TeeLogger:
    """Redirects stdout to both console and log file."""

    def __init__(self, log_file: str, terminal):
        self.terminal = terminal
        self.log_file = open(log_file, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def fileno(self):
        return self.terminal.fileno()

    def isatty(self):
        return self.terminal.isatty()

    @property
    def encoding(self):
        return getattr(self.terminal, "encoding", "utf-8")

    def close(self):
        self.log_file.close()

    def __del__(self):
        try:
            self.log_file.close()
        except Exception:
            pass


def setup_logging(log_path: str) -> logging.Logger:
    """Setup logging to both console and file."""
    log_file = os.path.join(log_path, "train.log")
    logger = logging.getLogger("token_cls")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(message)s"))

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    if not isinstance(sys.stdout, TeeLogger):
        sys.stdout = TeeLogger(log_file, sys.stdout)
    if not isinstance(sys.stderr, TeeLogger):
        sys.stderr = TeeLogger(log_file, sys.stderr)
    return logger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_path", type=str, required=True)
    parser.add_argument("--config_id", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--limit", action="store_true", required=False)
    parser.add_argument("--prune_ration", type=str, required=False, default="no")
    parser.add_argument("--layers_position", type=str, required=False, default="no")
    parser.add_argument("--feature_cache", type=str, required=False)
    args = parser.parse_args()

    initialize(config_path='configs')
    config_name = args.config_id.removesuffix(".yaml")
    full_cfg = compose(config_name=config_name)
    model_config = full_cfg['model_config']
    data_config = full_cfg['data_config']
    output_config = full_cfg.get('output_config', {})

    model_name_for_exp = f'{args.config_id}_pr_{args.prune_ration}_{args.layers_position}'
    experiment_id = time.strftime('%Y_%m_%d-%H_%M_%S') + str(uuid4())[:8] + f"_{str(model_name_for_exp).replace('/', '_')}"
    new_res_path = os.path.join(args.experiment_path, f"{experiment_id}")
    if not os.path.exists(new_res_path):
        os.makedirs(new_res_path)

    # Setup logging to file and console
    logger = setup_logging(new_res_path)
    logger.info(f"Experiment ID: {experiment_id}")
    logger.info(f"Results path: {new_res_path}")
    logger.info("=" * 50)
    logger.info("Experiment arguments:")
    for arg_name, arg_value in vars(args).items():
        logger.info(f"  {arg_name}: {arg_value}")
    logger.info("=" * 50)

    # Copy config file to results directory
    config_src_path = os.path.join(os.path.dirname(__file__), 'configs', f'{config_name}.yaml')
    config_dst_path = os.path.join(new_res_path, f'{args.config_id}.yaml')
    if os.path.exists(config_src_path):
        shutil.copy2(config_src_path, config_dst_path)
        print(f"Config copied to: {config_dst_path}")
    else:
        print(f"Warning: Config file not found: {config_src_path}")

    train_csv = os.path.join(args.data_path, "word_routes_train.csv")
    test_csv = os.path.join(args.data_path, "word_routes_test.csv")
    feature_col = data_config["feature_column"]
    label_col = data_config["label_column"]
    context_window = int(data_config.get("context_window", 2))
    logger.info("Train CSV: %s", train_csv)
    logger.info("Test CSV: %s", test_csv)
    logger.info("Context window: %d (left=%d, right=%d)", context_window, context_window, context_window)

    train_nrows = 500000 if args.limit else None
    test_nrows = 2000 if args.limit else None

    preprocessor = ClsPreprocessor(
        prune_ration=args.prune_ration,
        layers_position=args.layers_position,
    )
    feature_extractor = ContextFeatureExtractor(context_window=context_window)

    if args.feature_cache:
        # Кэш содержит только сырые ID экспертов и метаданные. Pruning и
        # контекст применяются при загрузке, поэтому один кэш подходит для
        # всех экспериментов с разными слоями и размерами окна.
        if args.limit:
            # --limit исходно ограничивал число строк до фильтрации пустых
            # значений; срез .npy после фильтрации выбрал бы другие примеры.
            raise ValueError("--limit and --feature_cache cannot be combined")
        train = load_feature_cache(
            args.feature_cache, "train", args.prune_ration, args.layers_position, context_window,
            data_dir=args.data_path, feature_column=feature_col, label_column=label_col,
        )
        test = load_feature_cache(
            args.feature_cache, "test", args.prune_ration, args.layers_position, context_window,
            data_dir=args.data_path, feature_column=feature_col, label_column=label_col,
        )
        x_train, y_train = train["x"], train["y"]
        x_test, y_test = test["x"], test["y"]
        # Отчёт ниже пишет sample_id/word_idx/word для каждой строки test.
        # Восстанавливаем ту же структуру из массивов кэша без чтения CSV.
        test_df = [
            {"sample_id": sample_id, "split": "test", "word_idx": word_idx, "word": word}
            for sample_id, word_idx, word in zip(
                test["sample_ids"], test["word_indices"], test["words"]
            )
        ]
    else:
        x_train, y_train, train_df = preprocessor.load_xy_from_csv(
            train_csv, feature_col, label_col, nrows=train_nrows
        )
        x_test, y_test, test_df = preprocessor.load_xy_from_csv(
            test_csv, feature_col, label_col, nrows=test_nrows
        )
        x_train = feature_extractor.transform(x_train, train_df)
        x_test = feature_extractor.transform(x_test, test_df)

    if args.limit:
        logger.info("Limit mode enabled: train=%d test=%d", len(x_train), len(x_test))

    logger.info("Loaded train/test: train=%d test=%d", len(x_train), len(x_test))
    logger.info("Feature dim: %d", x_train.shape[1])

    model_type = str(model_config.get("model_type", "logreg")).lower()
    if model_type == "logreg":
        model = build_logreg_pipeline(model_config)
    elif model_type in {"random_forest", "rf"}:
        model = build_random_forest_pipeline(model_config)
    elif model_type in {"gradient_boosting", "gb"}:
        model = build_gradient_boosting_pipeline(model_config)
    else:
        raise ValueError(
            "Unsupported model type "
            f"'{model_type}'. Use one of: logreg, random_forest, rf, gradient_boosting, gb."
        )
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    report_text = classification_report(
        y_test,
        y_pred,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test,
        y_pred,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    logger.info("\n%s", report_text)

    model_path = os.path.join(new_res_path, output_config["model_filename"])
    report_path = os.path.join(new_res_path, output_config["report_filename"])
    report_json_path = os.path.join(new_res_path, output_config["report_json_filename"])
    pred_path = os.path.join(new_res_path, output_config["predictions_filename"])
    confusion_matrix_path = os.path.join(new_res_path, output_config["confusion_matrix_filename"])

    joblib.dump(model, model_path)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    # Build and save confusion matrix on test split.
    labels = sorted(set(y_test) | set(y_pred))
    fig_size = max(8, min(24, int(len(labels) * 0.8)))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=labels,
        cmap="Blues",
        xticks_rotation=90,
        values_format="d",
        ax=ax,
        colorbar=False,
    )
    ax.set_title("Confusion Matrix (test)")
    fig.tight_layout()
    fig.savefig(confusion_matrix_path, dpi=200)
    plt.close(fig)

    with open(pred_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = ["sample_id", "split", "word_idx", "word", "y_true", "y_pred"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, (true_label, pred_label) in enumerate(zip(y_test, y_pred)):
            row = test_df[idx] if idx < len(test_df) else {}
            writer.writerow(
                {
                    "sample_id": row.get("sample_id", ""),
                    "split": row.get("split", ""),
                    "word_idx": row.get("word_idx", ""),
                    "word": row.get("word", ""),
                    "y_true": true_label,
                    "y_pred": pred_label,
                }
            )

    logger.info("Model saved: %s", model_path)
    logger.info("Classification report saved: %s", report_path)
    logger.info("Classification report (json) saved: %s", report_json_path)
    logger.info("Confusion matrix saved: %s", confusion_matrix_path)
    logger.info("Predictions saved: %s", pred_path)
