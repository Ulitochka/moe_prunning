"""Один раз преобразовать маршруты из CSV в повторно используемые .npy.

Манифест создаётся рядом с массивами. Обучение затем открывает их через
memory map, применяет нужный pruning и строит контекст для конкретного запуска.
"""

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from paths_cls.data_tools.feature_cache import build_feature_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("paths_cls/configs/random_forest.yaml"))
    args = parser.parse_args()
    # Берём имена колонок из того же конфига, который использует path_cls:
    # так кэш не привязан к жёстко записанному полю конкретной задачи.
    config = OmegaConf.load(args.config).data_config
    result = build_feature_cache(
        args.data_dir, args.cache_dir, config.feature_column, config.label_column
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
