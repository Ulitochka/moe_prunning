"""Export a small cached feature subset for the Create ML prototype."""

import argparse
import csv
from pathlib import Path

from paths_cls.data_tools.feature_cache import load_feature_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=50_000)
    parser.add_argument("--test-rows", type=int, default=2_000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, limit in (("train", args.train_rows), ("test", args.test_rows)):
        data = load_feature_cache(
            args.cache_dir, split, context_window=2, data_dir=args.data_dir,
            feature_column="topk_expert_ids", label_column="word_deprel",
        )
        x, y = data["x"][:limit], data["y"][:limit]
        path = args.output_dir / f"{split}.csv"
        with path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.writer(target)
            writer.writerow([f"f{i}" for i in range(x.shape[1])] + ["target"])
            for row, label in zip(x, y):
                writer.writerow([float(value) for value in row] + [str(label)])
        print(f"{split}: {len(y)} rows -> {path}")


if __name__ == "__main__":
    main()
