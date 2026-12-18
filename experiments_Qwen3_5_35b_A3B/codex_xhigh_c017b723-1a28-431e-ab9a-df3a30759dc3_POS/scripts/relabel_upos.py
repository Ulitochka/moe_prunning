#!/usr/bin/env python3
"""Build POS (word_upos) route CSVs from existing Qwen3.5 POS collection.

The original POS collection stored `word_deprel` labels, but the routing
vectors (`topk_expert_ids`) are label-independent. We re-attach the correct
`word_upos` labels from the cached UD_Russian-SynTagRus CONLLU files, aligned
by `sample_id` + `word_idx` (the same alignment used by paths_collector).
"""
import csv
import os
import time
from pathlib import Path

REPO = Path("/Users/mikhail_d/projects/moe_prunning")
CONLLU_DIR = Path("/Users/mikhail_d/projects/research_moe/data")
SRC_DIR = REPO / "experiments_Qwen3_5_35b_A3B/pos/2026_12_16-04_04_5528e3bbd3_Qwen_Qwen3.5-35B-A3B"
DST_DIR = REPO / "experiments_Qwen3_5_35b_A3B/pos_upos/2026_12_16-04_04_5528e3bbd3_Qwen_Qwen3.5-35B-A3B"

TRAIN_CONLLU = [
    "ru_syntagrus-ud-train-a.conllu",
    "ru_syntagrus-ud-train-b.conllu",
    "ru_syntagrus-ud-train-c.conllu",
]
TEST_CONLLU = "ru_syntagrus-ud-test.conllu"


def parse_conllu(paths):
    samples = []
    tokens = []
    upos = []

    def flush():
        nonlocal tokens, upos
        if tokens:
            samples.append((tokens, upos))
            tokens = []
            upos = []

    for name in paths:
        with open(CONLLU_DIR / name, encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    flush()
                    continue
                if line.startswith("#"):
                    continue
                cols = line.split("\t")
                if len(cols) != 10:
                    continue
                token_id = cols[0]
                if "-" in token_id or "." in token_id:
                    continue
                tokens.append(cols[1])
                upos.append(cols[3])
    flush()
    return samples


def relabel(src_csv, dst_csv, samples):
    os.makedirs(dst_csv.parent, exist_ok=True)
    mismatches = 0
    missing = 0
    rows_written = 0
    t0 = time.time()
    with open(src_csv, encoding="utf-8", newline="") as fin, open(dst_csv, "w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(
            fout,
            fieldnames=["sample_id", "split", "word_idx", "word", "topk_expert_ids", "word_upos"],
        )
        writer.writeheader()
        for row in reader:
            sample_id = int(row["sample_id"])
            word_idx = int(row["word_idx"])
            if sample_id >= len(samples):
                missing += 1
                continue
            tokens, upos = samples[sample_id]
            if word_idx >= len(upos):
                missing += 1
                continue
            if row.get("word") != tokens[word_idx]:
                mismatches += 1
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "split": row["split"],
                    "word_idx": row["word_idx"],
                    "word": tokens[word_idx],
                    "topk_expert_ids": row["topk_expert_ids"],
                    "word_upos": upos[word_idx],
                }
            )
            rows_written += 1
    print(f"{src_csv.name}: rows={rows_written} mismatched_words={mismatches} missing={missing} in {time.time()-t0:.1f}s")


def main():
    t0 = time.time()
    train_samples = parse_conllu(TRAIN_CONLLU)
    test_samples = parse_conllu([TEST_CONLLU])
    print(f"parsed train={len(train_samples)} test={len(test_samples)} in {time.time()-t0:.1f}s")
    relabel(SRC_DIR / "word_routes_train.csv", DST_DIR / "word_routes_train.csv", train_samples)
    relabel(SRC_DIR / "word_routes_test.csv", DST_DIR / "word_routes_test.csv", test_samples)
    print("done")


if __name__ == "__main__":
    main()
