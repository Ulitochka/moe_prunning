import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.request import urlopen

from datasets import Dataset, DownloadConfig, load_dataset
from tabulate import tabulate

DATA_SAVE_DIR = Path("/Users/mikhail_d/projects/research_moe/data")


def load_syntagrus_splits(hf_token: str = None) -> Tuple[Dataset, Dataset]:
    """Load train/test splits for Universal Dependencies Russian Syntagrus."""
    base_kwargs = {
        "path": "universal-dependencies/universal_dependencies",
        "name": "ru_syntagrus",
    }
    if hf_token:
        base_kwargs["token"] = hf_token

    def _variants(kwargs: Dict[str, Any]) -> List[Dict[str, Any]]:
        variants = [kwargs]
        if "token" in kwargs:
            # Dataset is public; a stale token should not block loading.
            no_token_kwargs = dict(kwargs)
            no_token_kwargs.pop("token", None)
            variants.append(no_token_kwargs)
        return variants

    def _load_pair(kwargs_variant: Dict[str, Any], local_files_only: bool) -> Tuple[Dataset, Dataset]:
        load_extra = {}
        if local_files_only:
            load_extra["download_config"] = DownloadConfig(local_files_only=True)

        train_ds = load_dataset(split="train", **kwargs_variant, **load_extra)
        try:
            test_ds = load_dataset(split="test", **kwargs_variant, **load_extra)
        except Exception as test_exc:
            # Some UD builders expose validation instead of test.
            try:
                test_ds = load_dataset(split="validation", **kwargs_variant, **load_extra)
            except Exception:
                raise test_exc
        return train_ds, test_ds

    last_error = None
    for local_only in (False, True):
        for kwargs_variant in _variants(base_kwargs):
            try:
                return _load_pair(kwargs_variant, local_files_only=local_only)
            except Exception as exc:
                last_error = exc

    def _parse_conllu_to_dataset(conllu_text: str) -> Dataset:
        samples: List[Dict[str, Any]] = []
        sentence_tokens: List[List[str]] = []
        sentence_id = 0

        def flush_sentence() -> None:
            nonlocal sentence_id, sentence_tokens
            if not sentence_tokens:
                return
            parsed = {
                "id": str(sentence_id),
                "tokens": [],
                "lemmas": [],
                "upos": [],
                "xpos": [],
                "feats": [],
                "head": [],
                "deprel": [],
                "deps": [],
                "misc": [],
            }
            for cols in sentence_tokens:
                token_id = cols[0]
                if "-" in token_id or "." in token_id:
                    # Skip multiword tokens and empty nodes.
                    continue
                parsed["tokens"].append(cols[1])
                parsed["lemmas"].append(cols[2])
                parsed["upos"].append(cols[3])
                parsed["xpos"].append(cols[4])
                parsed["feats"].append(cols[5])
                parsed["head"].append(cols[6])
                parsed["deprel"].append(cols[7])
                parsed["deps"].append(cols[8])
                parsed["misc"].append(cols[9])
            if parsed["tokens"]:
                samples.append(parsed)
                sentence_id += 1
            sentence_tokens = []

        for raw_line in conllu_text.splitlines():
            line = raw_line.strip()
            if not line:
                flush_sentence()
                continue
            if line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) != 10:
                continue
            sentence_tokens.append(cols)
        flush_sentence()
        return Dataset.from_list(samples)

    def _load_conllu_from_url(url: str) -> str:
        file_name = url.rsplit("/", 1)[-1]
        with urlopen(url, timeout=30) as response:
            total_bytes_header = response.headers.get("Content-Length")
            total_bytes = int(total_bytes_header) if total_bytes_header else None
            chunk_size = 1024 * 256
            downloaded = 0
            chunks: List[bytes] = []

            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                chunks.append(chunk)
                downloaded += len(chunk)

                if total_bytes:
                    progress = downloaded / total_bytes
                    bar_len = 30
                    filled = int(bar_len * progress)
                    bar = "#" * filled + "-" * (bar_len - filled)
                    print(
                        f"\rDownloading {file_name}: [{bar}] {progress * 100:6.2f}% "
                        f"({downloaded / (1024 * 1024):.2f}/{total_bytes / (1024 * 1024):.2f} MB)",
                        end="",
                        flush=True,
                    )
                else:
                    print(
                        f"\rDownloading {file_name}: {downloaded / (1024 * 1024):.2f} MB",
                        end="",
                        flush=True,
                    )

            print()
            return b"".join(chunks).decode("utf-8")

    def _load_conllu_from_cache_or_url(url: str) -> str:
        DATA_SAVE_DIR.mkdir(parents=True, exist_ok=True)
        file_name = url.rsplit("/", 1)[-1]
        local_path = DATA_SAVE_DIR / file_name

        if local_path.exists():
            print(f"Using cached dataset file: {local_path}")
            return local_path.read_text(encoding="utf-8")

        conllu_text = _load_conllu_from_url(url)
        local_path.write_text(conllu_text, encoding="utf-8")
        print(f"Saved dataset file to: {local_path}")
        return conllu_text

    try:
        train_urls = [
            "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-SynTagRus/master/ru_syntagrus-ud-train-a.conllu",
            "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-SynTagRus/master/ru_syntagrus-ud-train-b.conllu",
            "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-SynTagRus/master/ru_syntagrus-ud-train-c.conllu",
        ]
        test_url = "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-SynTagRus/master/ru_syntagrus-ud-test.conllu"
        train_conllu = "\n".join(_load_conllu_from_cache_or_url(url) for url in train_urls)
        train_dataset = _parse_conllu_to_dataset(train_conllu)
        test_dataset = _parse_conllu_to_dataset(_load_conllu_from_cache_or_url(test_url))
        return train_dataset, test_dataset
    except Exception as fallback_exc:
        raise RuntimeError(
            "Failed to load UD ru_syntagrus dataset from both Hugging Face and UD GitHub. "
            "Check network/proxy access or provide local cached data."
        ) from fallback_exc


def _update_counter(counter: Counter, values: Any) -> None:
    if values is None:
        return
    if isinstance(values, list):
        for value in values:
            if value is not None:
                counter[str(value)] += 1
        return
    counter[str(values)] += 1


def _update_morph_features(counter: Counter, feats: Any) -> None:
    if feats is None:
        return
    feat_values = feats if isinstance(feats, list) else [feats]
    for feat in feat_values:
        if feat in (None, "_"):
            continue
        for feat_part in str(feat).split("|"):
            feat_part = feat_part.strip()
            if feat_part and feat_part != "_":
                counter[feat_part] += 1


def _update_syntax_deps(counter: Counter, deps_values: Any) -> None:
    if deps_values is None:
        return
    dep_items = deps_values if isinstance(deps_values, list) else [deps_values]
    for dep_item in dep_items:
        if dep_item in (None, "_"):
            continue
        for edge in str(dep_item).split("|"):
            edge = edge.strip()
            if not edge or edge == "_":
                continue
            relation = edge.split(":", 1)[1] if ":" in edge else edge
            counter[relation] += 1


def _log_counter_table(
    logger: logging.Logger,
    title: str,
    counter: Counter,
) -> None:
    if not counter:
        logger.info("%s: no labels found", title)
        return
    rows = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    table = tabulate(rows, headers=["label", "count"], tablefmt="github")
    logger.info("%s (unique=%d)\n%s", title, len(counter), table)


def log_ud_class_statistics(
    train_dataset: Dataset,
    test_dataset: Dataset,
    logger: logging.Logger,
) -> None:
    """
    Calculate UD class statistics across train+test splits.

    Morphology: UPOS, XPOS, FEATS
    Syntax: DEPREL relations
    """
    morphology = {
        "upos": Counter(),
        "xpos": Counter(),
        "feats": Counter(),
    }
    syntax = {"deprel": Counter()}

    for split_name, dataset in (("train", train_dataset), ("test", test_dataset)):
        logger.info("Collecting UD class stats for split=%s, size=%d", split_name, len(dataset))
        for sample in dataset:
            _update_counter(morphology["upos"], sample.get("upos"))
            _update_counter(morphology["xpos"], sample.get("xpos"))
            _update_morph_features(morphology["feats"], sample.get("feats"))
            _update_counter(syntax["deprel"], sample.get("deprel"))

    logger.info("=== Morphology class statistics ===")
    _log_counter_table(logger, "UPOS tags", morphology["upos"])
    _log_counter_table(logger, "XPOS tags", morphology["xpos"])
    _log_counter_table(logger, "Morphological features (FEATS)", morphology["feats"])

    logger.info("=== Syntax class statistics ===")
    _log_counter_table(logger, "Dependency relations (DEPREL)", syntax["deprel"])
