import os
import sys
import time
import argparse
import logging
import inspect
from uuid import uuid4
import warnings
import json
import random
import shutil
from typing import List, Dict, Tuple, Any

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorWithPadding
)
from hydra.experimental import compose, initialize
from omegaconf import OmegaConf
import transformers
from data_tools.datasets_module import load_syntagrus_splits, log_ud_class_statistics
from data_tools.preprocessor import ClsPreprocessor
from data_tools.utils import log_first_token_class_pairs, collect_moe_layer_expert_counts
from routing_extractor import TopKRoutingExtractor
from routing_writer import RoutingShardWriter

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"

random.seed(100500)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*Trainer.tokenizer is now deprecated.*")



class TeeLogger:
    """Redirects stdout to both console and log file."""
    def __init__(self, log_file: str, terminal):
        self.terminal = terminal
        self.log_file = open(log_file, 'a', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def fileno(self):
        # Needed by libraries (e.g. vLLM) that access low-level stdout fd.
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
        except:
            pass


def load_json_per_string(path2data: str) -> List:
    data = []
    with open(path2data, encoding="utf-8") as file:
        for line in file:
            data.append(json.loads(line.rstrip()))
    return data


def setup_logging(log_path: str) -> logging.Logger:
    """Setup logging to both console and file."""
    log_file = os.path.join(log_path, "train.log")
    
    # Create logger
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    
    # Clear existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # File handler
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    # Setup transformers logging to file
    transformers.logging.set_verbosity_info()
    transformers_logger = transformers.logging.get_logger()
    # Remove existing file handlers from transformers logger
    transformers_logger.handlers = [h for h in transformers_logger.handlers if not isinstance(h, logging.FileHandler)]
    transformers_logger.addHandler(file_handler)
    
    # Redirect stdout/stderr to also write to log file
    # Only redirect if not already redirected
    if not isinstance(sys.stdout, TeeLogger):
        sys.stdout = TeeLogger(log_file, sys.stdout)
    if not isinstance(sys.stderr, TeeLogger):
        sys.stderr = TeeLogger(log_file, sys.stderr)
    
    return logger


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_path', type=str, required=True)
    parser.add_argument('--limit', action='store_true', required=False)
    parser.add_argument('--start_example', type=int, default=0, required=False)
    parser.add_argument('--config_id', type=str, required=True)
    args = parser.parse_args()

    # Загружаем hydra-конфиг и раскладываем его на логические секции.
    initialize(config_path='configs')
    config_name = args.config_id.removesuffix(".yaml")
    full_cfg = compose(config_name=config_name)
    model_config = full_cfg['model_config']
    data_config = full_cfg['data_config']
    routing_config = full_cfg.get('routing_config', {})
    hf_token = model_config.get("token")
    if hf_token:
        # Needed for internal model loads inside TRL/vLLM paths (e.g. GRPOTrainer with model repo id).
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGINGFACE_HUB_TOKEN"] = hf_token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

    # Определяем доступное устройство и чистим кэш перед стартом,
    # чтобы уменьшить риск OOM на повторных прогонах.
    if torch.cuda.is_available():
        device_type = "cuda"
    elif torch.backends.mps.is_available():
        device_type = "mps"
    else:
        device_type = "cpu"
    device = torch.device(device_type)
    print(f"Using device: {device_type}")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if device_type == "mps":
        torch.mps.empty_cache()
        torch.mps.synchronize()
    elif device_type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # Уникальный id эксперимента: timestamp + короткий uuid + имя модели.
    # Это позволяет хранить каждый запуск в отдельной директории.
    model_name_for_exp = model_config.get("model", model_config.get("target_model", "model"))
    experiment_id = time.strftime('%Y_%m_%d-%H_%M_%S') + str(uuid4())[:8] + f"_{str(model_name_for_exp).replace('/', '_')}"
    new_res_path = os.path.join(args.experiment_path, f"{experiment_id}")
    if not os.path.exists(new_res_path):
        os.makedirs(new_res_path)

    # Copy config file to results directory
    config_src_path = os.path.join(os.path.dirname(__file__), 'configs', f'{config_name}.yaml')
    config_dst_path = os.path.join(new_res_path, f'{args.config_id}.yaml')
    if os.path.exists(config_src_path):
        shutil.copy2(config_src_path, config_dst_path)
        print(f"Config copied to: {config_dst_path}")
    else:
        print(f"Warning: Config file not found: {config_src_path}")

    # Setup logging to file and console
    logger = setup_logging(new_res_path)
    logger.info(f"Experiment ID: {experiment_id}")
    logger.info(f"Results path: {new_res_path}")
    logger.info("=" * 50)
    logger.info("Experiment arguments:")
    for arg_name, arg_value in vars(args).items():
        logger.info(f"  {arg_name}: {arg_value}")
    logger.info("=" * 50)

    # Отдельная подпапка для TensorBoard-логов.
    tb_log_dir = os.path.join(new_res_path, "tb_logs")
    os.makedirs(tb_log_dir, exist_ok=True)

    for key, value in model_config.items():
        if key != 'token':
            print(f"Установлено: from model_config {key} = {value}")

    # Load UD Russian Syntagrus dataset (always train + test)
    train_dataset, test_dataset = load_syntagrus_splits(hf_token=hf_token)

    if args.start_example > 0:
        if args.start_example >= len(train_dataset):
            logger.warning(
                "start_example=%d >= train size=%d; train split will be empty",
                args.start_example,
                len(train_dataset),
            )
        train_dataset = train_dataset.select(range(args.start_example, len(train_dataset)))
        logger.info(
            "Resume slice enabled: train starts from sample %d, remaining train=%d",
            args.start_example,
            len(train_dataset),
        )

    if args.limit:
        train_limit = min(100, len(train_dataset))
        test_limit = min(100, len(test_dataset))
        train_dataset = train_dataset.select(range(train_limit))
        test_dataset = test_dataset.select(range(test_limit))
        logger.info(
            "Dataset limit enabled: train=%d, test=%d",
            len(train_dataset),
            len(test_dataset))

    logger.info("Datasets loaded: train=%d, test=%d", len(train_dataset), len(test_dataset))
    log_ud_class_statistics(train_dataset, test_dataset, logger)

    tokenizer = AutoTokenizer.from_pretrained(
        model_config.target_model, 
        trust_remote_code=True,
        token=hf_token)

    data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    padding=True,
    return_tensors="pt")

    routing_extractor = TopKRoutingExtractor(top_k=model_config.num_experts_per_tok)

    preprocessor = ClsPreprocessor(
        tokenizer=tokenizer,
        max_input_length=data_config.max_input_length,
        token_class_field=data_config.get("token_class_field", "upos"))
    word_label_column = str(
        routing_config.get("label_column", f"word_{preprocessor.token_class_field}")
    )

    train_dataset = train_dataset.map(
        preprocessor,
        desc=f"Preprocessing train split ({preprocessor.token_class_field.upper()} -> token labels)")

    test_dataset = test_dataset.map(
        preprocessor,
        desc=f"Preprocessing test split ({preprocessor.token_class_field.upper()} -> token labels)")

    logger.info(
        "Preprocessing complete: train=%d, test=%d",
        len(train_dataset),
        len(test_dataset))

    log_first_token_class_pairs(logger, tokenizer, "train", train_dataset, top_k=10)
    log_first_token_class_pairs(logger, tokenizer, "test", test_dataset, top_k=10)

    if not bool(routing_config.get("enabled", True)):
        logger.info("Routing collection is disabled in config (routing_config.enabled=False)")
        sys.exit(0)

    use_cpu_offload = bool(model_config.get("cpu_offload", False))
    model_load_kwargs = {"trust_remote_code": True, "token": hf_token, "dtype": model_config.dtype}
    if use_cpu_offload:
        model_load_kwargs["device_map"] = "auto"
        model_load_kwargs["low_cpu_mem_usage"] = True

    model = AutoModelForCausalLM.from_pretrained(
        model_config.target_model,
        **model_load_kwargs)
    if not use_cpu_offload:
        model.to(device)
    model.eval()
    logger.info(
        "Model loaded and switched to eval mode (cpu_offload=%s)",
        use_cpu_offload,
    )

    experts_per_layer = collect_moe_layer_expert_counts(model)
    if experts_per_layer:
        logger.info("MoE layers with experts: %d", len(experts_per_layer))
        logger.info("Experts in each MoE layer: %s", experts_per_layer)
    else:
        logger.info("MoE layers with experts: 0 (no expert modules detected)")

    ###### извлекаем маршруты ######

    text_config = getattr(model.config, "text_config", model.config)
    top_k = int(getattr(text_config, "num_experts_per_tok", model_config.num_experts_per_tok))
    num_hidden_layers = int(getattr(text_config, "num_hidden_layers", -1))
    if top_k != int(model_config.num_experts_per_tok):
        logger.warning(
            "Config num_experts_per_tok=%s differs from model num_experts_per_tok=%s; using model value",
            model_config.num_experts_per_tok,
            top_k,
        )
    routing_extractor.top_k = top_k
    batch_size = int(routing_config.get("batch_size", 1))
    file_prefix = str(routing_config.get("file_prefix", "word_routes"))
    output_format = str(routing_config.get("output_format", "csv")).lower()
    if output_format != "csv":
        logger.warning(
            "routing_config.output_format=%s is ignored; only CSV output is supported now",
            output_format,
        )

    scanned_moe_layers = len(experts_per_layer) if experts_per_layer else 0

    try:
        input_device = model.get_input_embeddings().weight.device
    except Exception:
        input_device = next(model.parameters()).device
    logger.info("Routing input tensors will be moved to %s", input_device)

    for split_name in [("train", train_dataset), ("test", test_dataset)]:
        total_words = 0
        valid_tokens = 0
        total_considered_tokens = 0
        routed_layers = None
        routed_top_k = None
        model_num_experts = None
        first_route_preview = None
        filter_special_tokens = True
        split_name, dataset = split_name

        logger.info(
            "Routing collection started: split=%s, batch_size=%d, model_layers=%d, top_k=%d",
            split_name,
            batch_size,
            num_hidden_layers,
            top_k)

        writer = RoutingShardWriter(
        output_dir=new_res_path,
        file_prefix=f"{file_prefix}_{split_name}",
        output_format="csv",
        shard_size=0)

        data_collator = DataCollatorWithPadding(
            tokenizer=tokenizer,
            padding=True,
            return_tensors="pt",
        )
        if hasattr(dataset, "select_columns"):
            routing_loader_dataset = dataset.select_columns(["input_ids", "attention_mask"])
        else:
            routing_loader_dataset = [
                {
                    "input_ids": sample["input_ids"],
                    "attention_mask": sample["attention_mask"],
                }
                for sample in dataset
            ]

        dataloader = DataLoader(
            routing_loader_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=data_collator,
        )
        processed_samples = 0

        try:
            for batch_tensor in tqdm(
                dataloader,
                desc=f"Routing [{split_name}]",
                total=len(dataloader),
                dynamic_ncols=True,
                leave=False,
            ):
                input_ids = batch_tensor["input_ids"].to(input_device)
                attention_mask = batch_tensor["attention_mask"].to(input_device)

                with torch.no_grad():
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        return_dict=True,
                        output_router_logits=True,
                        use_cache=False,
                    )

                expert_ids, _, num_experts = routing_extractor.extract(
                    outputs=outputs,
                    batch_size=input_ids.shape[0],
                    seq_len=input_ids.shape[1],
                )

                if routed_layers is None:
                    routed_layers = expert_ids.shape[2]
                    routed_top_k = expert_ids.shape[3]
                    model_num_experts = num_experts
                    logger.info(
                        "Detected routing tensor shape per token: layers=%d, top_k=%d, num_experts=%d",
                        routed_layers,
                        routed_top_k,
                        model_num_experts,
                    )
                    if scanned_moe_layers and scanned_moe_layers != routed_layers:
                        logger.warning(
                            "Layer-count mismatch: module-scan MoE layers=%d, router_logits layers=%d. "
                            "Routes are saved from router_logits (actual routed layers).",
                            scanned_moe_layers,
                            routed_layers,
                        )

                if expert_ids.shape[2] != routed_layers or expert_ids.shape[3] != routed_top_k:
                    raise ValueError(
                        "Inconsistent routing tensor shape across batches: "
                        f"got {[expert_ids.shape[2], expert_ids.shape[3]]}, "
                        f"expected {[routed_layers, routed_top_k]}"
                    )

                in_range_mask = (expert_ids >= 0) & (expert_ids < int(model_num_experts))
                # Считаем токен валидным только если top-k эксперты на каждом слое
                # лежит в диапазоне `[0, num_experts - 1]`.
                # Это быстрый sanity-check на корректность декодирования роутинга.
                token_route_valid = in_range_mask.all(dim=-1).all(dim=-1)
                token_route_valid = token_route_valid.to(attention_mask.device) & attention_mask.bool()
                valid_tokens += int(token_route_valid.sum().item())
                total_considered_tokens += int(attention_mask.sum().item())

                current_batch_size = int(input_ids.shape[0])
                batch_sample_indices = range(processed_samples, processed_samples + current_batch_size)
                for local_idx, sample_idx in enumerate(batch_sample_indices):
                    sample = dataset[int(sample_idx)]
                    seq_len = int(attention_mask[local_idx].sum().item())
                    token_ids = input_ids[local_idx][:seq_len].detach().cpu().tolist()
                    # Для каждого токена храним top-k экспертов по всем слоям: [T, L, K].
                    sample_topk_expert_ids = expert_ids[local_idx][:seq_len].detach().cpu().tolist()

                    # Восстанавливаем соответствие "токен -> слово" через ту же токенизацию,
                    # что использовалась в препроцессинге (`is_split_into_words=True`).
                    words = sample.get("tokens", [])
                    if not isinstance(words, list):
                        words = str(words).split()
                    words = [str(word) for word in words if str(word)]
                    encoded_words = tokenizer(
                        words,
                        is_split_into_words=True,
                        truncation=True,
                        max_length=data_config.max_input_length,
                    )
                    token_word_ids = encoded_words.word_ids()

                    # Берём только ПЕРВЫЙ сабтокен каждого слова, чтобы получить
                    # один маршрут top-k (флеттен вектор [L*K]) на слово.
                    max_token_positions = min(len(token_word_ids), len(sample_topk_expert_ids), len(token_ids))
                    word_to_topk_flat: Dict[int, List[int]] = {}
                    for token_pos in range(max_token_positions):
                        word_idx = token_word_ids[token_pos]
                        if word_idx is None or int(word_idx) < 0:
                            continue
                        word_idx = int(word_idx)
                        if word_idx >= len(words):
                            continue
                        if filter_special_tokens and token_ids[token_pos] in tokenizer.all_special_ids:
                            continue
                        if word_idx not in word_to_topk_flat:
                            # [L, K] -> [L*K], чтобы downstream-классификатор получал плоский вектор признаков.
                            word_to_topk_flat[word_idx] = [
                                int(expert_id)
                                for layer_routes in sample_topk_expert_ids[token_pos]
                                for expert_id in layer_routes
                            ]

                    word_labels = sample.get(preprocessor.word_label_key, sample.get("word_upos", []))
                    for word_idx in sorted(word_to_topk_flat.keys()):
                        word_route = word_to_topk_flat[word_idx]
                        record = {
                            "sample_id": int(sample_idx),
                            "split": split_name,
                            "word_idx": int(word_idx),
                            "word": words[word_idx],
                            "topk_expert_ids": word_route,
                            word_label_column: "",
                        }
                        if isinstance(word_labels, list) and word_idx < len(word_labels):
                            record[word_label_column] = str(word_labels[word_idx])

                        writer.write(record)
                        total_words += 1

                        if first_route_preview is None and word_route:
                            first_route_preview = word_route

                processed_samples += current_batch_size
        finally:
            writer.close()

        valid_ratio = (valid_tokens / max(1, total_considered_tokens)) if total_considered_tokens > 0 else 0.0
        logger.info(
            "Routing collection complete: split=%s, saved_rows=%d, total_words=%d, "
            "valid_token_routes=%.4f (%d/%d tokens)",
            split_name,
            writer.total_records,
            total_words,
            valid_ratio,
            valid_tokens,
            total_considered_tokens,
        )
