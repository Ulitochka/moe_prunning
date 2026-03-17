set -e

SCRIPT=$(readlink -f "$0")
SCRIPT_PATH=$(dirname "$SCRIPT")
PIPELINE_PATH=`realpath "${SCRIPT_PATH}"/`


PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration no

########################################################

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 1 \
    --layers_position last

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 3 \
    --layers_position last

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 5 \
    --layers_position last

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 7 \
    --layers_position last

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 10 \
    --layers_position last

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 12 \
    --layers_position last

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 20 \
    --layers_position last

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 23 \
    --layers_position last

########################################################

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 1 \
    --layers_position first

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 3 \
    --layers_position first

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 5 \
    --layers_position first

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 7 \
    --layers_position first

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 10 \
    --layers_position first

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 12 \
    --layers_position first

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 20 \
    --layers_position first

PYTHONPATH="${PIPELINE_PATH}"/../ python3 "${PIPELINE_PATH}"/paths_cls/path_cls.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/prune_syntax/ \
    --data_path "${PIPELINE_PATH}"/experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B/ \
    --config_id random_forest \
    --prune_ration 23 \
    --layers_position first
