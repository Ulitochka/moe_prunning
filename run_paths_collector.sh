set -e

SCRIPT=$(readlink -f "$0")
SCRIPT_PATH=$(dirname "$SCRIPT")
PIPELINE_PATH=`realpath "${SCRIPT_PATH}"/`

PYTHONPATH="${PIPELINE_PATH}"/../ python "${PIPELINE_PATH}"/paths_collector/paths_collector.py \
    --experiment_path "${PIPELINE_PATH}"/experiments/qwen3_5_35b_a3b/ \
    --config_id qwen3_5_35b_a3b \
     --start_example 32256
