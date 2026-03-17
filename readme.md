# research_moe — подробное описание проекта

## 1. Что делает проект

`research_moe` — исследовательский пайплайн для анализа маршрутизации токенов в Mixture-of-Experts (MoE) модели и проверки, насколько по маршрутам экспертов можно предсказывать синтаксические классы слов.

Текущая постановка:
- базовая модель: `Qwen/Qwen1.5-MoE-A2.7B`;
- корпус: UD Russian SynTagRus;
- целевая метка по умолчанию: `deprel` (синтаксическая роль слова);
- downstream-задача: классификация слов по признакам маршрутизации (`topk_expert_ids`).

Идея эксперимента:
1. Прогнать текст через MoE-модель и сохранить, какие эксперты активировались для каждого слова.
2. Преобразовать маршруты в табличные признаки.
3. Обучить классические ML-модели (например, Random Forest) предсказывать синтаксический класс.
4. Оценить качество и отдельно проверить чувствительность к pruning по слоям.

---

## 2. Общая архитектура

Пайплайн состоит из двух основных этапов:

1. **Сбор маршрутов (Routing Collection)**  
   В модуле `paths_collector` для train/test формируются CSV-файлы:
   - `word_routes_train.csv`
   - `word_routes_test.csv`

2. **Классификация по маршрутам (Path Classification)**  
   В модуле `paths_cls` CSV-файлы читаются, маршруты превращаются в признаки (с учетом контекста соседних слов), затем обучается и оценивается классификатор.

Выход этапов складывается в подпапки `experiments/` с уникальными id запусков.

---

## 3. Стек и зависимости

Основные библиотеки:
- Deep Learning / LLM: `torch`, `transformers`, `accelerate`, `bitsandbytes`;
- Работа с данными: `datasets`;
- Конфигурация: `hydra-core`, `omegaconf`;
- Классический ML: `scikit-learn`, `joblib`;
- Визуализация и отчеты: `matplotlib`;
- Утилиты: `tqdm`, `tokenizers`, `sentencepiece`, `tabulate`.

Файл зависимостей:
- `reqs/requirements-dev.txt` (готовый lock-файл для установки).

---

## 4. Структура проекта

Ключевые директории и файлы:

- `paths_collector/` — сбор MoE-маршрутов:
  - `paths_collector.py` — основной entrypoint этапа сбора;
  - `routing_extractor.py` — извлечение top-k экспертов из router logits;
  - `routing_writer.py` — запись результатов в CSV;
  - `data_tools/datasets_module.py` — загрузка и подготовка UD-данных;
  - `configs/default.yaml` — конфиг модели/данных/роутинга.

- `paths_cls/` — обучение и оценка классификаторов:
  - `path_cls.py` — основной entrypoint этапа классификации;
  - `models.py` — сборка sklearn-пайплайнов;
  - `data_tools/preprocessor.py` — чтение CSV и pre-processing признаков;
  - `data_tools/feature_extractor.py` — контекстные признаки;
  - `configs/random_forest.yaml` — конфиг Random Forest и форматов output.

- `experiments/` — артефакты экспериментов (логи, модели, отчеты, предсказания).
- `data/` — данные/кэш.
- `notebooks/` — исследовательские ноутбуки.
- `run_paths_collector.sh` — запуск этапа сбора маршрутов.
- `run_cls_paths.sh` — запуск базовой классификации и серии pruning-экспериментов.

---

## 5. Формат данных и признаков

### 5.1 Источник данных

Используется UD Russian SynTagRus (train/test сплиты), загружаемый в пайплайне через `datasets`/вспомогательные функции.

### 5.2 Роутинг-признаки

Для каждого слова сохраняется маршрут экспертов:
- берется **первый сабтокен слова**;
- для него читается матрица `[L, K]` (L — число routed слоев, K — top-k экспертов);
- матрица флеттится в вектор длины `L * K`;
- вектор записывается в поле `topk_expert_ids`.

### 5.3 Основные поля в CSV

Ожидаемые столбцы:
- `sample_id` — индекс примера;
- `split` — `train`/`test`;
- `word_idx` — индекс слова в предложении;
- `word` — текст слова;
- `topk_expert_ids` — список expert id (фичи);
- `word_deprel` — целевая метка (по конфигу label column).

---

## 6. Конфигурация

### 6.1 Сбор маршрутов (`paths_collector/configs/default.yaml`)

Важные параметры:
- `model_config.target_model` — модель MoE;
- `model_config.num_experts_per_tok` — top-k экспертов на токен;
- `data_config.token_class_field` — тип лингвистической метки (`deprel`);
- `routing_config.batch_size` — batch size при извлечении;
- `routing_config.file_prefix` — префикс выходных CSV.

### 6.2 Классификация (`paths_cls/configs/random_forest.yaml`)

Важные параметры:
- `data_config.feature_column` (`topk_expert_ids`);
- `data_config.label_column` (`word_deprel`);
- `data_config.context_window` — сколько соседних слов добавлять в признаки;
- `model_config.*` — гиперпараметры Random Forest;
- `output_config.*` — имена итоговых файлов (модель, отчеты, матрица ошибок, предсказания).

---

## 7. Запуск проекта

## 7.1 Установка зависимостей

```bash
cd /Users/mikhail_d/projects/research_moe
python3 -m pip install -r reqs/requirements-dev.txt
```

## 7.2 Шаг 1: сбор маршрутов

```bash
cd /Users/mikhail_d/projects/research_moe
bash run_paths_collector.sh
```

Скрипт запускает:
- `paths_collector/paths_collector.py`
- с `--config_id default`
- и пишет новый запуск в `experiments/syntax/<experiment_id>/`.

## 7.3 Шаг 2: классификация и pruning-серия

```bash
cd /Users/mikhail_d/projects/research_moe
bash run_cls_paths.sh
```

Скрипт делает:
- базовый запуск классификатора без pruning (`--prune_ration no`);
- серию запусков с pruning по `last` и `first` слоям для значений `1, 3, 5, 7, 10, 12, 20, 23`.

## 7.4 Ручной запуск entrypoint-ов

```bash
PYTHONPATH=/Users/mikhail_d/projects/research_moe/../ \
python3 /Users/mikhail_d/projects/research_moe/paths_collector/paths_collector.py \
  --experiment_path /Users/mikhail_d/projects/research_moe/experiments/syntax/ \
  --config_id default
```

```bash
PYTHONPATH=/Users/mikhail_d/projects/research_moe/../ \
python3 /Users/mikhail_d/projects/research_moe/paths_cls/path_cls.py \
  --experiment_path /Users/mikhail_d/projects/research_moe/experiments/syntax/ \
  --data_path <PATH_TO_COLLECTOR_OUTPUT> \
  --config_id random_forest \
  --prune_ration no \
  --layers_position no
```

---

## 8. Артефакты экспериментов

Каждый запуск создает отдельную папку с timestamp + uuid. Внутри обычно:
- `train.log` — полный лог запуска;
- `<config_id>.yaml` — копия конфига;
- `random_forest.joblib` (или иное имя по конфигу) — сохраненная модель;
- `classification_report.txt` и `classification_report.json`;
- `confusion_matrix_test.png`;
- `test_predictions.csv`.

Это позволяет воспроизводить и сравнивать запуски между собой.

---

## 9. Воспроизводимость и контроль экспериментов

- В коде и конфигах используются фиксированные random seed.
- Устройство выбирается автоматически: `cuda` -> `mps` -> `cpu`.
- Для каждого запуска формируется уникальный `experiment_id`, что исключает перезапись результатов.
- Конфиг копируется в папку запуска, чтобы сохранить точные параметры прогона.

---

## 10. Практическая интерпретация результатов

Проект позволяет проверить гипотезу:
- если маршруты MoE отражают синтаксическую структуру, то по `topk_expert_ids` можно получить устойчивое качество классификации `deprel`;
- деградация качества при pruning отдельных слоев помогает понять, какие части сети важнее для кодирования синтаксической информации.

Итоговая метрика — качество классификации на test-сплите и его изменение при разных стратегиях pruning.
