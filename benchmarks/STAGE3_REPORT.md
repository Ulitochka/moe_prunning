# Этап 3: проверка Create ML на Apple M1 Max

Дата: 2026-12-11. Xcode 27.2, Apple M1 Max с 32 ГБ общей памяти. После принятия владельцем машины лицензии Xcode прототип Swift был собран и запущен.

## Методика

`createml/train.swift` обучает `MLRandomForestClassifier` из двух CSV с 480 числовыми признаками и целевым классом. Использованы `maxDepth=12`, `rowSubsample=0.8`, `columnSubsample=0.05`, seed 42. Экспортировано 5000 первых пригодных строк train и 1000 строк test из общего кэша. Скрипт принимает число итераций последним аргументом и измеряет чтение, обучение, оценку и сохранение.

Для близкого, но не эквивалентного сравнения `benchmarks/benchmark_createml_small.py` обучает sklearn лес с той же глубиной, долей признаков и строк, без весов классов. Нельзя считать одну итерацию Create ML точно равной одному дереву sklearn; различаются реализация, случайная последовательность и другие детали алгоритма.

## Результаты на малой выборке

| Конфигурация | Обучение | Сохранение | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Create ML, 1 итерация | 5,88 с | 1,86 с | 0,414 | не измерен |
| Create ML, 5 итераций | 49,81 с | 33,31 с | 0,449 | 0,1503 |
| sklearn, 1 дерево | 0,039 с | — | 0,248 | 0,0734 |
| sklearn, 5 деревьев | 0,044 с | — | 0,335 | 0,0921 |

Модель Create ML из пяти итераций занимает 7,0 МБ. Прогон со 100 итерациями на 5000 строках был остановлен после более чем шести минут CPU работы; ждать его окончания и запускать 1,2 млн строк нецелесообразно для цели ускорения. Числовые результаты сохранены в `benchmarks/results/createml_probe.json` и `createml_small_sklearn.json`.

## Фактическое использование устройств

Во время обучения со 100 итерациями процесс использовал около 99% одного CPU ядра. Десятисекундная трасса Instruments «Metal System Trace», записанная во время этого обучения, не содержит отправок команд Metal от процесса. Это не доказывает, что Create ML никогда не задействует GPU, но на проверенной конфигурации нет свидетельств GPU обучения.

Сохранённая модель из пяти итераций была скомпилирована через `coremlc` и проверена `createml/infer.swift`: 1000 строк заняли 0,271 с с разрешёнными всеми вычислителями и 0,272 с в режиме CPU only. Accuracy совпала с оценкой Create ML; macro-F1 рассчитан по сохранённым предсказаниям. Во время инференса в трассе Metal также нет команд GPU; в трассе Core ML не обнаружены интервалы Neural Engine. Для этой маленькой модели Core ML практически работает как CPU путь. [Документация Apple](https://developer.apple.com/documentation/coreml/mlcomputeunits) поясняет, что `ALL` лишь разрешает системе выбрать вычислитель при предсказании.

## Воспроизведение малого прогона

```bash
PYTHONPATH=. python benchmarks/export_createml_csv.py \
  --cache-dir /private/tmp/moe_rf_feature_cache \
  --data-dir experiments/syntax/2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B \
  --output-dir /private/tmp/moe_rf_createml_small \
  --train-rows 5000 --test-rows 1000

DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  swiftc -O -framework CreateML -framework TabularData \
  createml/train.swift -o /private/tmp/moe_rf_createml_train

/private/tmp/moe_rf_createml_train \
  /private/tmp/moe_rf_createml_small/train.csv \
  /private/tmp/moe_rf_createml_small/test.csv \
  /private/tmp/moe_rf_createml_small/forest_five.mlmodel 5

DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  xcrun coremlc compile /private/tmp/moe_rf_createml_small/forest_five.mlmodel \
  /private/tmp/moe_rf_createml_small
```

## Решение

Create ML не подходит как ускоритель обучения Random Forest для этого проекта на измеренной конфигурации. Полный экспорт и обучение не запускались, поскольку уже малая выборка была на порядки медленнее близкого sklearn варианта и не показала GPU работы. Swift код сохранён для воспроизводимости и возможной проверки других версий Create ML.
