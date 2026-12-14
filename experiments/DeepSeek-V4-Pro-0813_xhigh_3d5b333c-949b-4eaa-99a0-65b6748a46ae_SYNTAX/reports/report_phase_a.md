# Phase A — улучшение текущего решения (syntax / deprel)

## A0. Воспроизведение текущего решения

| метрика | отчёт baseline | воспроизведено |
|---|---|---|
| accuracy | 0.6100 | 0.6100 |
| macro-F1 | 0.3976 | 0.3976 |
| weighted-F1 | 0.5881 | 0.5881 |

Baseline (480 признаков, top-4, окно ±2, RF) воспроизведён точно.

## A1. Диагностика ошибок

Худшие по recall классы (все редкие роли с recall 0.0 на тесте):

`csubj:pass`, `dep`, `dislocated`, `nsubj:outer`, `obl:depict`.

Основные потери качества — малочастотные синтаксические роли.

## A3. Сетка признаков (top-k × окно, RF default, валидация)

| вариант | признаков | accuracy | macro-F1 | weighted-F1 |
|---|---|---|---|---|
| top-1, window=0 | 24 | 0.5636 | 0.3529 | 0.5583 |
| top-1, window=1 | 72 | **0.6613** | **0.4610** | **0.6455** |
| top-1, window=2 | 120 | 0.6401 | 0.4530 | 0.6217 |
| top-2, window=1 | 144 | 0.6509 | 0.4549 | 0.6337 |
| top-2, window=2 | 240 | 0.6294 | 0.4434 | 0.6094 |
| top-3, window=1 | 216 | 0.6354 | 0.4369 | 0.6164 |
| top-3, window=2 | 360 | 0.6186 | 0.4272 | 0.5973 |
| top-4, window=1 | 288 | 0.6231 | 0.4200 | 0.6029 |
| top-4, window=2 | 480 | 0.6085 | 0.4076 | 0.5863 |

Лучший фич-набор: **top-1 (1 эксперт) × окно ±1 = 72 признака**.

## A2. Модели на лучшем фич-наборе (top-1, window=1, валидация)

| модель | accuracy | macro-F1 | weighted-F1 |
|---|---|---|---|
| RF default | 0.6613 | 0.4610 | 0.6455 |
| RF min_samples_leaf=2 | **0.6622** | **0.4753** | **0.6509** |
| RF max_depth=32 | 0.6318 | 0.4586 | 0.6240 |
| HistGradientBoosting | 0.5090 | 0.3128 | 0.5291 |
| LogReg saga (250k subsample) | 0.2547 | 0.1157 | 0.2731 |

Победитель: **Random Forest, `min_samples_leaf=2`**.

## A4. Улучшенный baseline (чемпион) на test

| метрика | текущее решение | улучшенный baseline | изменение |
|---|---|---|---|
| признаков | 480 | 72 | −6.7× |
| accuracy | 0.6100 | **0.6630** | +0.0530 |
| macro-F1 | 0.3976 | **0.4655** | +0.0679 |
| weighted-F1 | 0.5881 | **0.6523** | +0.0642 |

Представление чемпиона: top-1 эксперт на слой (24 числа), контекст ±1 (3 блока × 24 = 72 признака),
RF `min_samples_leaf=2`, остальные гиперпараметры как в эталоне.

Отчёт чемпиона: `phase_a/champion/classification_report.{txt,json}`.

## A5. Optuna-тюнинг гиперпараметров RF

Пространство поиска: `n_estimators ∈ [50, 400]`, `max_depth ∈ {None,8,16,24,32,48,64}`,
`min_samples_leaf ∈ [1,10]`, `min_samples_split ∈ [2,20]`, `max_features ∈ {sqrt, log2, 0.3, 0.5}`.
30 trial'ов TPE, фит на стратифицированной подвыборке 300k, метрика — weighted-F1 на валидации.

Лучшие параметры:

- `n_estimators = 288`
- `max_depth = None`
- `min_samples_leaf = 1`
- `min_samples_split = 8`
- `max_features = 0.5`

| метрика | улучшенный baseline (A4) | optuna-чемпион | изменение |
|---|---|---|---|
| accuracy | 0.6630 | **0.6946** | +0.0316 |
| macro-F1 | 0.4655 | **0.4924** | +0.0269 |
| weighted-F1 | 0.6523 | **0.6868** | +0.0345 |

Optuna-чемпион — новый улучшенный baseline для последующих фаз: 72 признака
(top-1 эксперт × окно ±1), RF с параметрами выше.

Отчёт: `phase_a/optuna/classification_report.{txt,json}`.

## A6. Optuna-тюнинг XGBoost

Пространство поиска: `n_estimators ∈ [100,400]`, `learning_rate ∈ [0.03,0.3]` (log),
`max_depth ∈ [3,12]`, `min_child_weight ∈ [1,20]`, `subsample ∈ [0.6,1.0]`,
`colsample_bytree ∈ [0.5,1.0]`, `reg_lambda`/`reg_alpha ∈ [1e-3,10]` (log).
20 trial'ов TPE, фит на стратифицированной подвыборке 200k, early stopping на валидации,
балансировка классов через `sample_weight`, метрика — weighted-F1 на валидации.
Обучение и инференс — CPU (M1 Max, OpenMP), без Apple GPU (Metal-бэкенд в wheel не включён).

Лучшие параметры:

- `n_estimators = 362`
- `learning_rate = 0.129`
- `max_depth = 12`
- `min_child_weight = 14`
- `subsample = 0.998`
- `colsample_bytree = 0.620`
- `reg_lambda = 0.0015`
- `reg_alpha = 0.170`

| метрика | RF Optuna (A5) | XGBoost Optuna | изменение |
|---|---|---|---|
| accuracy | 0.6946 | **0.7689** | +0.0743 |
| macro-F1 | 0.4924 | **0.5699** | +0.0775 |
| weighted-F1 | 0.6868 | **0.7665** | +0.0797 |

XGBoost — новый улучшенный baseline для последующих фаз: 72 признака
(top-1 эксперт × окно ±1), параметры выше, `sample_weight="balanced"`.

Отчёт: `phase_a/xgboost_optuna/classification_report.{txt,json}`.

## A7. XGBoost с Metal-бэкендом (Apple GPU)

Аналогичный эксперимент на Apple GPU через сторонний `xgboost-metal==0.1.0`
(Metal-only backend; официальный XGBoost Metal не поддерживает). Тот же признаковый
набор top-1 эксперт × окно ±1 (72 признака), то же пространство поиска и протокол:
20 trial'ов TPE, фит на подвыборке 200k, early stopping на валидации,
`sample_weight="balanced"`, метрика — weighted-F1 на валидации.

Backend: `USE_METAL=True`, `BACKEND=metal`, `METAL_DEVICE=Apple M1 Max`.

Лучшие параметры:

- `n_estimators = 268`
- `learning_rate = 0.2148`
- `max_depth = 10`
- `min_child_weight = 20`
- `subsample = 0.9312`
- `colsample_bytree = 0.7360`
- `reg_lambda = 0.1053`
- `reg_alpha = 0.7427`

| метрика | XGBoost CPU (A6) | XGBoost Metal (A7) | изменение |
|---|---|---|---|
| accuracy | 0.7689 | **0.7618** | −0.0071 |
| macro-F1 | 0.5699 | **0.5661** | −0.0038 |
| weighted-F1 | 0.7665 | **0.7610** | −0.0055 |

Metal-бэкенд работает на M1 Max, но при бюджете 20 trial'ов финальное качество
чуть ниже CPU XGBoost: accuracy 0.7618 против 0.7689, weighted-F1 0.7610 против 0.7665.

### Время CPU vs Metal

Честный like-for-like замер: **одни и те же гиперпараметры CPU A6**
(362 дерева, `max_depth=12`), финальный `fit` на полном train + `predict` на test.

| вариант | fit+predict, c | accuracy | weighted-F1 |
|---|---|---|---|
| XGBoost CPU (A6) | **786.8** | 0.7689 | 0.7665 |
| XGBoost Metal (те же params) | 861.7 + 2.3 = 864.0 | **0.7737** | **0.7709** |

На этом dense-наборе (1.2M × 72 признака) Metal при одинаковых параметрах
медленнее CPU OpenMP: +9.8% по wall-clock (`864.0` против `786.8 c`).
Качество чуть выше у Metal: accuracy `0.7737` против `0.7689`
(различия объясняются разной реализацией hist-вычислений на GPU).

Отчёт Metal-прогона: `phase_a/xgboost_metal_cpu_params/classification_report.{txt,json}`.

Отчёт: `phase_a/xgboost_optuna_metal/classification_report.{txt,json}`.

## Выводы этапа A

- Как и для POS, **top-1 эксперт информативнее top-4**: лишние эксперты добавляют шум.
- **Окно ±1 лучше ±2** и значительно лучше отсутствия контекста.
- Optuna-тюнинг RF дал accuracy 0.6946, weighted-F1 0.6868.
- Optuna-тюнинг XGBoost существенно сильнее RF: accuracy 0.7689, weighted-F1 0.7665.
- HistGB и LogReg без отдельной настройки существенно хуже RF/XGBoost.
- Улучшенный baseline: 72 признака, XGBoost (CPU), accuracy 0.7689, weighted-F1 0.7665.
- Metal-бэкенд (`xgboost-metal`) даёт близкий результат accuracy 0.7618 / weighted-F1 0.7610,
  немного уступая CPU XGBoost на этом признаковом наборе и бюджете trial'ов.
- При одинаковых гиперпараметрах (CPU A6) Metal на ~9.8% медленнее CPU по wall-clock,
  но качество чуть выше: accuracy 0.7737 против 0.7689.
