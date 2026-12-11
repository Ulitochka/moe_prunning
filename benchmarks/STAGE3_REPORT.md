# Этап 3: проверка Create ML — ожидает лицензию Xcode

Дата: 2026-12-11. Это промежуточный отчёт: обучение Create ML ещё не запущено.

## Что подготовлено

- В системе установлен Xcode, но активный developer directory указывает на Command Line Tools.
- `createml/train.swift` читает числовые CSV, обучает `MLRandomForestClassifier`, оценивает accuracy, сохраняет `.mlmodel` и выводит времена отдельных шагов.
- `benchmarks/export_createml_csv.py` экспортирует данные из общего кэша. Подготовлены 5000 обучающих и 1000 тестовых строк в `/private/tmp/moe_rf_createml_small/`.

## Блокирующее условие

Запуск Swift через полный Xcode завершается сообщением: `You have not agreed to the Xcode license agreements`. Принятие лицензии — действие владельца машины; автоматизация не должна принимать условия за него. Пользователю предложено выполнить `sudo xcodebuild -license`, ознакомиться с условиями и принять их при согласии.

После этого следует собрать и запустить прототип:

```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  swiftc -O -framework CreateML -framework TabularData \
  createml/train.swift -o /private/tmp/moe_rf_createml_train

/private/tmp/moe_rf_createml_train \
  /private/tmp/moe_rf_createml_small/train.csv \
  /private/tmp/moe_rf_createml_small/test.csv \
  /private/tmp/moe_rf_createml_small/forest.mlmodel
```

Необходимо измерить CPU/GPU во время обучения и размещение операций при предсказании. Пока этих замеров нет, утверждать использование GPU или выигрыш Create ML нельзя. Конфигурация Create ML приблизительная: у неё нет прямого эквивалента `class_weight=balanced` из текущего sklearn леса.
