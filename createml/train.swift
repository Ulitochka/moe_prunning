// Небольшой воспроизводимый пробник Create ML, а не production backend.
// На входе широкий CSV: f0...fN — числовые признаки, target — строковый класс.
// Число итераций можно уменьшить для быстрой проверки API на малой выборке.
import CreateML
import Foundation
import TabularData

guard CommandLine.arguments.count == 4 || CommandLine.arguments.count == 5 else {
    fputs("Usage: train <train.csv> <test.csv> <forest.mlmodel> [iterations]\n", stderr)
    exit(2)
}

let trainURL = URL(fileURLWithPath: CommandLine.arguments[1])
let testURL = URL(fileURLWithPath: CommandLine.arguments[2])
let modelURL = URL(fileURLWithPath: CommandLine.arguments[3])
let iterations = CommandLine.arguments.count == 5 ? (Int(CommandLine.arguments[4]) ?? 0) : 100
guard iterations > 0 else {
    fputs("iterations must be positive\n", stderr)
    exit(2)
}

let loadStart = ProcessInfo.processInfo.systemUptime
// Указываем тип target явно: автоматическое определение по CSV не должно
// превратить задачу классификации в регрессию при числовых именах классов.
let train = try DataFrame(contentsOfCSVFile: trainURL, types: ["target": .string])
let test = try DataFrame(contentsOfCSVFile: testURL, types: ["target": .string])
let loadSeconds = ProcessInfo.processInfo.systemUptime - loadStart
fputs("Loaded data in \(loadSeconds) seconds; training \(iterations) iterations\n", stderr)
fflush(stderr)

// Настройки приблизительно отражают малый пробный лес. Параметры Create ML
// не эквивалентны sklearn один к одному; в частности нет class_weight=balanced.
// maxIterations задаётся явно, чтобы измерить стоимость одной и пяти итераций.
let parameters = MLRandomForestClassifier.ModelParameters(
    validation: .none,
    maxDepth: 12,
    maxIterations: iterations,
    minLossReduction: 0.0,
    minChildWeight: 0.1,
    randomSeed: 42,
    rowSubsample: 0.8,
    columnSubsample: 0.05
)

let fitStart = ProcessInfo.processInfo.systemUptime
// Время fit не включает разбор CSV и сохранение модели. В API нет параметра
// выбора GPU для этой операции; фактическое устройство проверяется трассой.
let model = try MLRandomForestClassifier(
    trainingData: train,
    targetColumn: "target",
    parameters: parameters
)
let fitSeconds = ProcessInfo.processInfo.systemUptime - fitStart

let predictStart = ProcessInfo.processInfo.systemUptime
// evaluation использует отдельный test и возвращает долю ошибок. Для
// macro-F1 предсказания экспортируются отдельно через infer.swift.
let evaluation = model.evaluation(on: test)
let evaluateSeconds = ProcessInfo.processInfo.systemUptime - predictStart

let saveStart = ProcessInfo.processInfo.systemUptime
// Создаётся исходный .mlmodel. Для загрузки обычным Core ML приложением его
// затем нужно скомпилировать в .mlmodelc через coremlc или Xcode.
try model.write(to: modelURL)
let saveSeconds = ProcessInfo.processInfo.systemUptime - saveStart

let result: [String: Any] = [
    // Сохраняем времена по этапам: у Create ML стоимость записи модели
    // может быть сопоставима со стоимостью самого обучения.
    "load_seconds": loadSeconds,
    "iterations": iterations,
    "fit_seconds": fitSeconds,
    "evaluate_seconds": evaluateSeconds,
    "save_seconds": saveSeconds,
    "accuracy": 1.0 - evaluation.classificationError,
    "model_path": modelURL.path,
]
let output = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
print(String(data: output, encoding: .utf8)!)
