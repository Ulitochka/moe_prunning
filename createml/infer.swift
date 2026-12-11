// Проверка сохранённой модели через Core ML после coremlc compile.
// Сравниваются режимы ALL и CPU_ONLY; ALL только разрешает другие устройства,
// но само по себе не означает, что модель действительно исполняется на GPU.
import CoreML
import Foundation

guard CommandLine.arguments.count == 4 || CommandLine.arguments.count == 5 else {
    fputs("Usage: infer <model.mlmodelc> <test.csv> <all|cpu> [predictions.json]\n", stderr)
    exit(2)
}

let modelURL = URL(fileURLWithPath: CommandLine.arguments[1])
let dataURL = URL(fileURLWithPath: CommandLine.arguments[2])
let device = CommandLine.arguments[3]
let configuration = MLModelConfiguration()
configuration.computeUnits = device == "cpu" ? .cpuOnly : .all

let loadStart = ProcessInfo.processInfo.systemUptime
// MLModel(contentsOf:) ожидает скомпилированный .mlmodelc, а не исходный
// .mlmodel, который записывает Create ML на этапе обучения.
let model = try MLModel(contentsOf: modelURL, configuration: configuration)
let loadSeconds = ProcessInfo.processInfo.systemUptime - loadStart
let outputName = model.modelDescription.predictedFeatureName!

// Экспортированный CSV содержит только числа и строковый класс в конце.
// Такое ограничение позволяет разобрать малый пробный файл без CSV библиотеки
// Swift; произвольный CSV с цитированием и запятыми внутри полей здесь нельзя.
let lines = try String(contentsOf: dataURL, encoding: .utf8).split(whereSeparator: \.isNewline)
let headers = lines[0].split(separator: ",").map(String.init)
let featureNames = Array(headers.dropLast())
var inputs: [MLDictionaryFeatureProvider] = []
var labels: [String] = []
for line in lines.dropFirst() {
    let fields = line.split(separator: ",", omittingEmptySubsequences: false)
    if fields.count != headers.count { throw NSError(domain: "CSV", code: 1) }
    var values: [String: Any] = [:]
    values.reserveCapacity(featureNames.count)
    for i in featureNames.indices {
        // Core ML получает именованные входы f0...fN, как в train.swift.
        values[featureNames[i]] = NSNumber(value: Double(fields[i])!)
    }
    inputs.append(try MLDictionaryFeatureProvider(dictionary: values))
    labels.append(String(fields.last!))
}

let predictStart = ProcessInfo.processInfo.systemUptime
// Входные MLFeatureProvider построены до замера: измеряем Core ML prediction,
// а не разбор CSV и создание сотен тысяч NSNumber объектов.
var correct = 0
var predictions: [String] = []
for (input, expected) in zip(inputs, labels) {
    let predicted = try model.prediction(from: input).featureValue(for: outputName)!.stringValue
    predictions.append(predicted)
    if predicted == expected { correct += 1 }
}
let predictSeconds = ProcessInfo.processInfo.systemUptime - predictStart
if CommandLine.arguments.count == 5 {
    // Пары true/pred нужны для macro-F1 и сверки классов в Python. Их запись
    // не включена в predict_seconds.
    let pairs = zip(labels, predictions).map { [$0.0, $0.1] }
    let data = try JSONSerialization.data(withJSONObject: pairs)
    try data.write(to: URL(fileURLWithPath: CommandLine.arguments[4]))
}

let result: [String: Any] = [
    "compute_units": device,
    "rows": inputs.count,
    "load_seconds": loadSeconds,
    "predict_seconds": predictSeconds,
    "accuracy": Double(correct) / Double(inputs.count),
]
let output = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
print(String(data: output, encoding: .utf8)!)
