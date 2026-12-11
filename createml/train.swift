import CreateML
import Foundation
import TabularData

guard CommandLine.arguments.count == 4 else {
    fputs("Usage: train <train.csv> <test.csv> <forest.mlmodel>\n", stderr)
    exit(2)
}

let trainURL = URL(fileURLWithPath: CommandLine.arguments[1])
let testURL = URL(fileURLWithPath: CommandLine.arguments[2])
let modelURL = URL(fileURLWithPath: CommandLine.arguments[3])

let loadStart = ProcessInfo.processInfo.systemUptime
let train = try DataFrame(contentsOfCSVFile: trainURL, types: ["target": .string])
let test = try DataFrame(contentsOfCSVFile: testURL, types: ["target": .string])
let loadSeconds = ProcessInfo.processInfo.systemUptime - loadStart

// Exploratory configuration. Create ML has no direct class_weight equivalent.
let parameters = MLRandomForestClassifier.ModelParameters(
    validation: .none,
    maxDepth: 12,
    maxIterations: 100,
    minLossReduction: 0.0,
    minChildWeight: 0.1,
    randomSeed: 42,
    rowSubsample: 0.8,
    columnSubsample: 0.05
)

let fitStart = ProcessInfo.processInfo.systemUptime
let model = try MLRandomForestClassifier(
    trainingData: train,
    targetColumn: "target",
    parameters: parameters
)
let fitSeconds = ProcessInfo.processInfo.systemUptime - fitStart

let predictStart = ProcessInfo.processInfo.systemUptime
let evaluation = model.evaluation(on: test)
let evaluateSeconds = ProcessInfo.processInfo.systemUptime - predictStart

let saveStart = ProcessInfo.processInfo.systemUptime
try model.write(to: modelURL)
let saveSeconds = ProcessInfo.processInfo.systemUptime - saveStart

let result: [String: Any] = [
    "load_seconds": loadSeconds,
    "fit_seconds": fitSeconds,
    "evaluate_seconds": evaluateSeconds,
    "save_seconds": saveSeconds,
    "accuracy": 1.0 - evaluation.classificationError,
    "model_path": modelURL.path,
]
let output = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
print(String(data: output, encoding: .utf8)!)
