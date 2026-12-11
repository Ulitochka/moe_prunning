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
let model = try MLModel(contentsOf: modelURL, configuration: configuration)
let loadSeconds = ProcessInfo.processInfo.systemUptime - loadStart
let outputName = model.modelDescription.predictedFeatureName!

// The export script writes numeric feature columns followed by a label.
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
        values[featureNames[i]] = NSNumber(value: Double(fields[i])!)
    }
    inputs.append(try MLDictionaryFeatureProvider(dictionary: values))
    labels.append(String(fields.last!))
}

let predictStart = ProcessInfo.processInfo.systemUptime
var correct = 0
var predictions: [String] = []
for (input, expected) in zip(inputs, labels) {
    let predicted = try model.prediction(from: input).featureValue(for: outputName)!.stringValue
    predictions.append(predicted)
    if predicted == expected { correct += 1 }
}
let predictSeconds = ProcessInfo.processInfo.systemUptime - predictStart
if CommandLine.arguments.count == 5 {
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
