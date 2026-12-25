import Foundation

enum TemplateError: Error, Equatable {
    /// A tag that is opened but never closed, or an empty tag such as `{{ }}`.
    case badTag(line: Int)
    /// A section that is never closed. `line` is where it was opened.
    case unclosedSection(name: String, line: Int)
    /// A closing tag that does not match the open section. `line` is where the closing tag is.
    case unexpectedClose(name: String, line: Int)
}

struct Template {
    init(_ source: String) throws {
        fatalError("Not implemented")
    }

    func render(_ data: Any?, partials: [String: Template] = [:]) -> String {
        fatalError("Not implemented")
    }
}
