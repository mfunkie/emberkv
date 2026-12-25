import Foundation
var ok = 0, total = 0
func group(_ name: String, _ f: () throws -> [(String, String)]) {
    total += 1
    do { for (g, w) in try f() where g != w { print("FAIL", name, g.debugDescription, "want", w.debugDescription); return }; ok += 1 } catch { print("FAIL", name, error) }
}
func r(_ t: String, _ d: Any? = nil, _ p: [String: String] = [:]) throws -> String { try Template(t).render(d, partials: p.mapValues { try Template($0) }) }
func err(_ t: String) -> String { do { _ = try Template(t); return "none" } catch let e as TemplateError { switch e { case .badTag(let l): return "bad \(l)"; case .unclosedSection(let n, let l): return "open \(n) \(l)"; case .unexpectedClose(let n, let l): return "close \(n) \(l)" } } catch { return "other" } }
let n: Any? = nil
let which = CommandLine.arguments.dropFirst().first ?? ""
let tests: [(String, () throws -> [(String, String)])] = [
    ("values", { [(try r("{{a}}|{{{a}}}|{{& a }}|{{ b }}|{{c}}|{{d}}|{{e}}", ["a": "<&\"'>", "b": 3, "c": 3.0, "d": 2.5, "e": true] as [String: Any]), "&lt;&amp;&quot;&#39;&gt;|<&\"'>|<&\"'>|3|3|2.5|true"), (try r("[{{x}}{{l}}{{d}}{{z}}]", ["l": [1, 2], "d": ["a": 1], "z": n as Any] as [String: Any]), "[]")] }),
    ("truth", { [(try r("{{#a}}a{{/a}}{{#b}}b{{/b}}{{#c}}c{{/c}}{{#d}}d{{/d}}{{#e}}e{{/e}}{{#f}}f{{/f}}", ["a": 0, "b": "", "c": false, "d": [Int](), "e": [String: Any](), "f": n as Any] as [String: Any]), "abe"), (try r("{{^a}}a{{/a}}{{^b}}b{{/b}}{{^c}}c{{/c}}{{^d}}d{{/d}}{{^x}}x{{/x}}", ["a": 0, "b": "", "c": false, "d": [Int]()] as [String: Any]), "cdx")] }),
    ("lists", { [(try r("{{#l}}{{.}},{{/l}}", ["l": [1, 2, 3]]), "1,2,3,"), (try r("{{#l}}({{#.}}{{.}}{{/.}}){{/l}}", ["l": [["a", "b"], ["c"]]]), "(ab)(c)"), (try r("{{#l}}{{n}}{{o}};{{/l}}", ["o": "!", "l": [["n": 1], ["n": 2, "o": "?"]] as [[String: Any]]] as [String: Any]), "1!;2?;"), (try r("{{#.}}{{.}}{{/.}}", ["x", "y"]), "xy"), (try r("{{#s}}<{{.}}>{{/s}}", ["s": "hi"]), "<hi>")] }),
    ("names", { let d: [String: Any] = ["a": ["b": ["c": 1]], "s": ["a": ["x": 1], "k": n as Any] as [String: Any], "k": "outer", "z": ["b": 9]]; return [(try r("{{a.b.c}}", d), "1"), (try r("{{#s}}[{{a.b.c}}]{{/s}}", d), "[]"), (try r("{{#s}}[{{k}}]{{/s}}", d), "[]"), (try r("{{#s}}{{z.b}}{{/s}}", d), "9"), (try r("{{a.q.c}}{{k.x}}", d), ""), (try r("{{#a.b}}{{c}}{{/a.b}}", d), "1"), (try r("{{#z}}{{a.b.c}}{{/z}}", d), "1")] }),
    ("lines", { [(try r("a\n{{#x}}\nb\n{{/x}}\nc\n", ["x": true]), "a\nb\nc\n"), (try r("  {{#x}}  \n b\n\t{{/x}}", ["x": true]), " b\n"), (try r("a\r\n{{! c }}\r\nb\r\n"), "a\r\nb\r\n"), (try r("a {{! c }}\nb"), "a \nb"), (try r("{{#x}}{{/x}}\nb", ["x": 1]), "\nb"), (try r("  {{x}}\nb", ["x": ""]), "  \nb"), (try r("| {{#x}}y\n{{/x}}\n|", ["x": 1]), "| y\n|")] }),
    ("comments", { [(try r("a{{!}}b{{! x\ny }}c"), "abc"), (try r("a\n  {{! x\n y\n }}  \nb"), "a\nb"), (try r("a {{! x\n }}\nb"), "a \nb")] }),
    ("partials", { [(try r("[{{>p}}{{> q}}]", ["a": 1], ["p": "{{a}}\n"]), "[1\n]"), (try r("x\n  {{>p}}\ny", ["a": "1\n2"], ["p": "<{{{a}}}>\n\nz\n"]), "x\n  <1\n2>\n  \n  z\ny"), (try r(" {{>p}} .", n, ["p": "a\nb"]), " a\nb ."), (try r("{{#l}}{{>p}}{{/l}}", ["l": [1, 2]], ["p": "{{.}};"]), "1;2;"), (try r("a\n {{>none}}\nb"), "a\nb")] }),
    ("nested_partials", { [(try r(" {{>p}}\n", ["l": [1, 2]], ["p": "{{#l}}\n{{>q}}\n{{/l}}\nend", "q": " {{.}}\n"]), "  1\n  2\n end"), (try r("{{>t}}", ["v": 1, "k": [["v": 2, "k": [["v": 3, "k": [Int]()] as [String: Any]]] as [String: Any]]] as [String: Any], ["t": "{{v}}\n{{#k}}\n  {{>t}}\n{{/k}}\n"]), "1\n  2\n    3\n")] }),
    ("errors", { [(err("a\n{{b"), "bad 2"), (err("{{ }}"), "bad 1"), (err("{{#}}"), "bad 1"), (err("\n{{{a}}"), "bad 2"), (err("{{#a}}\n{{# b }}\n"), "open b 2"), (err("{{#a}}\n\n{{/ b }}"), "close b 3"), (err("x{{/a}}"), "close a 1"), (err("{{! a\nb }}\n{{/x}}"), "close x 3"), (err("{{#a}}\n{{x"), "bad 2"), (err("{{#a}}{{^b}}{{/b}}{{/a}}"), "none"), (err("a\r\n{{! x }}\r\n{{/y}}"), "close y 3")] }),
    ("inverted_and_optional", { [(try r("{{^l}}\nnone\n{{/l}}\n", ["l": [Int]()]), "none\n"), (try r("{{#a}}{{b}}{{^c}}-{{/c}}{{/a}}", ["a": ["b": "é👍🏽"] as [String: Any?]] as [String: Any?]), "é👍🏽-"), (try r("{{a}}", ["a": Optional("x") as Any]), "x"), (try r("{{a}}{{b}}", ["a": "{{b}}", "b": "}}"]), "{{b}}}}")] }),
]
if which.isEmpty { print(tests.count) } else { let t = tests[Int(which)!]; group(t.0, t.1); print(ok == 1 ? "PASS" : "") }
