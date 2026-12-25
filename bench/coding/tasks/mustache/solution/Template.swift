import Foundation
enum TemplateError: Error, Equatable {
    case badTag(line: Int)
    case unclosedSection(name: String, line: Int)
    case unexpectedClose(name: String, line: Int)
}
struct Template {
    indirect enum Node { case text(String), value(String, Bool), section(String, Bool, [Node]), partial(String, String), lineStart }
    struct Tag { var kind: Character; var name: String; var line: Int }
    let nodes: [Node]
    init(_ source: String) throws {
        let s = Array(source.unicodeScalars)
        func has(_ t: String, _ i: Int) -> Bool { let u = Array(t.unicodeScalars); return i + u.count <= s.count && Array(s[i..<i + u.count]) == u }
        var stack: [(Tag, [Node])] = []; var cur: [Node] = []; var i = 0; var line = 1; var buf = String.UnicodeScalarView()
        func flush() { if !buf.isEmpty { cur.append(.text(String(buf))); buf = .init() } }
        cur.append(.lineStart)
        while i < s.count {
            if !has("{{", i) {
                buf.append(s[i]); if s[i] == "\n" { line += 1; flush(); if i + 1 < s.count { cur.append(.lineStart) } }
                i += 1; continue
            }
            let triple = has("{{{", i); let close = triple ? "}}}" : "}}"; let from = i + (triple ? 3 : 2); var e = from
            while e < s.count && !has(close, e) { e += 1 }
            guard e < s.count else { throw TemplateError.badTag(line: line) }
            var body = String(String.UnicodeScalarView(s[from..<e])).trimmingCharacters(in: .whitespacesAndNewlines)
            var kind: Character = triple ? "&" : "v"
            if !triple, let f = body.unicodeScalars.first, "#^/!>&".unicodeScalars.contains(f) { kind = Character(f); body = String(body.unicodeScalars.dropFirst()).trimmingCharacters(in: .whitespacesAndNewlines) }
            if body.isEmpty && kind != "!" { throw TemplateError.badTag(line: line) }
            var end = e + close.count; let tag = Tag(kind: kind, name: body, line: line); var indent = ""
            line += s[i..<end].filter { $0 == "\n" }.count
            if kind != "v" && kind != "&" {
                var a = i; while a > 0 && (s[a - 1] == " " || s[a - 1] == "\t") { a -= 1 }
                var b = end; while b < s.count && (s[b] == " " || s[b] == "\t") { b += 1 }
                let nl = b == s.count ? 0 : s[b] == "\n" ? 1 : has("\r\n", b) ? 2 : -1
                if (a == 0 || s[a - 1] == "\n") && nl >= 0 {
                    indent = String(String.UnicodeScalarView(s[a..<i])); buf = .init()
                    if case .lineStart? = cur.last { cur.removeLast() }
                    end = b + nl; if nl > 0 { line += 1 }
                    flush()
                    try add(tag, indent); if end < s.count { cur.append(.lineStart) }
                    i = end; continue
                }
            }
            flush(); try add(tag, nil); i = end
        }
        func add(_ t: Tag, _ indent: String?) throws {
            switch t.kind {
            case "v": cur.append(.value(t.name, true))
            case "&": cur.append(.value(t.name, false))
            case "#", "^": stack.append((t, cur)); cur = []
            case ">": cur.append(.partial(t.name, indent ?? ""))
            case "/":
                guard let (o, before) = stack.last, o.name == t.name else { throw TemplateError.unexpectedClose(name: t.name, line: t.line) }
                stack.removeLast(); cur = before + [.section(o.name, o.kind == "^", cur)]
            default: break
            }
        }
        flush()
        if let (t, _) = stack.last { throw TemplateError.unclosedSection(name: t.name, line: t.line) }
        nodes = cur
    }
    func render(_ data: Any?, partials: [String: Template] = [:]) -> String {
        var out = ""; Self.go(nodes, [data], partials, "", &out); return out
    }
    static func flat(_ v: Any?) -> Any? {
        guard let v else { return nil }
        let m = Mirror(reflecting: v); if m.displayStyle == .optional { return m.children.first.flatMap { flat($0.value) } }
        return v
    }
    static func dict(_ v: Any?) -> [String: Any?]? { guard let v = flat(v) else { return nil }; return v as? [String: Any?] ?? (v as? [String: Any]).map { $0.mapValues { $0 } } }
    static func list(_ v: Any?) -> [Any?]? { guard let v = flat(v), Mirror(reflecting: v).displayStyle == .collection else { return nil }; return Mirror(reflecting: v).children.map { flat($0.value) } }
    static func find(_ n: String, _ c: [Any?]) -> Any? {
        if n == "." { return flat(c.last!) }
        let p = n.split(separator: ".", omittingEmptySubsequences: false).map(String.init); var v: Any?
        for x in c.reversed() { if let d = dict(x), let y = d[p[0]] { v = flat(y); break } }
        for k in p.dropFirst() { guard let d = dict(v), let y = d[k] else { return nil }; v = flat(y) }
        return v
    }
    static func text(_ v: Any?) -> String {
        guard let v = flat(v), list(v) == nil, dict(v) == nil else { return "" }
        if let b = v as? Bool, type(of: v) == Bool.self { return b ? "true" : "false" }
        if let d = v as? Double, type(of: v) == Double.self { return d == d.rounded() && abs(d) < 1e15 ? String(Int(d)) : String(d) }
        return "\(v)"
    }
    static func go(_ ns: [Node], _ c: [Any?], _ p: [String: Template], _ ind: String, _ out: inout String) {
        for n in ns {
            switch n {
            case .lineStart: out += ind
            case .text(let t): out += t
            case .value(let n, let esc):
                let t = text(find(n, c))
                out += esc ? t.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;").replacingOccurrences(of: ">", with: "&gt;").replacingOccurrences(of: "\"", with: "&quot;").replacingOccurrences(of: "'", with: "&#39;") : t
            case .partial(let n, let i): if let t = p[n] { go(t.nodes, c, p, ind + i, &out) }
            case .section(let n, let inv, let body):
                let v = find(n, c); let l = list(v); let no = v == nil || l?.isEmpty == true || (type(of: v!) == Bool.self && v as? Bool == false)
                if inv { if no { go(body, c, p, ind, &out) } } else if !no { for x in l ?? [v] { go(body, c + [x], p, ind, &out) } }
            }
        }
    }
}
