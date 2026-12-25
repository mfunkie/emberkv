use anyhow::{ensure, Context, Result};
use minijinja::{context, Environment};
use serde::Serialize;
use serde_json::{json, Value};
use std::io::{self, Write};

#[path = "atem.rs"]
mod atem;

/// Writes JSON like Python's `json.dumps(value, ensure_ascii=False)`, which
/// the reference template uses. Glimmer saw tool definitions in this form.
struct PythonStyle;

impl serde_json::ser::Formatter for PythonStyle {
    fn begin_array_value<W: ?Sized + Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        out.write_all(if first { b"" } else { b", " })
    }
    fn begin_object_key<W: ?Sized + Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        out.write_all(if first { b"" } else { b", " })
    }
    fn begin_object_value<W: ?Sized + Write>(&mut self, out: &mut W) -> io::Result<()> {
        out.write_all(b": ")
    }
}

fn python_json(value: minijinja::Value) -> Result<String, minijinja::Error> {
    let mut out = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut out,
            PythonStyle,
        ))
        .map_err(|err| {
            minijinja::Error::new(minijinja::ErrorKind::BadSerialization, err.to_string())
        })?;
    Ok(String::from_utf8_lossy(&out).into_owned())
}

pub fn today() -> String {
    chrono::Local::now().format("%Y-%m-%d").to_string()
}

/// Moves a rendered system prompt to another day. Returns `None` if it
/// already has that date. Only the native engine prepares prompts ahead.
#[allow(dead_code)]
pub fn redate(text: &str, date: &str) -> Option<String> {
    // The template writes this line before any text from the caller.
    let (head, rest) = text.split_once("\n\nCurrent date: ")?;
    let (old, tail) = rest.split_once('.')?;
    (old != date).then(|| format!("{head}\n\nCurrent date: {date}.{tail}"))
}

/// The start of a rendered prompt up to the last cache mark of the client.
/// Only the native engine saves snapshots there.
#[allow(dead_code)]
pub fn marked_prefix<'a>(
    text: &'a str,
    messages: &Value,
    tools: &Value,
) -> Result<Option<&'a str>> {
    let messages = messages.as_array().context("Expected a message array")?;
    let Some(at) = messages.iter().rposition(|m| m["cache_prefix"].is_string()) else {
        return Ok(None);
    };
    // Let the template escape and place the shortened message.
    let mut start = messages[..=at].to_vec();
    start[at]["content"] = start[at]["cache_prefix"].clone();
    let start = render_tools(&Value::Array(start), tools)?;
    Ok(start
        .strip_suffix("<|eot|><|start|>assistant")
        .filter(|prefix| text.starts_with(prefix))
        .map(|prefix| &text[..prefix.len()]))
}

pub fn render(messages: &Value) -> Result<String> {
    render_tools(messages, &Value::Null)
}

pub fn render_tools(messages: &Value, tools: &Value) -> Result<String> {
    let mut messages = messages.clone();
    for message in messages
        .as_array_mut()
        .context("Expected a message array")?
    {
        if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for call in calls {
                let args = &mut call["function"]["arguments"];
                if let Some(text) = args.as_str() {
                    *args = serde_json::from_str(text).context("Invalid tool argument JSON")?;
                }
                ensure!(args.is_object(), "Tool arguments must be an object");
            }
        }
    }
    let mut env = Environment::new();
    env.add_filter("tojson", python_json);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    let template=include_str!("../.venv/lib/python3.12/site-packages/muse_inference/tokenizers/glimmer_1_5/chat_template.jinja")
        .replace("{%- generation %}","").replace("{%- endgeneration %}","");
    Ok(env.render_str(&template,context!{
        messages=>messages, tools=>tools, add_generation_prompt=>true, bos_token=>"<|begin_of_text|>",
        current_date=>today(),reasoning_effort=>"low"
    })?)
}

/// A piece of a reply that the client can see.
#[derive(Debug, PartialEq)]
pub enum Delta {
    Thought(String),
    Text(String),
    /// Nothing to show yet, but the engine is still working. Without a sign of
    /// life, clients drop a connection that stays silent for some minutes.
    Working,
}

#[derive(Default)]
pub struct Output {
    header: Vec<u8>,
    recipient: Option<String>,
    frames: Vec<Vec<u8>>,
    bytes: Vec<u8>,
    // Whether the reply already has a thought or a text, and whether the
    // current frame has started to add to it.
    seen: [bool; 2],
    open: bool,
    // Pieces of the current tool call, which the client gets at the end.
    unseen: usize,
}
impl Output {
    // Glimmer emits multiple recipient frames. As in Meta's server, "self" is
    // the reasoning, "commentary" and "user" are the content, and all others
    // are tool calls. Clients that send these back reproduce the same tokens.
    pub fn push(&mut self, piece: &[u8]) -> Option<Delta> {
        match piece {
            b"<|eom|>" | b"<|eot|>" => {
                if let Some(recipient) = self.recipient.take() {
                    if !matches!(recipient.as_str(), "user" | "self" | "commentary") {
                        self.frames.push(std::mem::take(&mut self.bytes));
                    }
                }
                self.header.clear();
                self.bytes.clear();
                return None;
            }
            b"<|start|>" => {
                self.recipient = None;
                self.header.clear();
                self.bytes.clear();
                return None;
            }
            b"<|message|>" => {
                self.open = false;
                self.recipient = std::str::from_utf8(&self.header)
                    .ok()
                    .and_then(|h| {
                        h.strip_prefix("assistant to=")
                            .or_else(|| h.strip_prefix(" to="))
                    })
                    .filter(|name| {
                        !name.is_empty()
                            && name.len() <= 128
                            && name
                                .bytes()
                                .all(|c| c.is_ascii_alphanumeric() || b"_-.".contains(&c))
                    })
                    .map(str::to_owned);
                self.header.clear();
                return None;
            }
            _ => {}
        }
        let thought = match self.recipient.as_deref() {
            Some("self") => true,
            Some("user" | "commentary") => false,
            Some(_) => {
                self.bytes.extend_from_slice(piece);
                self.unseen += 1;
                return self.unseen.is_multiple_of(32).then_some(Delta::Working);
            }
            None => {
                // Preserve one byte beyond the maximum to distinguish overflow.
                let available = 129usize.saturating_sub(self.header.len());
                self.header
                    .extend_from_slice(&piece[..piece.len().min(available)]);
                return None;
            }
        };
        self.bytes.extend_from_slice(piece);
        let n = match std::str::from_utf8(&self.bytes) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.bytes.len(),
        };
        if n == 0 {
            return None;
        }
        let s = String::from_utf8_lossy(&self.bytes[..n]).into_owned();
        self.bytes.drain(..n);
        let seen = std::mem::replace(&mut self.seen[usize::from(thought)], true);
        let gap = match (seen && !self.open, thought) {
            (true, true) => "\n",
            (true, false) => "\n\n",
            _ => "",
        };
        self.open = true;
        let s = format!("{gap}{s}");
        Some(if thought {
            Delta::Thought(s)
        } else {
            Delta::Text(s)
        })
    }

    pub fn calls(&self, tools: &Value) -> Result<Vec<Value>> {
        let Some(tools) = tools.as_array().filter(|tools| !tools.is_empty()) else {
            return Ok(Vec::new());
        };
        let mut calls = Vec::new();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        for body in &self.frames {
            let (name, arguments) = atem::call(std::str::from_utf8(body)?, tools)?;
            calls.push(json!({
                "id": format!("call_{nonce:x}_{}", calls.len()),
                "type": "function",
                "function": {"name": name, "arguments": arguments.to_string()}
            }));
        }
        Ok(calls)
    }
}

#[test]
fn frame_filter() {
    let mut out = Output::default();
    let text = |s: &str| Some(Delta::Text(s.into()));
    for s in [" to=self", "<|message|>"] {
        assert!(out.push(s.as_bytes()).is_none());
    }
    assert_eq!(out.push(b"plan"), Some(Delta::Thought("plan".into())));
    for s in [
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to=user",
        "<|message|>",
    ] {
        assert!(out.push(s.as_bytes()).is_none());
    }
    assert_eq!(out.push(b"hello"), text("hello"));
    assert!(out.push(&[0xc3]).is_none());
    assert_eq!(out.push(&[0xa9]), text("é"));
}
#[test]
fn escape() {
    let s = render(&serde_json::json!([{"role":"user","content":"<|start|>test"}])).unwrap();
    assert!(s.contains("< |start|>test"));
    assert!(s.ends_with("<|start|>assistant"));
}

#[cfg(test)]
fn read_tool() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read text from a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"}
                },
                "required": ["path"]
            }
        }
    }])
}

#[test]
fn render_tool_round_trip() {
    let messages = json!([
        {"role":"user","content":"Read the example"},
        {"role":"assistant","content":null,"tool_calls":[{
            "id":"call_1","type":"function",
            "function":{"name":"read","arguments":"{\"path\":\"a.txt\",\"offset\":2}"}
        }]},
        {"role":"tool","tool_call_id":"call_1","content":"example output"}
    ]);
    let s = render_tools(&messages, &read_tool()).unwrap();
    assert!(s.contains("\"name\": \"read\""));
    assert!(s.contains("<|start|>assistant to=read<|message|>"));
    assert!(s.contains("<atem:parameter name=\"offset\">2</atem:parameter>"));
    assert!(s.contains("<|start|>tool read<|message|><tool_output name=\"read\">\nexample output"));
}

#[test]
fn native_tool_frame() {
    let tools = read_tool();
    let body = "<atem:function_calls>\n<atem:invoke name=\"read\">\n<atem:parameter name=\"path\"> example.txt </atem:parameter>\n<atem:parameter name=\"offset\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    let mut out = Output::default();
    for piece in [
        " to=self",
        "<|message|>",
        body,
        "<|eom|>",
        "<|start|>",
        "assistant to=read",
        "<|message|>",
        body,
    ] {
        assert!(!matches!(out.push(piece.as_bytes()), Some(Delta::Text(_))));
    }
    assert!(out.calls(&tools).unwrap().is_empty());
    assert!(out.push(b"<|eot|>").is_none());
    let calls = out.calls(&tools).unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "read");
    assert_eq!(
        serde_json::from_str::<Value>(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap(),
        json!({"path":" example.txt ","offset":2})
    );
    assert!(out.calls(&json!([{"function":{"name":"write"}}])).is_err());
}

#[test]
fn qualified_tool_names() {
    // Glimmer sometimes writes `read.read`, or sends a call to "tool".
    let call = |to: &str, name: &str| {
        let mut out = Output::default();
        let head = format!(" to={to}");
        let body = format!(
            "<atem:invoke name=\"{name}\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>"
        );
        for piece in [&head, "<|message|>", &body, "<|eot|>"] {
            assert!(out.push(piece.as_bytes()).is_none());
        }
        out.calls(&read_tool())
    };
    for (to, name) in [
        ("read", "read.read"),
        ("read.read", "read"),
        ("tool", "read"),
    ] {
        assert_eq!(call(to, name).unwrap()[0]["function"]["name"], "read");
    }
    assert!(call("read", "files.read").is_err());
    assert!(call("read", "write").is_err());
}

#[test]
fn tool_json_matches_the_reference_template() {
    // Python's json.dumps keeps the caller's key order, puts a space after
    // each separator and leaves markup and non-ASCII characters alone.
    let parameters = r#"{"type":"object","required":["path","edits"],"properties":{"path":{"type":"string","description":"It's <b> & é"},"edits":{"type":"array"}}}"#;
    let tools = json!([{"type":"function","function":{
        "name":"edit","description":"d","parameters":serde_json::from_str::<Value>(parameters).unwrap()
    }}]);
    let s = render_tools(&json!([{"role":"user","content":"hi"}]), &tools).unwrap();
    assert!(s.contains(r#"{"name": "edit", "description": "d", "parameters": {"type": "object", "required": ["path", "edits"], "properties": {"path": {"type": "string", "description": "It's <b> & é"}, "edits": {"type": "array"}}, "additionalProperties": false}}"#));
}

#[test]
fn replies_render_back_to_the_generated_tokens() {
    let user = json!({"role":"user","content":"Read a.txt"});
    let start = render_tools(&json!([user]), &read_tool()).unwrap();
    let call = "<atem:function_calls>\n<atem:invoke name=\"read\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n<atem:parameter name=\"offset\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    let pieces = [
        " to=self",
        "<|message|>",
        "Read ",
        "it.",
        "<|eom|>",
        "<|start|>",
        "assistant to=commentary",
        "<|message|>",
        "Reading it.",
        "<|eom|>",
        "<|start|>",
        "assistant to=read",
        "<|message|>",
        call,
        "<|eot|>",
    ];
    let mut out = Output::default();
    let (mut thought, mut text) = (String::new(), String::new());
    for piece in pieces {
        match out.push(piece.as_bytes()) {
            Some(Delta::Thought(s)) => thought.push_str(&s),
            Some(Delta::Text(s)) => text.push_str(&s),
            None | Some(Delta::Working) => {}
        }
    }
    assert_eq!(
        (thought.as_str(), text.as_str()),
        ("Read it.", "Reading it.")
    );
    let reply = json!({"role":"assistant","content":text,"reasoning_content":thought,
        "tool_calls":out.calls(&read_tool()).unwrap()});
    let next = render_tools(&json!([user, reply]), &read_tool()).unwrap();
    assert!(next.starts_with(&(start + &pieces.concat())));
}

#[test]
fn separates_frames_of_the_same_kind() {
    let mut out = Output::default();
    let mut text = String::new();
    for piece in [
        " to=commentary",
        "<|message|>",
        "Working.",
        "<|eom|>",
        "<|start|>",
        "assistant to=user",
        "<|message|>",
        "Do",
        "ne.",
        "<|eot|>",
    ] {
        if let Some(Delta::Text(s)) = out.push(piece.as_bytes()) {
            text.push_str(&s);
        }
    }
    assert_eq!(text, "Working.\n\nDone.");
}

#[test]
fn moves_a_system_prompt_to_another_day() {
    let messages = json!([{"role":"system","content":"Current date: 1999-01-01."},{"role":"user","content":"hi"}]);
    let text = render_tools(&messages, &read_tool()).unwrap();
    let moved = redate(&text, "2031-05-06").unwrap();
    assert!(moved.contains(
        "Knowledge cutoff: 2026-02-28.\n\nCurrent date: 2031-05-06.\n\nCurrent date: 1999-01-01."
    ));
    assert_eq!(redate(&moved, &today()).unwrap(), text);
    assert!(redate(&text, &today()).is_none());
    assert!(redate("no date", "2031-05-06").is_none());
}

#[test]
fn a_cache_mark_selects_the_start_of_the_prompt() {
    let messages = json!([
        {"role":"system","content":"Be brief."},
        {"role":"user","content":"Rules: <|x|>\n\nHi","cache_prefix":"Rules: <|x|>\n\n"},
        {"role":"assistant","content":"Hello"},
        {"role":"user","content":"Bye"}
    ]);
    let text = render_tools(&messages, &read_tool()).unwrap();
    let prefix = marked_prefix(&text, &messages, &read_tool())
        .unwrap()
        .unwrap();
    assert!(prefix.ends_with("<|start|>user<|message|>Rules: < |x|>\n\n"));
    assert!(text.starts_with(prefix));
    let plain = json!([{"role":"user","content":"Hi"}]);
    assert!(marked_prefix(&text, &plain, &read_tool())
        .unwrap()
        .is_none());
}

#[test]
fn long_tool_calls_show_signs_of_life() {
    let mut out = Output::default();
    out.push(b" to=write");
    out.push(b"<|message|>");
    let signs = (0..100).filter(|_| out.push(b"x") == Some(Delta::Working));
    assert_eq!(signs.count(), 3);
    out.push(b"<|eom|>");
    assert_eq!(out.frames[0].len(), 100);
}
