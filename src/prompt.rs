use anyhow::{ensure, Context, Result};
use minijinja::{context, Environment};
use serde_json::{json, Value};

#[path = "atem.rs"]
mod atem;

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
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    let template=include_str!("../../.venv/lib/python3.12/site-packages/muse_inference/tokenizers/glimmer_1_5/chat_template.jinja")
        .replace("{%- generation %}","").replace("{%- endgeneration %}","");
    Ok(env.render_str(&template,context!{
        messages=>messages, tools=>tools, add_generation_prompt=>true, bos_token=>"<|begin_of_text|>",
        current_date=>chrono::Local::now().format("%Y-%m-%d").to_string(),reasoning_effort=>"low"
    })?)
}

#[derive(Default)]
pub struct Output {
    header: Vec<u8>,
    recipient: Option<String>,
    frames: Vec<(String, Vec<u8>)>,
    bytes: Vec<u8>,
}
impl Output {
    // Glimmer emits multiple recipient frames. Only publish complete user text.
    pub fn push(&mut self, piece: &[u8]) -> Option<String> {
        match piece {
            b"<|eom|>" | b"<|eot|>" => {
                if let Some(recipient) = self.recipient.take() {
                    if !matches!(recipient.as_str(), "user" | "self" | "commentary") {
                        self.frames
                            .push((recipient, std::mem::take(&mut self.bytes)));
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
        match self.recipient.as_deref() {
            Some("user") => {}
            Some("self" | "commentary") => return None,
            Some(_) => {
                self.bytes.extend_from_slice(piece);
                return None;
            }
            None => {
                // Preserve one byte beyond the maximum to distinguish overflow.
                let available = 129usize.saturating_sub(self.header.len());
                self.header
                    .extend_from_slice(&piece[..piece.len().min(available)]);
                return None;
            }
        }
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
        Some(s)
    }

    pub fn calls(&self, tools: &Value) -> Result<Vec<Value>> {
        let Some(tools) = tools.as_array().filter(|tools| !tools.is_empty()) else {
            return Ok(Vec::new());
        };
        let mut calls = Vec::new();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        for (name, body) in &self.frames {
            let tool = tools
                .iter()
                .find(|tool| tool["function"]["name"].as_str() == Some(name))
                .with_context(|| format!("Tool recipient {name} is not declared"))?;
            let arguments = atem::arguments(
                name,
                std::str::from_utf8(body)?,
                &tool["function"]["parameters"],
            )?;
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
    for s in [
        " to=self",
        "<|message|>",
        "hidden",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to=user",
        "<|message|>",
    ] {
        assert!(out.push(s.as_bytes()).is_none());
    }
    assert_eq!(out.push(b"hello").unwrap(), "hello");
    assert!(out.push(&[0xc3]).is_none());
    assert_eq!(out.push(&[0xa9]).unwrap(), "é");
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
        assert!(out.push(piece.as_bytes()).is_none());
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
