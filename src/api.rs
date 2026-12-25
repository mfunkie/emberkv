use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::prompt::Delta;
use anyhow::{anyhow, bail, ensure, Result};
use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const ADDRESS: &str = "127.0.0.1:8766";
const MODEL: &str = "glimmer-rust";
const MODEL_ALIAS: &str = "glimmer_1_5";
const MAX_BODY_BYTES: u64 = 8 * 1024 * 1024;
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub fn serve(mut engine: crate::Engine) -> Result<()> {
    let server = Server::http(ADDRESS).map_err(|error| anyhow!("bind {ADDRESS}: {error}"))?;
    eprintln!("Glimmer API at http://{ADDRESS}/v1");

    loop {
        // One thread owns the engine, so idle work must come in short steps.
        match server.recv_timeout(engine.idle_delay())? {
            Some(request) => {
                if let Err(error) = handle(request, &mut engine) {
                    eprintln!("HTTP request failed: {error:#}");
                }
            }
            None => {
                if let Err(error) = engine.idle() {
                    eprintln!("Idle work failed: {error:#}");
                }
            }
        }
    }
}

fn handle(mut request: Request, engine: &mut crate::Engine) -> Result<()> {
    let path = request.url().split('?').next().unwrap_or_default();
    match (request.method(), path) {
        (&Method::Get, "/v1/models") => {
            return send_json(
                request,
                200,
                json!({
                    "object": "list",
                    "data": [{
                        "id": MODEL, "object": "model", "created": 0, "owned_by": "local",
                        "context_length": engine.context, "backend": env!("CARGO_PKG_NAME")
                    }]
                }),
            );
        }
        (&Method::Post, "/v1/chat/completions") => {}
        (_, "/v1/models" | "/v1/chat/completions") => {
            return send_error(request, 405, "invalid_request_error", "Method not allowed");
        }
        _ => return send_error(request, 404, "invalid_request_error", "Endpoint not found"),
    }

    let mut body = Vec::new();
    if request
        .as_reader()
        .take(MAX_BODY_BYTES + 1)
        .read_to_end(&mut body)
        .is_err()
    {
        return send_error(
            request,
            400,
            "invalid_request_error",
            "Could not read the request body",
        );
    }
    if body.len() as u64 > MAX_BODY_BYTES {
        return send_error(
            request,
            413,
            "invalid_request_error",
            "Request body exceeds 8 MiB",
        );
    }
    let body = match serde_json::from_slice(&body) {
        Ok(body) => body,
        Err(_) => return send_error(request, 400, "invalid_request_error", "Invalid JSON"),
    };
    let completion = match Completion::parse(body, engine.context) {
        Ok(completion) => completion,
        Err(error) => return send_error(request, 400, "invalid_request_error", &error.to_string()),
    };

    if completion.stream {
        return stream(request, engine, &completion);
    }

    let (mut content, mut reasoning) = (String::new(), String::new());
    match engine.generate_with_tools(
        &completion.messages,
        &completion.tools,
        completion.limit,
        |delta| {
            match delta {
                Delta::Text(text) => content.push_str(&text),
                Delta::Thought(text) => reasoning.push_str(&text),
                Delta::Working => {}
            }
            Ok(())
        },
    ) {
        Ok((usage, calls)) => {
            let reason = completion.finish_reason(&usage, !calls.is_empty());
            let mut message = json!({"role": "assistant", "content": content});
            if !reasoning.is_empty() {
                message["reasoning_content"] = json!(reasoning);
            }
            if !calls.is_empty() {
                if content.is_empty() {
                    message["content"] = Value::Null;
                }
                message["tool_calls"] = Value::Array(calls);
            }
            send_json(
                request,
                200,
                json!({
                    "id": completion.id,
                    "object": "chat.completion",
                    "created": completion.created,
                    "model": completion.model,
                    "choices": [{
                        "index": 0,
                        "message": message,
                        "finish_reason": reason
                    }],
                    "usage": usage
                }),
            )
        }
        Err(error) => send_error(request, 500, "server_error", &error.to_string()),
    }
}

struct Completion {
    id: String,
    created: u64,
    model: &'static str,
    messages: Value,
    tools: Value,
    limit: usize,
    context: usize,
    stream: bool,
    include_usage: bool,
}

impl Completion {
    fn parse(body: Value, context: usize) -> Result<Self> {
        let body = body
            .as_object()
            .ok_or_else(|| anyhow!("Expected a JSON object"))?;
        let model = match body.get("model") {
            None => MODEL,
            Some(value) if value.as_str() == Some(MODEL) => MODEL,
            Some(value) if value.as_str() == Some(MODEL_ALIAS) => MODEL_ALIAS,
            _ => bail!("Use {MODEL} or {MODEL_ALIAS}"),
        };
        for key in ["function_call", "functions"] {
            ensure!(
                body.get(key)
                    .is_none_or(|value| !present(value) || value.as_str() == Some("none")),
                "Use tools instead of legacy functions"
            );
        }
        let mut tools = parse_tools(body.get("tools"))?;
        match body.get("tool_choice") {
            None | Some(Value::Null) => {}
            Some(value) if value.as_str() == Some("auto") => {}
            Some(value) if value.as_str() == Some("none") => tools.clear(),
            _ => bail!("Only auto and none tool_choice modes are supported"),
        }
        if body.get("n").is_some_and(|value| value.as_u64() != Some(1)) {
            bail!("Only one completion is supported");
        }
        let mut calls = HashMap::new();
        let messages = body
            .get("messages")
            .and_then(Value::as_array)
            .filter(|messages| !messages.is_empty())
            .ok_or_else(|| anyhow!("Expected a nonempty messages array"))?
            .iter()
            .map(|message| normalize_message(message, &mut calls))
            .collect::<Result<Vec<_>>>()?;
        let limit = match body
            .get("max_completion_tokens")
            .or_else(|| body.get("max_tokens"))
        {
            Some(value) => value
                .as_u64()
                .and_then(|limit| usize::try_from(limit).ok())
                .filter(|limit| *limit > 0)
                .ok_or_else(|| anyhow!("The completion token limit must be a positive integer"))?,
            None => context.min(1024),
        };
        let stream = match body.get("stream") {
            Some(value) => value
                .as_bool()
                .ok_or_else(|| anyhow!("stream must be a boolean"))?,
            None => false,
        };
        let include_usage = body
            .get("stream_options")
            .and_then(|options| options.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
        let sequence = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            id: format!("chatcmpl-{now}-{sequence}"),
            created: now,
            model,
            tools: Value::Array(tools),
            messages: Value::Array(messages),
            limit: limit.min(context),
            context,
            stream,
            include_usage,
        })
    }

    fn finish_reason(&self, usage: &Value, has_calls: bool) -> &'static str {
        if has_calls {
            return "tool_calls";
        }
        let completion_tokens = usage["completion_tokens"].as_u64().unwrap_or_default();
        let prompt_tokens = usage["prompt_tokens"].as_u64().unwrap_or_default();
        let total_tokens = prompt_tokens.saturating_add(completion_tokens);
        if completion_tokens >= self.limit as u64 || total_tokens >= self.context as u64 {
            "length"
        } else {
            "stop"
        }
    }

    fn chunk(&self, choices: Value) -> Value {
        let mut chunk = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": choices
        });
        if self.include_usage {
            chunk["usage"] = Value::Null;
        }
        chunk
    }
}

fn present(value: &Value) -> bool {
    !value.is_null() && !value.as_array().is_some_and(Vec::is_empty)
}

fn required_string<'a>(value: &'a Value, field: &str) -> Result<&'a str> {
    value[field]
        .as_str()
        .filter(|text| !text.is_empty())
        .ok_or_else(|| anyhow!("Expected a nonempty {field} string"))
}

fn tool_name(function: &Value) -> Result<&str> {
    let name = required_string(function, "name")?;
    ensure!(
        name.len() <= 64
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')),
        "Invalid function name"
    );
    Ok(name)
}

fn parse_tools(value: Option<&Value>) -> Result<Vec<Value>> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let tools = value
        .as_array()
        .ok_or_else(|| anyhow!("Expected a tools array"))?;
    let mut names = HashSet::new();
    for tool in tools {
        ensure!(
            tool["type"].as_str() == Some("function"),
            "Expected a function tool"
        );
        let function = &tool["function"];
        let name = tool_name(function)?;
        ensure!(names.insert(name), "Duplicate function name");
        ensure!(
            function.get("description").is_none_or(Value::is_string)
                && function.get("parameters").is_none_or(Value::is_object),
            "Invalid function description or parameters"
        );
    }
    Ok(tools.clone())
}

fn normalize_message(message: &Value, pending: &mut HashMap<String, String>) -> Result<Value> {
    let role = required_string(message, "role")?;
    ensure!(
        matches!(role, "system" | "user" | "assistant" | "tool"),
        "Unsupported message role: {role}"
    );
    ensure!(
        message
            .get("function_call")
            .is_none_or(|value| !present(value)),
        "Use tool_calls instead of legacy function_call"
    );
    let mut calls = Vec::new();
    if let Some(value) = message.get("tool_calls").filter(|value| !value.is_null()) {
        let items = value
            .as_array()
            .ok_or_else(|| anyhow!("Expected a tool_calls array"))?;
        ensure!(
            items.is_empty() || role == "assistant",
            "Expected an assistant tool call"
        );
        for call in items {
            ensure!(
                call["type"].as_str() == Some("function"),
                "Expected a function call"
            );
            let id = required_string(call, "id")?;
            let function = &call["function"];
            let name = tool_name(function)?;
            let args: Value = serde_json::from_str(
                function["arguments"]
                    .as_str()
                    .ok_or_else(|| anyhow!("Expected a function arguments string"))?,
            )?;
            ensure!(args.is_object(), "Expected a function arguments object");
            ensure!(
                pending.insert(id.into(), name.into()).is_none(),
                "Duplicate pending tool call ID"
            );
            calls.push(json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}));
        }
    }
    // Clients can mark a text part whose end is worth a snapshot.
    let mut marked = None;
    let content = match message.get("content") {
        Some(Value::String(content)) => content.clone(),
        Some(Value::Array(parts)) => {
            let mut content = String::new();
            for part in parts {
                ensure!(
                    part["type"].as_str() == Some("text"),
                    "Only plain text message content is supported"
                );
                content.push_str(
                    part["text"]
                        .as_str()
                        .ok_or_else(|| anyhow!("Each text part must have a text string"))?,
                );
                if part["cache_control"].is_object() {
                    marked = Some(content.len());
                }
            }
            content
        }
        None | Some(Value::Null) if !calls.is_empty() => String::new(),
        _ => bail!("Each message must have plain text content"),
    };
    let mut normalized = json!({"role": role, "content": content});
    if let Some(end) = marked.filter(|_| role == "user") {
        normalized["cache_prefix"] = json!(content[..end]);
    }
    if !calls.is_empty() {
        normalized["tool_calls"] = Value::Array(calls);
    }
    if role == "assistant" {
        if let Some(reasoning) = message.get("reasoning_content").and_then(Value::as_str) {
            normalized["reasoning_content"] = json!(reasoning);
        }
    }
    if role == "tool" {
        let id = required_string(message, "tool_call_id")?;
        let name = pending
            .remove(id)
            .ok_or_else(|| anyhow!("Tool result has no matching call ID"))?;
        normalized["name"] = json!(name);
    }
    Ok(normalized)
}

fn stream(request: Request, engine: &mut crate::Engine, completion: &Completion) -> Result<()> {
    let mut request = Some(request);
    let mut writer = None;
    let generation = engine.generate_with_tools(
        &completion.messages,
        &completion.tools,
        completion.limit,
        |delta| {
            let writer = stream_writer(&mut request, &mut writer, completion)?;
            let delta = match delta {
                Delta::Text(text) => json!({"content": text}),
                Delta::Thought(text) => json!({"reasoning_content": text}),
                // A comment, which clients ignore. If the client has left, the
                // write fails and ends the generation.
                Delta::Working => return write_chunk(writer, b": working\n\n"),
            };
            send_event(
                writer,
                &completion.chunk(json!([{
                    "index": 0, "delta": delta, "finish_reason": null
                }])),
            )
        },
    );

    match generation {
        Ok((usage, calls)) => {
            let writer = stream_writer(&mut request, &mut writer, completion)?;
            let reason = completion.finish_reason(&usage, !calls.is_empty());
            if !calls.is_empty() {
                let deltas: Vec<_> = calls
                    .into_iter()
                    .enumerate()
                    .map(|(index, mut call)| {
                        call["index"] = json!(index);
                        call
                    })
                    .collect();
                send_event(
                    writer,
                    &completion.chunk(json!([{
                        "index": 0, "delta": {"tool_calls": deltas}, "finish_reason": null
                    }])),
                )?;
            }
            send_event(
                writer,
                &completion.chunk(json!([{
                    "index": 0, "delta": {}, "finish_reason": reason
                }])),
            )?;
            if completion.include_usage {
                let mut chunk = completion.chunk(json!([]));
                chunk["usage"] = usage;
                send_event(writer, &chunk)?;
            }
        }
        Err(error) => {
            if let Some(request) = request {
                return send_error(request, 500, "server_error", &error.to_string());
            }
            let writer = writer.as_mut().ok_or_else(|| anyhow!("{error:#}"))?;
            send_event(writer, &error_body("server_error", &error.to_string()))?;
        }
    }

    let writer = writer
        .as_mut()
        .expect("stream starts before its final event");
    write_chunk(writer, b"data: [DONE]\n\n")?;
    writer.write_all(b"0\r\n\r\n")?;
    writer.flush()?;
    Ok(())
}

fn stream_writer<'a>(
    request: &mut Option<Request>,
    writer: &'a mut Option<Box<dyn Write + Send>>,
    completion: &Completion,
) -> Result<&'a mut Box<dyn Write + Send>> {
    if let Some(request) = request.take() {
        let mut response = request.into_writer();
        response.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n")?;
        send_event(
            &mut response,
            &completion.chunk(json!([{
                "index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null
            }])),
        )?;
        *writer = Some(response);
    }
    writer
        .as_mut()
        .ok_or_else(|| anyhow!("Could not start the response stream"))
}

fn send_event(writer: &mut impl Write, value: &Value) -> Result<()> {
    write_chunk(writer, format!("data: {value}\n\n").as_bytes())
}

fn write_chunk(writer: &mut impl Write, data: &[u8]) -> Result<()> {
    write!(writer, "{:X}\r\n", data.len())?;
    writer.write_all(data)?;
    writer.write_all(b"\r\n")?;
    writer.flush()?;
    Ok(())
}

fn send_json(request: Request, status: u16, value: Value) -> Result<()> {
    let header =
        Header::from_bytes("Content-Type", "application/json").expect("valid Content-Type header");
    request.respond(
        Response::from_string(value.to_string())
            .with_status_code(StatusCode(status))
            .with_header(header),
    )?;
    Ok(())
}

fn send_error(request: Request, status: u16, kind: &str, message: &str) -> Result<()> {
    send_json(request, status, error_body(kind, message))
}

fn error_body(kind: &str, message: &str) -> Value {
    json!({"error": {"message": message, "type": kind, "param": null, "code": null}})
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn plain_text_only() {
        let mut body =
            json!({"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]});
        let request = Completion::parse(body.clone(), 8192).unwrap();
        assert_eq!(request.messages[0]["content"], "hi");
        body["tools"] = json!([{"type":"function"}]);
        assert!(Completion::parse(body, 8192).is_err());
        assert!(Completion::parse(json!({"messages":[]}), 8192).is_err());
    }
    #[test]
    fn pi_tool_roundtrip() {
        let body = json!({
            "model": "glimmer_1_5",
            "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}],
            "messages": [
                {"role": "user", "content": "Read README.md"},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_read",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{\"path\":\"README.md\"}"}
                }]},
                {"role": "tool", "tool_call_id": "call_read", "content": "Glimmer Rust engine"}
            ]
        });
        let request = Completion::parse(body.clone(), 8192).unwrap();
        assert_eq!(request.model, MODEL_ALIAS);
        assert_eq!(request.tools[0]["function"]["name"], "read");
        assert_eq!(
            request.messages[1]["tool_calls"][0]["function"]["arguments"]["path"],
            "README.md"
        );
        assert_eq!(request.messages[2]["name"], "read");
        assert_eq!(request.finish_reason(&json!({}), true), "tool_calls");

        let mut mismatch = body;
        mismatch["messages"][2]["tool_call_id"] = json!("unknown");
        assert!(Completion::parse(mismatch, 8192).is_err());
    }

    #[test]
    fn cache_control_marks_a_prefix_of_the_message() {
        let request = Completion::parse(
            json!({"messages":[{"role":"user","content":[
                {"type":"text","text":"Rules. ","cache_control":{"type":"ephemeral"}},
                {"type":"text","text":"Hi"}
            ]}]}),
            8192,
        )
        .unwrap();
        assert_eq!(request.messages[0]["content"], "Rules. Hi");
        assert_eq!(request.messages[0]["cache_prefix"], "Rules. ");
    }

    #[test]
    fn stream_usage() {
        let req=Completion::parse(json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}),8192).unwrap();
        assert!(req.stream && req.include_usage);
        assert_eq!(
            req.finish_reason(&json!({"completion_tokens":64,"prompt_tokens":100}), false),
            "length"
        );
        assert_eq!(
            req.finish_reason(&json!({"completion_tokens":35,"prompt_tokens":100}), false),
            "stop"
        );
    }
}
