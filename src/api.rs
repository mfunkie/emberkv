use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const ADDRESS: &str = "127.0.0.1:8766";
const MODEL: &str = "glimmer-rust";
const MAX_BODY_BYTES: u64 = 8 * 1024 * 1024;
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub fn serve(mut engine: crate::Engine) -> Result<()> {
    let server = Server::http(ADDRESS).map_err(|error| anyhow!("bind {ADDRESS}: {error}"))?;
    eprintln!("Glimmer API at http://{ADDRESS}/v1");

    for request in server.incoming_requests() {
        if let Err(error) = handle(request, &mut engine) {
            eprintln!("HTTP request failed: {error:#}");
        }
    }
    Ok(())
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
                    "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "local","context_length":engine.context}]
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

    let mut content = String::new();
    match engine.generate(&completion.messages, completion.limit, |text| {
        content.push_str(text);
        Ok(())
    }) {
        Ok(usage) => {
            let reason = completion.finish_reason(&usage);
            send_json(
                request,
                200,
                json!({
                    "id": completion.id,
                    "object": "chat.completion",
                    "created": completion.created,
                    "model": MODEL,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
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
    messages: Value,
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
        if body
            .get("model")
            .is_some_and(|model| model.as_str() != Some(MODEL))
        {
            bail!("The only supported model is {MODEL}");
        }
        for key in ["tools", "functions"] {
            if body.get(key).is_some_and(present) {
                bail!("Tool and function calls are not supported");
            }
        }
        for key in ["tool_choice", "function_call"] {
            if body
                .get(key)
                .is_some_and(|value| !value.is_null() && value.as_str() != Some("none"))
            {
                bail!("Tool and function calls are not supported");
            }
        }
        if body.get("n").is_some_and(|value| value.as_u64() != Some(1)) {
            bail!("Only one completion is supported");
        }
        let messages = body
            .get("messages")
            .and_then(Value::as_array)
            .filter(|messages| !messages.is_empty())
            .ok_or_else(|| anyhow!("Expected a nonempty messages array"))?
            .iter()
            .map(normalize_message)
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
            messages: Value::Array(messages),
            limit: limit.min(context),
            context,
            stream,
            include_usage,
        })
    }

    fn finish_reason(&self, usage: &Value) -> &'static str {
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
            "model": MODEL,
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

fn normalize_message(message: &Value) -> Result<Value> {
    let role = message
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Each message must have a role"))?;
    if matches!(role, "tool" | "function")
        || ["tool_calls", "function_call"]
            .iter()
            .any(|key| message.get(key).is_some_and(present))
    {
        bail!("Tool and function calls are not supported");
    }
    if !matches!(role, "system" | "user" | "assistant") {
        bail!("Unsupported message role: {role}");
    }
    let content = match message.get("content") {
        Some(Value::String(content)) => content.clone(),
        Some(Value::Array(parts)) => {
            let mut content = String::new();
            for part in parts {
                if part["type"].as_str() != Some("text") {
                    bail!("Only plain text message content is supported");
                }
                content.push_str(
                    part["text"]
                        .as_str()
                        .ok_or_else(|| anyhow!("Each text part must have a text string"))?,
                );
            }
            content
        }
        _ => bail!("Each message must have plain text content"),
    };
    Ok(json!({"role": role, "content": content}))
}

fn stream(request: Request, engine: &mut crate::Engine, completion: &Completion) -> Result<()> {
    let mut request = Some(request);
    let mut writer = None;
    let generation = engine.generate(&completion.messages, completion.limit, |text| {
        if text.is_empty() {
            return Ok(());
        }
        let writer = stream_writer(&mut request, &mut writer, completion)?;
        send_event(
            writer,
            &completion.chunk(json!([{
                "index": 0, "delta": {"content": text}, "finish_reason": null
            }])),
        )
    });

    match generation {
        Ok(usage) => {
            let writer = stream_writer(&mut request, &mut writer, completion)?;
            send_event(
                writer,
                &completion.chunk(json!([{
                    "index": 0, "delta": {}, "finish_reason": completion.finish_reason(&usage)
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
    fn stream_usage() {
        let req=Completion::parse(json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}),8192).unwrap();
        assert!(req.stream && req.include_usage);
        assert_eq!(
            req.finish_reason(&json!({"completion_tokens":64,"prompt_tokens":100})),
            "length"
        );
        assert_eq!(
            req.finish_reason(&json!({"completion_tokens":35,"prompt_tokens":100})),
            "stop"
        );
    }
}
