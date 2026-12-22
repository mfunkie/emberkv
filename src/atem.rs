use anyhow::{ensure, Context, Result};
use serde_json::{Map, Value};

fn open_tag<'a>(text: &'a str, tag: &str) -> Option<(&'a str, &'a str)> {
    let attributes = text.strip_prefix(tag)?.strip_prefix(' ')?;
    let (name, tail) = attributes
        .trim_start()
        .strip_prefix("name=\"")?
        .split_once('"')?;
    Some((name, tail.trim_start().strip_prefix('>')?))
}

fn parameter_value(text: &str) -> Option<(&str, &str)> {
    const END: &str = "</atem:parameter>";
    for (index, _) in text.match_indices(END) {
        let remainder = text[index + END.len()..].trim_start();
        if remainder.starts_with("<atem:parameter ") || remainder.starts_with("</atem:invoke>") {
            return Some((&text[..index], remainder));
        }
    }
    None
}

fn typed(raw: &str, schema: &Value) -> Result<Value> {
    if schema["type"] == "string" {
        return Ok(Value::String(raw.into()));
    }
    if let Some(variants) = schema["anyOf"]
        .as_array()
        .or_else(|| schema["oneOf"].as_array())
    {
        for variant in variants {
            if let Ok(value) = typed(raw, variant) {
                return Ok(value);
            }
        }
        anyhow::bail!("Tool argument does not match any declared type");
    }
    if let Some(types) = schema["type"].as_array() {
        for kind in types {
            if let Ok(value) = typed(raw, &serde_json::json!({"type":kind})) {
                return Ok(value);
            }
        }
        anyhow::bail!("Tool argument does not match any declared type");
    }
    let kind = schema["type"].as_str();
    if kind.is_none() {
        return Ok(Value::String(raw.into()));
    }
    let value: Value = serde_json::from_str(raw).context("Invalid ATEM argument JSON")?;
    let valid = match kind {
        Some("integer") => value.is_i64() || value.is_u64(),
        Some("number") => value.is_number(),
        Some("boolean") => value.is_boolean(),
        Some("array") => value.is_array(),
        Some("object") => value.is_object(),
        Some("null") => value.is_null(),
        _ => false,
    };
    ensure!(valid, "Tool argument has the wrong type");
    Ok(value)
}

/// Finds the tool that an invocation names. As in Meta's parser, `name.name`
/// also means `name`, and the invocation decides, not the frame's recipient.
fn declared<'a>(tools: &'a [Value], called: &str) -> Option<&'a Value> {
    let named = |name: &str| {
        tools
            .iter()
            .find(|tool| tool["function"]["name"].as_str() == Some(name))
    };
    named(called).or_else(|| {
        let (scope, name) = called.split_once('.')?;
        named(name).filter(|_| scope == name)
    })
}

pub fn call(body: &str, tools: &[Value]) -> Result<(String, Value)> {
    let body = body.trim();
    let wrapped = body.strip_prefix("<atem:function_calls>");
    let (name, mut tail) = open_tag(wrapped.unwrap_or(body).trim_start(), "<atem:invoke")
        .context("Invalid ATEM invocation")?;
    let function =
        &declared(tools, name).with_context(|| format!("Tool {name} is not declared"))?["function"];
    let schema = &function["parameters"];
    let mut args = Map::new();
    tail = tail.trim_start();
    while let Some((key, rest)) = open_tag(tail, "<atem:parameter") {
        let (raw, remainder) = parameter_value(rest).context("Unclosed ATEM parameter")?;
        let properties = &schema["properties"];
        let property = properties
            .get(key)
            .or_else(|| schema.get("additionalProperties"));
        ensure!(
            property != Some(&Value::Bool(false)) && (property.is_some() || properties.is_null()),
            "Tool argument {key} is not declared"
        );
        let value = typed(raw, property.unwrap_or(&Value::Null))
            .with_context(|| format!("Invalid tool argument {key}"))?;
        ensure!(
            args.insert(key.into(), value).is_none(),
            "Duplicate tool argument {key}"
        );
        tail = remainder;
    }
    tail = tail
        .strip_prefix("</atem:invoke>")
        .context("Unclosed ATEM invocation")?
        .trim();
    if wrapped.is_some() {
        tail = tail
            .strip_prefix("</atem:function_calls>")
            .context("Unclosed ATEM block")?
            .trim();
    }
    ensure!(tail.is_empty(), "Unexpected data after ATEM invocation");
    if let Some(required) = schema["required"].as_array() {
        for key in required.iter().filter_map(Value::as_str) {
            ensure!(args.contains_key(key), "Missing tool argument {key}");
        }
    }
    let name = function["name"].as_str().unwrap_or_default().into();
    Ok((name, Value::Object(args)))
}
