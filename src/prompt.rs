use anyhow::Result;
use minijinja::{context, Environment};
use serde_json::Value;

pub fn render(messages: &Value) -> Result<String> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    let template=include_str!("../../.venv/lib/python3.12/site-packages/muse_inference/tokenizers/glimmer_1_5/chat_template.jinja")
        .replace("{%- generation %}","").replace("{%- endgeneration %}","");
    Ok(env.render_str(&template,context!{
        messages=>messages, add_generation_prompt=>true, bos_token=>"<|begin_of_text|>",
        current_date=>chrono::Local::now().format("%Y-%m-%d").to_string(),reasoning_effort=>"low"
    })?)
}

#[derive(Default)]
pub struct Output {
    header: Vec<u8>,
    visible: bool,
    bytes: Vec<u8>,
}
impl Output {
    // Glimmer emits multiple recipient frames. Only publish complete user text.
    pub fn push(&mut self, piece: &[u8]) -> Option<String> {
        match piece {
            b"<|start|>" | b"<|eom|>" | b"<|eot|>" => {
                *self = Self::default();
                return None;
            }
            b"<|message|>" => {
                self.visible = matches!(self.header.as_slice(), b" to=user" | b"assistant to=user");
                self.header.clear();
                return None;
            }
            _ => {}
        }
        if !self.visible {
            if self.header.len() < 64 {
                self.header.extend_from_slice(piece);
            }
            return None;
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
