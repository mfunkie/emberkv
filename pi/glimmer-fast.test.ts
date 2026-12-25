// Run with: node --test pi/glimmer-fast.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import extension from "./glimmer-fast.ts";

const glimmer = { provider: "muse-inference", id: "glimmer_1_5" };
const tools = [{ type: "function", function: { name: "read" } }];

function send(payload, model = glimmer) {
  const handlers = {};
  extension({ on: (name, handler) => { handlers[name] = handler; } });
  return handlers.before_provider_request({ payload }, { model }) ?? payload;
}

function request(folder, content = "What is this?") {
  return {
    tools,
    messages: [
      { role: "system", content: `Be concise.\nCurrent working directory: ${folder}` },
      { role: "user", content },
      { role: "assistant", content: "A script." },
      { role: "user", content: "Thanks" },
    ],
  };
}

test("projects share the system prompt and name the folder in the first message", () => {
  const a = send(request("/code/a"));
  const b = send(request("/code/b c"));
  assert.equal(a.messages[0].content, "Be concise.");
  assert.deepEqual(a.messages[0], b.messages[0]);
  assert.deepEqual(b.messages[1].content, [
    { type: "text", text: "Current working directory: /code/b c\n\n", cache_control: { type: "ephemeral" } },
    { type: "text", text: "What is this?" },
  ]);
  assert.deepEqual(a.messages.slice(2), request("/code/a").messages.slice(2));
});

test("handles text parts and does not change Pi's own messages", () => {
  const payload = request("/code/a", [{ type: "text", text: "Hi" }, { type: "text", text: "there" }]);
  const before = structuredClone(payload);
  const sent = send(payload);
  assert.deepEqual(sent.messages[1].content, [
    { type: "text", text: "Current working directory: /code/a\n\n", cache_control: { type: "ephemeral" } },
    { type: "text", text: "Hi" },
    { type: "text", text: "there" },
  ]);
  assert.deepEqual(payload, before);
});

test("moves only the line that Pi wrote and keeps text around it", () => {
  const payload = request("/code/a");
  payload.messages[0].content =
    "Example:\nCurrent working directory: /old\nEnd.\nCurrent working directory: /code/a\n\nMore rules.";
  const sent = send(payload);
  assert.equal(sent.messages[0].content, "Example:\nCurrent working directory: /old\nEnd.\n\nMore rules.");
  assert.match(sent.messages[1].content[0].text, /^Current working directory: \/code\/a\n\n/);
});

test("moves project instructions with the folder and keeps skills shared", () => {
  const block =
    "<project_context>\n\nProject-specific instructions and guidelines:\n\n" +
    '<project_instructions path="/code/a/AGENTS.md">\nUse just. See </project_context>.\n</project_instructions>\n\n</project_context>';
  const payload = request("/code/a");
  payload.messages[0].content =
    `Be concise.\n\n${block}\n\n\nThe following skills help.\nCurrent working directory: /code/a`;
  const sent = send(payload);
  assert.equal(sent.messages[0].content, "Be concise.\n\nThe following skills help.");
  assert.equal(sent.messages[1].content[0].text, `${block}\n\nCurrent working directory: /code/a\n\n`);
});

test("also applies without tools", () => {
  const { tools: _, ...payload } = request("/code/a");
  assert.equal(send(payload).messages[0].content, "Be concise.");
});

test("turns Pi's thinking level into Glimmer's reasoning strength", () => {
  const low = send(request("/code/a"));
  for (const [reasoning_effort, strength] of [["medium", 32], ["high", 256], ["xhigh", 512]]) {
    const { messages, ...rest } = send({ ...request("/code/a"), reasoning_effort });
    assert.equal(messages[0].content, `Be concise.\n\nReasoning strength: ${strength}.`);
    assert.deepEqual(messages.slice(1), low.messages.slice(1));
    assert.deepEqual(rest, { tools });
  }
  assert.deepEqual(send({ ...request("/code/a"), reasoning_effort: "low" }), low);
  const summary = [{ role: "system", content: "Summarize." }, { role: "user", content: "Hi" }];
  assert.equal(send({ messages: summary, reasoning_effort: "xhigh" }).messages[0].content, "Summarize.\n\nReasoning strength: 512.");
});

test("leaves other requests alone", () => {
  const other = { ...request("/code/a"), reasoning_effort: "xhigh" };
  assert.equal(send(other, { provider: "openrouter", id: "x" }), other);
  for (const messages of [
    [{ role: "user", content: "Hi" }],
    [{ role: "system", content: "Summarize." }, { role: "user", content: "Hi" }],
    [{ role: "system", content: "Be concise.\nCurrent working directory: /code/a" }],
  ]) {
    assert.deepEqual(send({ tools, messages }).messages, messages);
  }
});
