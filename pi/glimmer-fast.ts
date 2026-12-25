const FOLDER = "\nCurrent working directory: ";
const CONTEXT = ["\n\n<project_context>\n\n", "\n</project_context>\n"];

// Splits Pi's system prompt into the text that all projects share and the
// text about this project: its instruction files and its folder.
function splitSystem(text) {
  const start = text.lastIndexOf(FOLDER);
  if (start < 0) return;
  const newline = text.indexOf("\n", start + 1);
  const end = newline < 0 ? text.length : newline;
  let project = text.slice(start + 1, end) + "\n\n";
  let head = text.slice(0, start);
  const open = head.indexOf(CONTEXT[0]);
  const close = head.lastIndexOf(CONTEXT[1]);
  if (open >= 0 && close > open) {
    const after = close + CONTEXT[1].length;
    project = head.slice(open, after).trim() + "\n\n" + project;
    head = head.slice(0, open) + head.slice(after);
  }
  return { shared: head + text.slice(end), project };
}

// The engine can only reuse a prompt up to its first difference, and the tool
// definitions follow the system prompt. Put the project text in the first user
// message, so that projects share the rest. The mark asks the engine to save
// the prompt up to that point, too, for the next chat in the same project.
function moveProject(payload) {
  const messages = payload.messages ?? [];
  const user = messages.findIndex((message) => message.role === "user");
  const system = messages[0];
  if (user < 1 || system.role !== "system" || typeof system.content !== "string") return payload;
  const parts = splitSystem(system.content);
  if (!parts) return payload;
  const { content } = messages[user];
  const moved = [...messages];
  moved[0] = { ...system, content: parts.shared };
  moved[user] = {
    ...messages[user],
    content: [
      { type: "text", text: parts.project, cache_control: { type: "ephemeral" } },
      ...(typeof content === "string" ? [{ type: "text", text: content }] : content),
    ],
  };
  return { ...payload, messages: moved };
}

// The strengths in Meta's template. The engine uses 8 ("low") unless the prompt names another.
const STRENGTH = { medium: 32, high: 256, xhigh: 512 };

function setStrength({ reasoning_effort, ...payload }) {
  const strength = STRENGTH[reasoning_effort];
  const [system, ...rest] = payload.messages ?? [];
  if (!strength || system?.role !== "system" || typeof system.content !== "string") return payload;
  const content = `${system.content}\n\nReasoning strength: ${strength}.`;
  return { ...payload, messages: [{ ...system, content }, ...rest] };
}

// Keep Pi's sandbox and permission handlers active. Limit only the API payload.
const core = new Set(["read","edit","write","bash","grep","find","ls","ask_question"]);
export default function(pi) {
  let full = false;
  pi.on("before_agent_start", (event,ctx) => {
    if (ctx.model?.provider !== "muse-inference" || ctx.model.id !== "glimmer_1_5") return;
    full = /^\s*\[full\]/i.test(event.prompt);
    if (full) return;
    const opts=event.systemPromptOptions;
    if (!opts || opts.customPrompt) return;
    const text=event.systemPrompt;
    const start=text.indexOf("You are an expert coding assistant operating inside pi,");
    const end="Always read pi .md files completely and follow links to related docs (e.g., tui.md for TUI API details)";
    const stop=text.indexOf(end,start);
    if (start<0 || stop<0) return;
    const brief=[
      "You are Pi, a local coding assistant. Be concise. Read files before edits, preserve user work, verify changes, and report failures. Observe all permission and sandbox rules. Only use the tools supplied. For extra tools ask the user to prefix the request with [full].",
      ...(opts.promptGuidelines ?? [])
    ].join("\n");
    return {systemPrompt:text.slice(0,start)+brief+text.slice(stop+end.length)};
  });
  pi.on("before_provider_request", ({payload:original},ctx) => {
    if (ctx.model?.provider !== "muse-inference" || ctx.model.id !== "glimmer_1_5") return;
    const payload=setStrength(moveProject(original));
    if (full || !payload.tools?.length) return payload;
    if (payload.tool_choice && typeof payload.tool_choice === "object") return payload;
    const tools=payload.tools.filter(t=>core.has(t.function?.name));
    if (!tools.length) return payload;
    return {...payload,tools};
  });
}
