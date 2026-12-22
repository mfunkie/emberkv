const FOLDER = "\nCurrent working directory: ";

// Pi ends its system prompt with the project folder, and the tool definitions
// follow it. The engine can only reuse a prompt up to its first difference, so
// name the folder in the first user message. Projects then share the rest.
function moveFolder(payload) {
  const messages = payload.messages ?? [];
  const user = messages.findIndex((message) => message.role === "user");
  const system = messages[0];
  if (user < 1 || system.role !== "system" || typeof system.content !== "string") return payload;
  const start = system.content.lastIndexOf(FOLDER);
  if (start < 0) return payload;
  const newline = system.content.indexOf("\n", start + 1);
  const end = newline < 0 ? system.content.length : newline;
  const line = system.content.slice(start + 1, end) + "\n\n";
  const { content } = messages[user];
  const moved = [...messages];
  moved[0] = { ...system, content: system.content.slice(0, start) + system.content.slice(end) };
  moved[user] = {
    ...messages[user],
    content: typeof content === "string" ? line + content : [{ type: "text", text: line }, ...content],
  };
  return { ...payload, messages: moved };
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
    const payload=moveFolder(original);
    if (full || !payload.tools?.length) return payload;
    if (payload.tool_choice && typeof payload.tool_choice === "object") return payload;
    const tools=payload.tools.filter(t=>core.has(t.function?.name));
    if (!tools.length) return payload;
    return {...payload,tools};
  });
}
