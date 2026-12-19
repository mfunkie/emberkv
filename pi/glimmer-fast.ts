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
  pi.on("before_provider_request", ({payload},ctx) => {
    if (full || ctx.model?.provider !== "muse-inference" || ctx.model.id !== "glimmer_1_5" || !payload.tools?.length) return;
    if (payload.tool_choice && typeof payload.tool_choice === "object") return;
    const tools=payload.tools.filter(t=>core.has(t.function?.name));
    if (!tools.length) return;
    return {...payload,tools};
  });
}
