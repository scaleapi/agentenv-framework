function init(ctx) { return {}; }
function view(state, ctx) { return h("text", { value: "x".repeat(3 * 1024 * 1024) }); }
