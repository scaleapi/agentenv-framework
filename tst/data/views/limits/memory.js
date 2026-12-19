function init(ctx) {
  const hoard = [];
  for (;;) hoard.push("x".repeat(4 * 1024 * 1024) + hoard.length);
}
function view(state, ctx) { return h("text", { value: "unreachable" }); }
