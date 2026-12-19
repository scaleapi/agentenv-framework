function init(ctx) { return {}; }
function view(state, ctx) {
  const kids = [];
  for (let i = 0; i < 6000; i++) kids.push(h("text", { value: String(i) }));
  return h("stack", {}, kids);
}
