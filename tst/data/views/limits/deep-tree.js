function init(ctx) { return {}; }
function view(state, ctx) {
  let node = h("text", { value: "bottom" });
  for (let i = 0; i < 60; i++) node = h("box", {}, node);
  return node;
}
