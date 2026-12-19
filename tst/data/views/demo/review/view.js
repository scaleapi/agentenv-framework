// A view a run wrote among its outputs, which the review step names by its path.
const ITEMS = ["The launch date is right", "Support has signed off", "The data matches the report"];

function init(ctx) { return { done: [] }; }

function update(state, ev, ctx) {
  if (ev.name === "tick") {
    const done = state.done.includes(ev.payload) ? state.done.filter(i => i !== ev.payload) : state.done.concat([ev.payload]);
    return { done: done };
  }
  return state;
}

function view(state, ctx) {
  return {
    values: { checked: state.done.map(i => ITEMS[i]) },
    ui: h("stack", { gap: 3 },
      h("markdown", { input: "report" }),
      h("box", { title: "Checklist" },
        ITEMS.map((item, i) => h("stack", { direction: "row", gap: 2, align: "center", key: item },
          h("text", { value: (state.done.includes(i) ? "[x] " : "[ ] ") + item }),
          h("button", { label: state.done.includes(i) ? "untick" : "tick", on: "tick", payload: i })))),
      h("input", { name: "comment", label: "Comment", kind: "multiline" }),
      h("stack", { direction: "row", gap: 2 },
        h("button", { label: "Approve", tone: "good", submit: "approve" }),
        h("button", { label: "Reject", tone: "bad", submit: "reject" })))
  };
}
