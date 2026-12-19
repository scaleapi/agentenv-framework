// A review form for a report a run wrote. The host hands over the declared inputs, keeps the named fields (risk,
// comment) and the editor's text itself, and records a decision only when a person clicks a verdict button.
// The script adds one value of its own, the ranking, which it keeps in its state.

function init(ctx) {
  return { order: ["Plan A", "Plan B", "Plan C"] };
}

function update(state, ev, ctx) {
  if (ev.name === "up" || ev.name === "down") {
    const order = state.order.slice();
    const i = ev.payload;
    const j = ev.name === "up" ? i - 1 : i + 1;
    if (j < 0 || j >= order.length) return state;
    [order[i], order[j]] = [order[j], order[i]];
    return { order: order };
  }
  return state;
}

function view(state, ctx) {
  const before = ctx.inputs.report_before;
  return {
    values: { ranking: state.order },
    ui: h("stack", { gap: 3 },
      h("tabs", { labels: ["Report", "Changes", "Data", "Overview"] },
        h("markdown", { input: "report" }),
        before === null
          ? h("text", { tone: "muted", value: "This is the first round, so there is nothing to compare." })
          : h("diff", { before: before, after: ctx.inputs.report, label: "report.md since the last round" }),
        h("table", { input: "data" }),
        h("html", { ref: "reviewer_overview.html", title: "Reviewer overview" })),
      h("box", { title: "Rank the plans, best first" },
        h("stack", { gap: 1 },
          state.order.map((plan, i) =>
            h("stack", { direction: "row", gap: 2, align: "center", key: plan },
              h("text", { value: (i + 1) + ". " + plan }),
              i > 0 ? h("button", { label: "up", on: "up", payload: i }) : null,
              i < state.order.length - 1 ? h("button", { label: "down", on: "down", payload: i }) : null)))),
      h("choice", { name: "risk", label: "Risk", options: ["low", "medium", "high"] }),
      h("editor", { name: "report_edit", ref: "report.md", label: "Edit the report (optional)" }),
      h("input", { name: "comment", label: "Comment", kind: "multiline" }),
      h("stack", { direction: "row", gap: 2 },
        h("button", { label: "Approve", tone: "good", submit: "approve" }),
        h("button", { label: "Return for revision", submit: "revise" }),
        h("button", { label: "Reject", tone: "bad", submit: "reject" })))
  };
}
