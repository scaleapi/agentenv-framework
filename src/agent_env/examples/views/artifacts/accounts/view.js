// A view of a CRM universe's accounts. Typing in the filter and picking a row change only this view's own state.

function init(ctx) {
  return { filter: "", selected: null };
}

function update(state, ev, ctx) {
  if (ev.name === "filter") return Object.assign({}, state, { filter: String(ev.values.q || "") });
  if (ev.name === "pick") return Object.assign({}, state, { selected: ev.payload.key });
  return state;
}

function dollars(n) {
  return "$" + String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

function view(state, ctx) {
  const accounts = ctx.inputs.accounts;
  if (!accounts) return h("text", { tone: "muted", value: "This universe has no crm/accounts.jsonl." });
  const amount = accounts.columns.indexOf("amount");
  const name = accounts.columns.indexOf("name");
  const needle = state.filter.toLowerCase();
  const rows = accounts.rows.filter(r => r.join(" ").toLowerCase().includes(needle));
  const total = accounts.rows.reduce((sum, r) => sum + Number(r[amount] || 0), 0);
  const largest = accounts.rows.reduce((max, r) => Math.max(max, Number(r[amount] || 0)), 1);
  const selected = accounts.rows.find(r => r[0] === state.selected);
  return h("stack", { gap: 3 },
    h("stack", { direction: "row", gap: 3 },
      h("box", { title: "Accounts" }, h("text", { tone: "large", value: String(accounts.total) })),
      h("box", { title: "Pipeline" }, h("text", { tone: "large", value: dollars(total) }))),
    h("input", { name: "q", label: "Filter", on: "filter", placeholder: "name, stage or id" }),
    h("table", { columns: accounts.columns, rows: rows, on: "pick", selected: state.selected || "" }),
    selected
      ? h("box", { title: selected[name], tone: "info" },
          h("meter", { value: Number(selected[amount]), max: largest, label: "Deal size against the largest" }),
          h("button", { label: "Open the records file", open: "crm/accounts.jsonl" }))
      : h("text", { tone: "muted", value: "Pick a row to see the account." }));
}
