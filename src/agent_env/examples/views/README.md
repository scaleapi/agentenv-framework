Two views to copy: a review form and a view of a CRM universe's accounts.

A view is a folder with `view.json` (the `agentenv-view/v1` document) and, for a scripted view, the script it names.
The explorer draws it with its own components. A script runs in an isolated runtime with no network and no access to
the page: it gets the inputs the view declares, read from the files of what it draws, and returns trees of the explorer's
primitives. It can ask the explorer for a further page of an input, to open a file, and, in a review, to record the
decision a person clicks.

- `artifacts/report-review/`: names its inputs among a review's files (`report.md`, the previous round's
  `report.md`, `data.csv`) and draws the report, its changes, the data and a static `reviewer_overview.html`, then a
  ranking the script keeps, a risk choice, an edit to the report, a comment and the three verdicts.
- `artifacts/accounts/`: reads `crm/accounts.jsonl` from a universe and draws a count, a total, a filter, the table and
  the selected account.

Register both with `agent-env bundle register <this folder>`. A review step names its view by id, and a Universe names
its view in its `view` field.
