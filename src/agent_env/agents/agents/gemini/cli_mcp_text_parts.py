"""cli_mcp_text_parts.py BUNDLE_DIR: let the Gemini CLI's tool output truncation cover an MCP result of several text
blocks. The CLI truncates an MCP tool's output (saving it whole to a file the model can read) only when the result is a
single text block, so a tool that answers in two, a count and then the records, reaches the model whole however large:
one such result past the context window ends the turn ("Context window will overflow"). This joins an MCP result made
only of text blocks into one block before the CLI's truncation check. Idempotent; fails if the CLI's code moved."""
import re
import sys
from pathlib import Path

MARK = "/* agentenv: join MCP text blocks */"
ANCHOR = re.compile(r"^(\s*)async truncateOutputIfNeeded\(call, content\) \{\n", re.M)
JOIN = ('{i}  ' + MARK + ' if (Array.isArray(content) && content.length > 1 && "tool" in call && '
        'call.tool instanceof DiscoveredMCPTool && content.every((p) => p && typeof p === "object" && '
        'typeof p.text === "string" && Object.keys(p).length === 1)) {{ content = [{{ text: content.map((p) => p.text)'
        '.join("\\n") }}]; }}\n')

patched = 0
for f in sorted(Path(sys.argv[1]).glob("*.js")):
    s = f.read_text()
    if "async truncateOutputIfNeeded(call, content) {" not in s or MARK in s:
        patched += MARK in s
        continue
    s, n = ANCHOR.subn(lambda m: m.group(0) + JOIN.format(i=m.group(1)), s)
    if n:
        f.write_text(s)
        patched += n
if not patched:
    sys.exit("cli_mcp_text_parts.py: truncateOutputIfNeeded not found; the CLI's code moved")
print(f"cli_mcp_text_parts.py: joined MCP text blocks in {patched} copies of truncateOutputIfNeeded")
