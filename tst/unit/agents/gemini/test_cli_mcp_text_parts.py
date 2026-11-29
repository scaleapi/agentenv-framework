"""cli_mcp_text_parts.py joins an MCP tool result made only of text blocks into one block, so the Gemini CLI's tool
output truncation, which takes a single text block, also covers a tool that answers in several (a count, then the
records). It patches the CLI's bundle in the image and in an install; here it patches a stand-in for the CLI's code, run
under Node."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys

import pytest

from tst.unit.agents.gemini.agent import AGENT_DIR

SCRIPT = AGENT_DIR / "cli_mcp_text_parts.py"
# The CLI's method as 0.38.2 has it, cut down to its MCP branch: one text block over the threshold is truncated.
CLI_CHUNK = """class DiscoveredMCPTool {}
class Scheduler {
  constructor(threshold) { this.threshold = threshold; }
  async truncateOutputIfNeeded(call, content) {
    let outputFile;
    if (Array.isArray(content) && content.length === 1 && "tool" in call && call.tool instanceof DiscoveredMCPTool) {
      const text = content[0].text;
      if (typeof text === "string" && text.length > this.threshold) {
        return { truncatedContent: [{ text: "Output too large. " + text.slice(0, 5) }], outputFile: "saved.txt" };
      }
    }
    return { truncatedContent: content, outputFile };
  }
}
module.exports = { DiscoveredMCPTool, Scheduler };
"""


def _patch(bundle) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), str(bundle)], capture_output=True, text=True)


@pytest.fixture
def bundle(tmp_path):
    (tmp_path / "chunk-A.js").write_text(CLI_CHUNK)
    (tmp_path / "other.js").write_text("console.log('unrelated');\n")
    return tmp_path


def test_the_patch_goes_in_once_and_leaves_other_files_alone(bundle):
    assert _patch(bundle).returncode == 0
    patched = (bundle / "chunk-A.js").read_text()

    assert _patch(bundle).returncode == 0
    assert (bundle / "chunk-A.js").read_text() == patched
    assert patched.count("agentenv: join MCP text blocks") == 1
    assert (bundle / "other.js").read_text() == "console.log('unrelated');\n"


def test_a_cli_whose_code_moved_fails_the_build(tmp_path):
    (tmp_path / "chunk-A.js").write_text("class Scheduler {}\n")

    result = _patch(tmp_path)

    assert result.returncode != 0 and "moved" in result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_the_patched_cli_truncates_a_long_result_of_several_text_blocks_and_joins_a_short_one(bundle):
    _patch(bundle)
    script = """const { DiscoveredMCPTool, Scheduler } = require(process.argv[1]);
const s = new Scheduler(20), mcp = { tool: new DiscoveredMCPTool() }, other = { tool: {} };
const long = [{ text: "Found 3 invoices" }, { text: "x".repeat(100) }];
const short = [{ text: "Found 1" }, { text: "[1]" }];
const image = [{ text: "Receipt" }, { inlineData: { mimeType: "image/png", data: "AAAA" } }];
(async () => console.log(JSON.stringify([
  await s.truncateOutputIfNeeded(mcp, long), await s.truncateOutputIfNeeded(mcp, short),
  await s.truncateOutputIfNeeded(mcp, image), await s.truncateOutputIfNeeded(other, long),
])))();
"""
    out = subprocess.run(["node", "-e", script, str(bundle / "chunk-A.js")], capture_output=True, text=True, check=True)
    long_result, short_result, image_result, other_result = json.loads(out.stdout)

    assert long_result == {"truncatedContent": [{"text": "Output too large. Found"}], "outputFile": "saved.txt"}
    assert short_result["truncatedContent"] == [{"text": "Found 1\n[1]"}]
    assert image_result["truncatedContent"] == [{"text": "Receipt"},
                                                {"inlineData": {"mimeType": "image/png", "data": "AAAA"}}]
    assert other_result["truncatedContent"] == [{"text": "Found 3 invoices"}, {"text": "x" * 100}]


def test_the_image_and_an_install_patch_the_cli_right_after_installing_it():
    dockerfile = (AGENT_DIR / "Dockerfile").read_text()
    install_sh = (AGENT_DIR / "install.sh").read_text()

    npm = dockerfile.index("npm ci ")
    patch = dockerfile.index("RUN python3 cli_mcp_text_parts.py /opt/agent/node_modules/")
    assert npm < patch < dockerfile.index("COPY requirements.txt")
    assert "cli_mcp_text_parts.py" in re.search(r'^AGENT_FILES="([^"]+)"$', install_sh, re.MULTILINE).group(1).split()
    assert install_sh.index("npm ci ") < install_sh.index("venv/bin/python app/cli_mcp_text_parts.py npm/node_modules/")
