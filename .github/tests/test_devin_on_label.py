#!/usr/bin/env python3
"""Regression test for script injection in .github/workflows/devin-on-label.yml.

Renders each `run:` step the way GitHub Actions does (`${{ ... }}` is substituted
into the script text before bash runs it) for an issue with a malicious title and
body, runs the steps with bash against stubbed `curl`, and checks that the
payloads stay data.
"""

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / "workflows" / "devin-on-label.yml"

EXPR_RE = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")

MALICIOUS_TITLE = 'x$(touch "$PWN_DIR/title") `touch "$PWN_DIR/title-bt"` \'quoted\' "$DEVIN_API_KEY"'
MALICIOUS_BODY = (
    "Normal looking bug report.\n"
    "EOF\n"
    'touch "$PWN_DIR/body-eof"\n'
    'echo "PWNED=1" >> "$GITHUB_ENV"\n'
    'cat > /dev/null <<\'EOF\'\n'
    '$(touch "$PWN_DIR/body-subst")\n'
    "EOF"
)
SESSION_URL = 'https://app.devin.ai/sessions/abc$(touch "$PWN_DIR/output")'

CURL_STUB = """#!/usr/bin/env bash
printf '%s\\n' "$@" >> "$CURL_LOG"
printf '%s\\n' '---' >> "$CURL_LOG"
for arg in "$@"; do
  case "$arg" in
    https://api.devin.ai/*) cat "$DEVIN_RESPONSE"; exit 0 ;;
  esac
done
"""


def context_value(expr: str, outputs: dict) -> str:
    values = {
        "github.event.issue.html_url": "https://github.com/COG-GTM/llama.cpp/issues/4242",
        "github.event.issue.title": MALICIOUS_TITLE,
        "github.event.issue.body": MALICIOUS_BODY,
        "github.event.issue.number": "4242",
        "github.event.label.name": "devin",
        "github.repository": "COG-GTM/llama.cpp",
        "secrets.DEVIN_API_KEY": "dummy-devin-key",
        "secrets.GITHUB_TOKEN": "dummy-github-token",
    }
    for step_id, step_outputs in outputs.items():
        for key, value in step_outputs.items():
            values[f"steps.{step_id}.outputs.{key}"] = value
    if expr not in values:
        raise KeyError(f"unexpected expression in run script: {expr}")
    return values[expr]


def render(text: str, outputs: dict) -> str:
    return EXPR_RE.sub(lambda m: context_value(m.group(1), outputs), text)


def read_outputs(path: Path) -> dict:
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)


class DevinOnLabelWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.workflow = yaml.safe_load(WORKFLOW.read_text())
        self.steps = self.workflow["jobs"]["create-devin-session"]["steps"]

    def test_run_scripts_have_no_expressions(self):
        for step in self.steps:
            if "run" in step:
                self.assertIsNone(EXPR_RE.search(step["run"]),
                                  f"step {step['name']!r} interpolates ${{{{ }}}} into its script; pass it via env:")

    def test_malicious_issue_is_not_executed(self):
        if shutil.which("jq") is None:
            self.skipTest("jq is required")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "work"
            pwn = tmp_path / "pwn"
            bin_dir = tmp_path / "bin"
            for d in (work, pwn, bin_dir):
                d.mkdir()
            curl = bin_dir / "curl"
            curl.write_text(CURL_STUB)
            curl.chmod(curl.stat().st_mode | stat.S_IEXEC)
            response = tmp_path / "devin.json"
            response.write_text(json.dumps({"url": SESSION_URL, "session_id": "abc", "is_new_session": True}))
            curl_log = tmp_path / "curl.log"
            github_env = tmp_path / "github_env"
            github_env.touch()
            outputs: dict = {}

            for step in self.steps:
                if "run" not in step:
                    continue
                github_output = tmp_path / "github_output"
                github_output.touch()
                env = dict(os.environ)
                env.update({
                    "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                    "PWN_DIR": str(pwn),
                    "CURL_LOG": str(curl_log),
                    "DEVIN_RESPONSE": str(response),
                    "GITHUB_ENV": str(github_env),
                    "GITHUB_OUTPUT": str(github_output),
                })
                env.update({k: render(str(v), outputs) for k, v in step.get("env", {}).items()})
                script = work / "step.sh"
                script.write_text(render(step["run"], outputs))
                # GitHub's default shell for run steps: bash --noprofile --norc -eo pipefail {0}
                subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
                               cwd=work, env=env, check=False, capture_output=True)
                if "id" in step:
                    outputs[step["id"]] = read_outputs(github_output)

            self.assertEqual(sorted(p.name for p in pwn.iterdir()), [], "issue payload executed as shell")
            # the comment step only runs when these outputs satisfy its `if:` condition
            self.assertEqual(outputs.get("devin", {}).get("url"), SESSION_URL)
            self.assertEqual(outputs.get("devin", {}).get("is_new_session"), "true")
            self.assertEqual(github_env.read_text(), "", "issue payload wrote to GITHUB_ENV")

            prompt = (work / "prompt.txt").read_text()
            self.assertIn(f"Title: {MALICIOUS_TITLE}\n", prompt)
            self.assertIn(f"Body:\n{MALICIOUS_BODY}\n", prompt)

            log = curl_log.read_text()
            sent = json.loads(log.split("\n-d\n", 1)[1].split("\n---\n", 1)[0])
            self.assertEqual(sent["title"], f"Issue #4242: {MALICIOUS_TITLE}")
            self.assertEqual(sent["prompt"], prompt)
            self.assertIn("issue:4242", sent["tags"])

            comment = json.loads((work / "body.json").read_text())
            self.assertIn(SESSION_URL, comment["body"])
            self.assertIn("https://api.github.com/repos/COG-GTM/llama.cpp/issues/4242/comments", log)


if __name__ == "__main__":
    unittest.main()
