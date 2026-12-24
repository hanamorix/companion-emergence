"""Raise a red scheduled workflow run where both developers look: one open issue per workflow (#906).

Run by `.github/workflows/scheduled-run-alarm.yml` when a scheduled run of a watched workflow completes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

# The runner-loss rule (#758) lives in the neighbouring script; the workflow checks both out.
_spec = importlib.util.spec_from_file_location("ci_rerun_runner_loss", Path(__file__).with_name("ci_rerun_runner_loss.py"))
_runner_loss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_runner_loss)

Gh = Callable[[list[str]], str]  # runs `gh <args>` and returns its stdout; raises on failure

BOT = "github-actions[bot]"  # who the workflow's token writes as
# Characters of a posted list. Chosen by hand: about 80 long test names, still readable in an issue; GitHub's own limit
# on a body is 65,536. What does not fit is counted in the post.
MAX_LIST = 8000
_PASSING = frozenset({"success", "skipped", "neutral"})
_REPORT = "mutation-report-"  # mutation.yml's artifact name, before the package
_DIGEST = re.compile(r"<!-- scheduled-run-alarm: list ([0-9a-f]{64}) -->")


def _code(text: str) -> str:
    """A job name as one code span: it is data, so it must not mention anyone or end the span."""
    return "`" + " ".join(text.split()).replace("`", "'") + "`"


def _pages(gh: Gh, path: str, key: str | None = None) -> Iterator[dict]:
    """Every item of a REST list (under `key` when the reply is an object), 100 at a time."""
    joiner = "&" if "?" in path else "?"
    for page in itertools.count(1):
        found = json.loads(gh(["api", f"{path}{joiner}per_page=100&page={page}"]))
        found = found[key] if key else found
        yield from found
        if len(found) < 100:
            return


def _bounded(lines: list[str]) -> list[str]:
    """As many whole lines as fit in MAX_LIST characters, and how many were left off."""
    size = 0
    for kept, line in enumerate(lines):
        size += len(line) + 1
        if size > MAX_LIST:
            return [*lines[:kept], "", f"…and {len(lines) - kept} more lines: see the run."]
    return lines


def _open_issue(gh: Gh, repo: str, marker: str) -> dict | None:
    """The bot's oldest open issue carrying `marker`, whatever its title is now."""
    for issue in _pages(gh, f"repos/{repo}/issues?state=open&sort=created&direction=asc"):
        # the issues list holds pull requests too
        if "pull_request" not in issue and issue["user"]["login"] == BOT and marker in (issue.get("body") or ""):
            return issue
    return None


def _post(gh: Gh, path: str, **fields: str) -> None:
    # -f sends each value as a plain string: `gh` reads no file and expands nothing from it.
    gh(["api", "-X", "POST", path, *(arg for key, value in fields.items() for arg in ("-f", f"{key}={value}"))])


def _last_reported(gh: Gh, repo: str, issue: dict) -> str | None:
    """The digest of the last list the bot reported on `issue`."""
    comments = _pages(gh, f"repos/{repo}/issues/{issue['number']}/comments")
    texts = [issue.get("body") or "", *(c.get("body") or "" for c in comments if c["user"]["login"] == BOT)]
    found = [digest for text in texts for digest in _DIGEST.findall(text)]
    return found[-1] if found else None


def _report(gh: Gh, repo: str, marker: str, title: str, text: str, digest: str | None = None) -> None:
    """Comment on the open issue carrying `marker`, or open one. With a `digest`, say nothing if it was the last one."""
    issue = _open_issue(gh, repo, marker)
    if digest is not None:
        if issue is not None and _last_reported(gh, repo, issue) == digest:
            print(f"the same list as last reported on issue #{issue['number']}; nothing posted")
            return
        text = f"{text}\n\n<!-- scheduled-run-alarm: list {digest} -->"
    if issue is None:
        _post(gh, f"repos/{repo}/issues", title=title, body=f"{marker}\n{text}")
    else:
        _post(gh, f"repos/{repo}/issues/{issue['number']}/comments", body=text)


def _excluded_tests(gh: Gh, run_id: int, repo: str) -> list[str]:
    """One line per test the run's mutation reports say was left out (`excluded-tests.txt`)."""
    listed = _pages(gh, f"repos/{repo}/actions/runs/{run_id}/artifacts", "artifacts")
    lines = []
    for name in sorted(a["name"] for a in listed if a["name"].startswith(_REPORT) and not a["expired"]):
        with tempfile.TemporaryDirectory() as folder:
            gh(["run", "download", str(run_id), "-R", repo, "-n", name, "-D", folder])
            tests = [
                line.strip()
                for file in Path(folder).rglob("excluded-tests.txt")
                for line in file.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip()
            ]
        lines += [f"- {_code('brain/' + name.removeprefix(_REPORT))}: {_code(test)}" for test in tests]
    return lines


def raise_alarm(workflow: str, conclusion: str, run_id: int, url: str, repo: str, *, gh: Gh) -> None:
    """Report the finished scheduled run of `workflow`."""
    # the failure first: a report that cannot be downloaded must not swallow it
    if conclusion != "success":
        _report_failure(workflow, conclusion, run_id, url, repo, gh=gh)
    # whatever the conclusion: in a red run the packages that passed still left their tests out
    lines = _excluded_tests(gh, run_id, repo) if workflow == "mutation" else []
    if lines:
        intro = f"A scheduled `{workflow}` run left out tests that fail on the unmutated copy: {url}"
        _report(gh, repo, f"<!-- scheduled-run-alarm: {workflow} excluded-tests -->", f"The `{workflow}` run leaves tests out",
                "\n".join([intro, "", *_bounded(lines)]), hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest())
    elif conclusion == "success":
        print(f"run {run_id}: green, nothing to report")


def _report_failure(workflow: str, conclusion: str, run_id: int, url: str, repo: str, *, gh: Gh) -> None:
    """Raise the run's jobs that did not pass."""
    jobs, notes = _runner_loss._latest_jobs(gh, run_id, repo)
    lines = [f"A scheduled run of `{workflow}` ended in `{conclusion}`: {url}", ""]
    lines += [f"- {_code(job['name'])}: {job['conclusion']}" for job in jobs if job["conclusion"] not in _PASSING]
    if _runner_loss.runner_loss_only(jobs, notes):
        lines += ["", "The only cause was that no runner was available: GitHub never gave these jobs one, and no test failed."]
    _report(gh, repo, f"<!-- scheduled-run-alarm: {workflow} failure -->", f"The scheduled `{workflow}` run is red", "\n".join(lines))


run_gh = _runner_loss.run_gh  # `gh <args>`'s stdout; a failed call raises


def main() -> int:
    """The workflow's entry point (`GH_TOKEN` authenticates `gh`). Red, saying why, when a call to GitHub fails."""
    env = os.environ
    try:
        raise_alarm(env["WORKFLOW_NAME"], env["CONCLUSION"], int(env["RUN_ID"]), env["RUN_URL"], env["REPO"], gh=run_gh)
    except subprocess.CalledProcessError as error:
        why = " ".join(f"{error} {error.stderr or ''}".split())
        print(f"::error::the {env['WORKFLOW_NAME']} run {env['RUN_ID']} was not fully reported: {why}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
