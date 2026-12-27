"""scripts/ci_scheduled_run_alarm.py + .github/workflows/scheduled-run-alarm.yml — #906.

A scheduled workflow that goes red tells only the Actions tab and one person's mail; the weekly `mutation` run was red
for eight runs before anyone filed it. The alarm raises a red scheduled run, or a green `mutation` run that left tests
out (`excluded-tests.txt`), as one issue per workflow. Every test here uses a fake `gh`; nothing calls GitHub.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO / ".github" / "workflows"
BOT = "github-actions[bot]"
LOSS = "The job was not acquired by Runner of type hosted even after multiple attempts"
URL = "https://github.com/o/r/actions/runs/5"


def _load():
    spec = importlib.util.spec_from_file_location("ci_scheduled_run_alarm_under_test", REPO / "scripts" / "ci_scheduled_run_alarm.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeGh:
    """A repository with one finished run: its `jobs`, their `notes` (annotations), its report `artifacts`
    (`{name: excluded-tests.txt text}`) and the open `issues` and their `comments`. Posting changes them."""

    def __init__(self, *, jobs=(), notes=None, artifacts=None, issues=(), expired=()):
        self.jobs = list(jobs)
        self.notes = notes or {}
        self.artifacts = artifacts or {}
        self.expired = set(expired)
        self.issues = list(issues)
        self.comments: dict[int, list[dict]] = {}
        self.calls = []

    def __call__(self, args):
        self.calls.append(args)
        if args[:2] == ["run", "download"]:
            name, dest = args[args.index("-n") + 1], Path(args[args.index("-D") + 1])
            if self.artifacts[name] is None or name in self.expired:  # a report that cannot be fetched
                raise subprocess.CalledProcessError(1, ["gh", *args], stderr="HTTP 500")
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "results.txt").write_text("", encoding="utf-8")
            (dest / "excluded-tests.txt").write_text(self.artifacts[name], encoding="utf-8")
            return ""
        post = args[1:3] == ["-X", "POST"]
        path, _, query = args[3 if post else 1].partition("?")
        if post:
            fields = dict(a.split("=", 1) for a in args[5::2])
            if path.endswith("/comments"):
                self.comments.setdefault(int(path.split("/")[-2]), []).append({"user": {"login": BOT}, **fields})
            else:
                self.issues.append({"number": 100 + len(self.issues), "user": {"login": BOT}, **fields})
            return "{}"
        params = dict(p.split("=") for p in query.split("&") if p)
        page = int(params.get("page", 1))
        if path.endswith("/annotations"):
            return json.dumps([{"message": m} for m in self.notes.get(int(path.split("/")[-2]), [])])
        if path.endswith("/jobs"):
            return json.dumps({"jobs": self.jobs})
        if path.endswith("/artifacts"):
            size = int(params.get("per_page", 30))  # GitHub's default page
            found = [{"name": n, "expired": n in self.expired} for n in self.artifacts]
            return json.dumps({"artifacts": found[(page - 1) * size : page * size]})
        if path.endswith("/comments"):
            found = self.comments.get(int(path.split("/")[-2]), [])
        else:
            assert path == "repos/o/r/issues" and "state=open" in query
            found = self.issues
        return json.dumps(found[(page - 1) * 100 : page * 100])

    def posts(self):
        return [c for c in self.calls if c[1:3] == ["-X", "POST"]]


def _job(job_id, name, conclusion):
    return {"id": job_id, "name": name, "conclusion": conclusion}


def _alarm(alarm, gh, conclusion="failure", workflow="mutation"):
    alarm.raise_alarm(workflow, conclusion, 5, URL, "o/r", gh=gh)


def test_a_red_run_opens_one_issue_and_the_next_red_run_comments_on_it_even_when_retitled():
    alarm = _load()
    gh = FakeGh(jobs=[_job(1, "choose the subpackages", "success"), _job(2, "mutate brain/memory", "failure"),
                      _job(3, "mutate brain/notes", "timed_out"), _job(4, "mutate brain/soul", "skipped")])
    _alarm(alarm, gh)
    (issue,) = gh.issues
    assert "mutation" in issue["title"] and URL in issue["body"]
    assert "`mutate brain/memory`: failure" in issue["body"] and "`mutate brain/notes`: timed_out" in issue["body"]
    assert "choose the subpackages" not in issue["body"] and "brain/soul" not in issue["body"]
    assert "no runner" not in issue["body"].lower()
    issue["title"] = "renamed by a person"
    _alarm(alarm, gh)
    assert len(gh.issues) == 1 and URL in gh.comments[issue["number"]][0]["body"]
    # another workflow gets its own issue
    _alarm(alarm, gh, workflow="timing")
    assert len(gh.issues) == 2


def test_only_the_bots_open_issue_with_the_marker_is_used_however_far_down_the_list():
    alarm = _load()
    first = FakeGh(jobs=[_job(2, "timing windows-latest", "failure")])
    _alarm(alarm, first, workflow="timing")
    marked = first.issues[0]["body"]
    others = [{"number": n, "user": {"login": BOT}, "body": None} for n in range(1, 101)]
    others += [
        {"number": 201, "user": {"login": "someone"}, "body": marked},
        {"number": 202, "user": {"login": BOT}, "body": marked, "pull_request": {}},
        {"number": 203, "user": {"login": BOT}, "body": marked},
    ]
    gh = FakeGh(jobs=first.jobs, issues=others)
    _alarm(alarm, gh, workflow="timing")
    assert list(gh.comments) == [203] and len(gh.issues) == len(others)


def test_it_says_when_the_only_cause_was_that_no_runner_was_available():
    alarm = _load()
    gh = FakeGh(jobs=[_job(2, "timing macos-latest", "cancelled")], notes={2: [LOSS]})
    _alarm(alarm, gh, conclusion="cancelled", workflow="timing")
    assert "no runner was available" in gh.issues[0]["body"]


def test_a_green_mutation_run_that_left_tests_out_is_raised_and_the_same_list_is_not_repeated():
    alarm = _load()
    # more reports than one page of 100 holds, the last listed with tests left out, and one that has expired
    artifacts = {**{f"mutation-report-p{n}": "" for n in range(100)},
                 "mutation-report-memory": "tests/a.py::test_one\n", "mutation-report-notes": "","mutation-report-old": "gone\n", "other": "nope\n"}
    gh = FakeGh(jobs=[_job(2, "mutate brain/memory", "failure")], artifacts=artifacts, expired={"mutation-report-old"})
    _alarm(alarm, gh)  # an open failure issue must not take the excluded-test reports
    _alarm(alarm, gh, conclusion="success")
    failures, excluded = gh.issues
    assert "brain/memory" in excluded["body"] and "`tests/a.py::test_one`" in excluded["body"] and URL in excluded["body"]
    assert "brain/notes" not in excluded["body"] and "nope" not in excluded["body"]
    _alarm(alarm, gh, conclusion="success")
    assert len(gh.posts()) == 2  # the same list: nothing new
    # only the bot's own marker says what was last reported; a person quoting one changes nothing
    quoted = f"<!-- scheduled-run-alarm: list {'0' * 64} -->"
    gh.comments[excluded["number"]] = [{"user": {"login": "someone"}, "body": quoted}]
    _alarm(alarm, gh, conclusion="success")
    assert len(gh.posts()) == 2
    gh.comments.clear()
    artifacts["mutation-report-notes"] = "tests/b.py::test_two\n"
    _alarm(alarm, gh, conclusion="success")
    _alarm(alarm, gh, conclusion="success")
    (comment,) = gh.comments[excluded["number"]]
    assert "`tests/b.py::test_two`" in comment["body"] and len(gh.posts()) == 3
    # back to the first list: it differs from the last one reported, so it is said again
    artifacts["mutation-report-notes"] = ""
    _alarm(alarm, gh, conclusion="success")
    assert len(gh.comments[excluded["number"]]) == 2 and failures["number"] not in gh.comments


def test_a_red_mutation_run_also_reports_the_left_out_tests_even_when_a_download_then_fails():
    alarm = _load()
    jobs = [_job(2, "mutate brain/memory", "failure")]
    gh = FakeGh(jobs=jobs, artifacts={"mutation-report-bridge": "tests/a.py::test_one\n"})
    _alarm(alarm, gh)
    failure, excluded = gh.issues
    assert "`mutate brain/memory`: failure" in failure["body"] and "test_one" not in failure["body"]
    assert "`tests/a.py::test_one`" in excluded["body"] and "passed" not in excluded["body"]
    # the failure is posted before any report is read, so a download that fails cannot swallow it
    broken = FakeGh(jobs=jobs, artifacts={"mutation-report-bridge": None})
    with pytest.raises(subprocess.CalledProcessError):
        _alarm(alarm, broken)
    assert [i["body"] for i in broken.issues] == [failure["body"]]


def test_a_long_list_is_cut_at_a_whole_line_and_a_change_past_the_cut_still_counts():
    alarm = _load()
    ids = [f"tests/t.py::test_{n:04}" for n in range(2000)]
    gh = FakeGh(artifacts={"mutation-report-memory": "\n".join(ids)})
    _alarm(alarm, gh, conclusion="success")
    body = gh.issues[0]["body"]
    assert len(body) < alarm.MAX_LIST + 1500 and "more lines" in body
    assert all(line.endswith("`") for line in body.splitlines() if line.startswith("- "))
    gh.artifacts["mutation-report-memory"] = "\n".join([*ids[:-1], "tests/t.py::test_new"])
    _alarm(alarm, gh, conclusion="success")
    assert len(gh.posts()) == 2


def test_main_reads_the_run_from_the_environment_and_a_failed_call_is_red_and_says_why(monkeypatch, capsys):
    alarm = _load()
    for key, value in {"WORKFLOW_NAME": "timing", "CONCLUSION": "failure", "RUN_ID": "5", "RUN_URL": URL, "REPO": "o/r"}.items():
        monkeypatch.setenv(key, value)
    gh = FakeGh(jobs=[_job(2, "timing windows-latest", "failure")])
    monkeypatch.setattr(alarm, "run_gh", gh)
    assert alarm.main() == 0 and len(gh.issues) == 1

    def refused(args):
        raise subprocess.CalledProcessError(1, ["gh", *args], stderr="HTTP 403: Resource not accessible\nby integration")

    monkeypatch.setattr(alarm, "run_gh", refused)
    assert alarm.main() == 1
    out = capsys.readouterr().out
    assert "::error::" in out and "HTTP 403: Resource not accessible by integration" in out


def test_job_names_and_test_ids_cannot_mention_anyone_or_break_out_of_their_code_span():
    alarm = _load()
    gh = FakeGh(jobs=[_job(2, "a` @someone <!-- x -->\n@other", "failure")])
    _alarm(alarm, gh)
    assert "- `a' @someone <!-- x --> @other`: failure" in gh.issues[0]["body"].splitlines()
    gh = FakeGh(artifacts={"mutation-report-memory": "tests/t.py::test_a[`@someone]\n"})
    _alarm(alarm, gh, conclusion="success")
    assert "- `brain/memory`: `tests/t.py::test_a['@someone]`" in gh.issues[0]["body"].splitlines()


def test_a_green_run_with_nothing_to_report_posts_nothing_and_a_run_that_started_no_job_is_still_raised():
    alarm = _load()
    for workflow in ("timing", "mutation"):
        gh = FakeGh(artifacts={"mutation-report-memory": ""})
        _alarm(alarm, gh, conclusion="success", workflow=workflow)
        assert gh.posts() == []
    gh = FakeGh()
    _alarm(alarm, gh, conclusion="startup_failure", workflow="timing")
    assert "startup_failure" in gh.issues[0]["body"] and "no runner" not in gh.issues[0]["body"].lower()


def _workflows():
    return {path: yaml.safe_load(path.read_text(encoding="utf-8")) for path in sorted(WORKFLOWS.glob("*.y*ml"))}


@pytest.mark.no_base_failure(reason="reads .github/, which the check keeps from the head")
def test_every_scheduled_workflow_is_watched():
    workflows = _workflows()
    scheduled = {wf.get("name", path.name) for path, wf in workflows.items()
                 if isinstance(wf[True], dict) and "schedule" in wf[True]}  # bare `on:` is True
    watched = workflows[WORKFLOWS / "scheduled-run-alarm.yml"][True]["workflow_run"]["workflows"]
    assert scheduled and set(watched) == scheduled


@pytest.mark.no_base_failure(reason="reads .github/, which the check keeps from the head")
def test_the_workflow_watches_scheduled_runs_on_the_default_branch_with_least_privilege():
    wf = _workflows()[WORKFLOWS / "scheduled-run-alarm.yml"]
    assert wf[True]["workflow_run"]["types"] == ["completed"]
    assert wf["permissions"] == {"actions": "read", "checks": "read", "contents": "read", "issues": "write"}
    (job,) = wf["jobs"].values()
    assert "github.event.workflow_run.event == 'schedule'" in job["if"]
    assert "github.event.workflow_run.head_branch == github.event.repository.default_branch" in job["if"]
    assert job["runs-on"] == "ubuntu-latest" and 0 < job["timeout-minutes"] <= 30
    assert job["concurrency"]["group"] == "scheduled-run-alarm-${{ github.event.workflow_run.name }}"
    checkout, run_step = job["steps"]
    assert "ref" not in checkout["with"]
    # the script loads the runner-loss rule from its neighbour, so both must be checked out
    assert checkout["with"]["sparse-checkout"].split() == ["scripts/ci_scheduled_run_alarm.py", "scripts/ci_rerun_runner_loss.py"]
    assert run_step["run"].strip() == "python3 scripts/ci_scheduled_run_alarm.py"
    assert run_step["env"] == {
        "WORKFLOW_NAME": "${{ github.event.workflow_run.name }}",
        "CONCLUSION": "${{ github.event.workflow_run.conclusion }}",
        "RUN_ID": "${{ github.event.workflow_run.id }}",
        "RUN_URL": "${{ github.event.workflow_run.html_url }}",
        "REPO": "${{ github.repository }}",
        "GH_TOKEN": "${{ github.token }}",
    }
    # the excluded-test report relies on mutation.yml's artifact and file names; a rename there would silence it
    mutate = _workflows()[WORKFLOWS / "mutation.yml"]["jobs"]["mutate"]["steps"]
    (upload,) = [s for s in mutate if str(s.get("uses", "")).startswith("actions/upload-artifact")]
    assert upload["with"]["name"] == _load()._REPORT + "${{ matrix.package }}" and upload["with"]["path"] == "report/"
    assert any("report/excluded-tests.txt" in s.get("run", "") for s in mutate)
