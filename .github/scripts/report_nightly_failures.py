# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open or update one GitHub issue per sample that fails the nightly Newton-main run.

Failing JUnit test cases from each platform (Linux, Windows) are grouped by
sample folder (examples/<category>/<sample>/) and labeled with the platform. Owners of the failing test files come from
CODEOWNERS; users are assigned and teams are mentioned. An open issue for the
same sample receives a comment instead of a duplicate issue. When every
platform produced results, open issues for samples that now pass are closed,
which also stops the remediation clock (see remediate_nightly_failures.py). Failures that
cannot be attributed to a test file (dependency resolution, timeouts, a
platform without results) are reported in a single infrastructure issue assigned to the
CODEOWNERS of the nightly workflow file.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

LABEL = "nightly-failure"
INFRA_KEY = "infrastructure"
# Unattributed failures go to whoever owns the nightly workflow.
INFRA_OWNER_PATH = ".github/workflows/newton-main.yml"
MAX_DETAIL_CHARS = 3000
MAX_TESTS_WITH_DETAIL = 5


def codeowners_rules(path: Path) -> list[tuple[re.Pattern[str], list[str]]]:
    rules = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        pattern, *owners = line.split()
        rules.append((_pattern_regex(pattern), owners))
    return rules


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    # Gitignore-style subset used by CODEOWNERS: leading or inner "/" anchors to
    # the root, "**" spans directories, "*" and "?" stay within one segment.
    anchored = "/" in pattern.rstrip("/")
    body = pattern.strip("/")
    regex = ""
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            regex += "(?:.*/)?"
            i += 3
        elif body.startswith("**", i):
            regex += ".*"
            i += 2
        elif body[i] == "*":
            regex += "[^/]*"
            i += 1
        elif body[i] == "?":
            regex += "[^/]"
            i += 1
        else:
            regex += re.escape(body[i])
            i += 1
    prefix = "" if anchored else "(?:.*/)?"
    return re.compile(f"^{prefix}{regex}(?:/.*)?$")


def owners_for(rules, path: str) -> list[str]:
    owners: list[str] = []
    for regex, rule_owners in rules:
        if regex.match(path):
            owners = rule_owners  # The last matching rule wins.
    return owners


def test_file(root: Path, dotted: str) -> str | None:
    """Map a pytest JUnit classname (or collection-error name) to a repo path."""
    parts = dotted.split("[", 1)[0].split(".")
    for end in range(len(parts), 0, -1):
        candidate = Path(*parts[:end]).with_suffix(".py")
        if (root / candidate).is_file():
            return candidate.as_posix()
    return None


def sample_key(path: str) -> str:
    """Group a test file by its sample folder, or by the file outside one."""
    parts = path.split("/")
    return "/".join(parts[:3]) if len(parts) > 3 and parts[0] == "examples" else path


def failing_tests(junit: Path, root: Path, platform: str | None = None) -> dict[str, list[tuple[str, str, str | None]]]:
    by_key: dict[str, list[tuple[str, str, str | None]]] = defaultdict(list)
    for case in ET.parse(junit).getroot().iter("testcase"):
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        if problem is None:
            continue
        classname = case.get("classname", "")
        name = case.get("name", "")
        # Collection errors have an empty classname and the module as the name.
        path = test_file(root, classname or name)
        test_id = f"{classname}::{name}" if classname else name
        if platform:
            test_id = f"[{platform}] {test_id}"
        detail = (problem.text or problem.get("message") or "").strip()
        by_key[sample_key(path) if path else INFRA_KEY].append((test_id, detail, path))
    return by_key


def newton_revision(environment: Path) -> str | None:
    if not environment.is_file():
        return None
    for line in environment.read_text(encoding="utf-8").splitlines():
        match = re.match(r"newton\s*@\s*git\+(https://github\.com/[^@\s]+?)(?:\.git)?@([0-9a-f]{7,40})", line)
        if match:
            return f"[`{match[2][:12]}`]({match[1]}/commit/{match[2]})"
    return None


def code_block(text: str) -> str:
    if len(text) > MAX_DETAIL_CHARS:
        text = "...\n" + text[-MAX_DETAIL_CHARS:]
    # A fence longer than any backtick run in the text keeps it literal, which
    # also stops "@name" strings in test output from notifying anyone.
    fence = "`" * max(3, max((len(run) for run in re.findall(r"`+", text)), default=0) + 1)
    return f"{fence}text\n{text}\n{fence}"


def report_body(key, tests, repo_url, run_url, revision, users, teams) -> str:
    lines = [f"The [nightly Newton-main run]({run_url}) failed."]
    if revision:
        lines.append(f"Newton revision: {revision}")
    lines.append("")
    owners = " ".join(f"@{login}" for login in users + teams)
    if key == INFRA_KEY:
        lines.append("The failure could not be attributed to a sample. Check the run log.  ")
        lines.append(f"Workflow owners (CODEOWNERS): {owners or '_none listed_'}")
    else:
        lines.append(
            f"Sample: [`{key}`]({repo_url}/tree/main/{key})  \nMaintainers (CODEOWNERS): {owners or '_none listed_'}"
        )
    if tests:
        lines += ["", f"### Failing tests ({len(tests)})", ""]
        lines += [f"- `{test_id}`" for test_id, _, _ in tests]
        for test_id, detail, _ in tests[:MAX_TESTS_WITH_DETAIL]:
            if detail:
                lines += [
                    "",
                    f"<details><summary><code>{test_id}</code></summary>",
                    "",
                    code_block(detail),
                    "",
                    "</details>",
                ]
    if key != INFRA_KEY:
        lines += [
            "",
            (
                "Newton main is ahead of the latest release, so this may be an upcoming API or behavior change. "
                f"See the remediation process in [CONTRIBUTING.md]({repo_url}/blob/main/CONTRIBUTING.md#remediation-process)."
            ),
        ]
    return "\n".join(lines)


class GitHub:
    def __init__(self, repo: str, token: str, dry_run: bool):
        self.base = f"https://api.github.com/repos/{repo}"
        self.token = token
        self.dry_run = dry_run

    def request(self, method: str, path: str, data=None):
        if self.dry_run and method != "GET":
            print(f"[dry-run] {method} {path}\n{json.dumps(data, indent=2)}\n")
            return {"number": 0, "assignees": []}
        request = urllib.request.Request(
            self.base + path,
            method=method,
            data=None if data is None else json.dumps(data).encode(),
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read() or "null")

    def ensure_label(self):
        try:
            self.request(
                "POST", "/labels", {"name": LABEL, "color": "d73a4a", "description": "Nightly Newton-main failure"}
            )
        except urllib.error.HTTPError as error:
            if error.code != 422:  # 422: the label already exists.
                raise

    def open_issues(self) -> list[dict]:
        issues, page = [], 1
        while True:
            batch = self.request("GET", f"/issues?state=open&labels={LABEL}&per_page=100&page={page}")
            issues += [issue for issue in batch if "pull_request" not in issue]
            if len(batch) < 100:
                return issues
            page += 1


def issue_key(issue: dict) -> str | None:
    match = re.search(r"<!-- nightly-failure-key: (.+?) -->", issue.get("body") or "")
    return match[1] if match else None


def close_resolved(github: GitHub, existing: list[dict], failures: dict, run_url: str) -> None:
    """Close open issues whose sample (or infrastructure) passed on every platform."""
    for issue in existing:
        key = issue_key(issue)
        if key is None or key in failures:
            continue
        github.request(
            "POST",
            f"/issues/{issue['number']}/comments",
            {"body": f"Resolved: the [nightly Newton-main run]({run_url}) passes on all platforms."},
        )
        github.request("PATCH", f"/issues/{issue['number']}", {"state": "closed", "state_reason": "completed"})
        print(f"Closed #{issue['number']} for {key}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--junit",
        action="append",
        required=True,
        metavar="[PLATFORM=]PATH",
        help="JUnit XML results, optionally labeled with their platform; repeat for each platform.",
    )
    parser.add_argument(
        "--environment",
        type=Path,
        action="append",
        default=[],
        help="Recorded `uv pip freeze` output; the first one naming a Newton Git revision is used.",
    )
    parser.add_argument("--codeowners", type=Path, default=Path(".github/CODEOWNERS"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--outcome",
        choices=("success", "failure"),
        default="failure",
        help="Result of the test job; a failure without failing tests is reported as infrastructure.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print issue writes instead of sending them.")
    args = parser.parse_args()

    repo = os.environ["GITHUB_REPOSITORY"]
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repo_url = f"{server}/{repo}"
    run_url = f"{repo_url}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '0')}"
    github = GitHub(repo, os.environ.get("GH_TOKEN", ""), args.dry_run)

    failures: dict[str, list[tuple[str, str, str | None]]] = defaultdict(list)
    for spec in args.junit:
        platform, _, path = spec.rpartition("=")
        junit = Path(path)
        if junit.is_file():
            for key, tests in failing_tests(junit, args.root, platform or None).items():
                failures[key] += tests
        else:
            print(f"::warning::{junit} not found; reporting an infrastructure failure")
            label = f"[{platform}] " if platform else ""
            failures[INFRA_KEY].append((f"{label}no test results (setup failed or timed out)", "", None))
    complete = INFRA_KEY not in failures
    if not failures and args.outcome == "failure":
        # The job failed but no test case did: setup, collection, or a timeout.
        failures = {INFRA_KEY: []}
        complete = False

    rules = codeowners_rules(args.codeowners) if args.codeowners.is_file() else []
    revision = next(filter(None, map(newton_revision, args.environment)), None)
    existing = github.open_issues() if not args.dry_run or os.environ.get("GH_TOKEN") else []
    if complete:
        close_resolved(github, existing, failures, run_url)
    if not failures:
        return 0
    github.ensure_label()

    for key, tests in sorted(failures.items()):
        paths = [INFRA_OWNER_PATH] if key == INFRA_KEY else [path for _, _, path in tests if path]
        owners = []
        for path in dict.fromkeys(paths):
            owners += [owner for owner in owners_for(rules, path) if owner not in owners]
        users = [owner[1:] for owner in owners if owner.startswith("@") and "/" not in owner]
        teams = [owner[1:] for owner in owners if owner.startswith("@") and "/" in owner]
        if not owners:
            print(f"::warning::No CODEOWNERS entry for {paths[0]}; the issue will be unassigned")
        body = report_body(key, tests, repo_url, run_url, revision, users, teams)
        marker = f"<!-- nightly-failure-key: {key} -->"

        issue = next((issue for issue in existing if marker in (issue.get("body") or "")), None)
        if issue:
            github.request("POST", f"/issues/{issue['number']}/comments", {"body": body})
            print(f"Commented on #{issue['number']} for {key}")
            continue

        title = (
            "Nightly Newton-main run failed outside the sample tests"
            if key == INFRA_KEY
            else f"Nightly Newton main: {key.rsplit('/', 1)[-1]} is failing"
        )
        issue = github.request("POST", "/issues", {"title": title, "body": f"{marker}\n{body}", "labels": [LABEL]})
        if users:
            # Assigning separately means an owner without repository access
            # is skipped instead of failing the issue creation.
            assigned = github.request("POST", f"/issues/{issue['number']}/assignees", {"assignees": users})
            missing = set(users) - {assignee["login"] for assignee in assigned.get("assignees", [])}
            if missing and not args.dry_run:
                print(f"::warning::Could not assign {', '.join(sorted(missing))} to #{issue['number']}")
        print(f"Opened #{issue['number']} for {key}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
