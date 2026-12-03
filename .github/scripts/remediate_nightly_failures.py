# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Enforce the remediation process in CONTRIBUTING.md for nightly-failure issues.

For each open sample issue (see report_nightly_failures.py), counted from the
day the issue was opened:

- after 7, 14, and 21 days, ping the maintainers once each;
- after 28 days, open a PR that removes the sample, its CODEOWNERS rule, and its
  card in the top-level README, and link it from the issue.

Issues labeled ``remediation-extended`` are skipped; maintainers add the label
to grant an extension and remove it to resume. Closing the issue (manually or
when the nightly run passes again) stops the process. Infrastructure issues are
not subject to removal.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import importlib.util
import os
import re
import sys
import urllib.error
from pathlib import Path

# Workflows that check a PR. Events caused by GITHUB_TOKEN do not start
# workflows, except workflow_dispatch, so they are dispatched on the PR branch.
# Their check runs land on the PR's head commit under the usual check names.
CI_WORKFLOWS = ("quality.yml", "tests.yml")
PING_DAYS = (7, 14, 21)
REMOVAL_DAYS = 28
EXTENSION_LABEL = "remediation-extended"
REMOVAL_LABEL = "sample-removal"
PING_MARKER = "<!-- remediation-ping: {days} -->"
REMOVAL_MARKER = "<!-- remediation-removal -->"


def _load_reporter():
    path = Path(__file__).with_name("report_nightly_failures.py")
    spec = importlib.util.spec_from_file_location("report_nightly_failures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reporter = _load_reporter()


def due_action(age_days: float, comments: str, labels: set[str]) -> tuple[str, int] | None:
    """Return ("ping", days) or ("remove", days) when an action is due, else None."""
    if EXTENSION_LABEL in labels or REMOVAL_MARKER in comments:
        return None
    if age_days >= REMOVAL_DAYS:
        return "remove", REMOVAL_DAYS
    due = [days for days in PING_DAYS if age_days >= days]
    # Only the latest due ping is sent, so a late run does not post several.
    if due and not any(PING_MARKER.format(days=days) in comments for days in PING_DAYS if days >= due[-1]):
        return "ping", due[-1]
    return None


def remove_card(readme: str, sample: str) -> str:
    """Blank table cells and drop other lines in the top-level README that reference the sample."""
    cell = re.compile(rf"<td\b[^>]*>(?:(?!</td>).)*?{re.escape(sample)}/(?:(?!</td>).)*?</td>", re.DOTALL)
    readme = cell.sub('<td width="33%"></td>', readme)
    return "".join(line for line in readme.splitlines(keepends=True) if f"{sample}/" not in line)


def remove_owner(codeowners: str, sample: str) -> str:
    pattern = f"/{sample}/"
    return "".join(
        line for line in codeowners.splitlines(keepends=True) if line.split("#", 1)[0].split()[:1] != [pattern]
    )


def ping_body(days: int, owners: list[str], created: datetime.datetime) -> str:
    removal = (created + datetime.timedelta(days=REMOVAL_DAYS)).date().isoformat()
    mention = " ".join(f"@{login}" for login in owners) or "Maintainers"
    return (
        f"{PING_MARKER.format(days=days)}\n"
        f"{mention}: this sample has failed against Newton main for {days} days. "
        f"If it is not fixed, a PR removing it from Newton Samples will be opened on {removal}. "
        f"To request an extension, reply here; a repository maintainer can add the `{EXTENSION_LABEL}` label."
    )


class Remediator:
    def __init__(self, github, repo_url: str, dry_run: bool):
        self.github = github
        self.repo_url = repo_url
        self.dry_run = dry_run

    def comments(self, number: int) -> str:
        texts, page = [], 1
        while True:
            batch = self.github.request("GET", f"/issues/{number}/comments?per_page=100&page={page}")
            texts += [comment.get("body") or "" for comment in batch]
            if len(batch) < 100:
                return "\n".join(texts)
            page += 1

    def file(self, path: str, ref: str) -> str:
        data = self.github.request("GET", f"/contents/{path}?ref={ref}")
        return base64.b64decode(data["content"]).decode("utf-8")

    def open_removal_pr(self, sample: str, issue: dict) -> str:
        branch = f"remediation/remove-{sample.rsplit('/', 1)[-1]}"
        main = self.github.request("GET", "/git/ref/heads/main")["object"]["sha"]
        tree = self.github.request("GET", f"/git/commits/{main}")["tree"]["sha"]
        listing = self.github.request("GET", f"/git/trees/{tree}?recursive=1")
        if listing.get("truncated"):
            raise RuntimeError("repository tree listing is truncated; remove the sample manually")
        deleted = [
            entry for entry in listing["tree"] if entry["type"] == "blob" and entry["path"].startswith(f"{sample}/")
        ]
        if not deleted:
            raise RuntimeError(f"{sample}/ no longer exists on main")
        changes = [{"path": entry["path"], "mode": entry["mode"], "type": "blob", "sha": None} for entry in deleted]
        for path, edit in (("README.md", remove_card), (".github/CODEOWNERS", remove_owner)):
            content = self.file(path, main)
            updated = edit(content, sample)
            if updated != content:
                changes.append({"path": path, "mode": "100644", "type": "blob", "content": updated})
        title = f"Remove {sample.rsplit('/', 1)[-1]} after {REMOVAL_DAYS} days of failing against Newton main"
        if self.dry_run:
            print(f"[dry-run] would push {branch}: delete {len(deleted)} files, update {len(changes) - len(deleted)}")
        new_tree = self.github.request("POST", "/git/trees", {"base_tree": tree, "tree": changes})
        commit = self.github.request(
            "POST",
            "/git/commits",
            {"message": f"{title}\n\nSee #{issue['number']}.", "tree": new_tree.get("sha"), "parents": [main]},
        )
        try:
            self.github.request("POST", "/git/refs", {"ref": f"refs/heads/{branch}", "sha": commit.get("sha")})
        except urllib.error.HTTPError as error:
            if error.code != 422:  # 422: the branch already exists; reuse its PR.
                raise
        owners = " ".join(f"@{assignee['login']}" for assignee in issue.get("assignees", []))
        body = (
            f"Closes #{issue['number']}.\n\n"
            f"`{sample}` has failed against Newton main for {REMOVAL_DAYS} days without remediation, so it is "
            f"removed per the [remediation process]({self.repo_url}/blob/main/CONTRIBUTING.md#remediation-process). "
            f"Maintainers: {owners or '_none assigned_'}.\n\n"
            "This PR deletes the sample folder, its CODEOWNERS rule, and its card in the top-level README. "
            "Before merging, run `python .github/scripts/check_examples.py` for remaining references and "
            "tidy the README table. CI was dispatched on this branch because PRs opened by GitHub Actions "
            "do not trigger it; after pushing a commit, rerun it from the Actions tab or via "
            f"`gh workflow run <workflow> --ref {branch}`."
        )
        try:
            pull = self.github.request("POST", "/pulls", {"title": title, "head": branch, "base": "main", "body": body})
        except urllib.error.HTTPError as error:
            if error.code != 422:  # 422: a PR for this branch already exists.
                raise
            pulls = self.github.request("GET", f"/pulls?state=open&head={self.github.base.split('/')[-2]}:{branch}")
            pull = pulls[0] if pulls else {"html_url": f"{self.repo_url}/tree/{branch}", "number": None}
        if pull.get("number"):
            try:
                self.github.request("POST", f"/issues/{pull['number']}/labels", {"labels": [REMOVAL_LABEL]})
            except urllib.error.HTTPError:
                pass  # Labels are a convenience.
        self.dispatch_ci(branch)
        return pull.get("html_url", "")

    def dispatch_ci(self, branch: str) -> None:
        for workflow in CI_WORKFLOWS:
            self.github.request("POST", f"/actions/workflows/{workflow}/dispatches", {"ref": branch})
            print(f"Dispatched {workflow} on {branch}")

    def run(self, now: datetime.datetime) -> int:
        failed = 0
        for issue in self.github.open_issues():
            key = reporter.issue_key(issue)
            if not key or key == reporter.INFRA_KEY:
                continue
            created = datetime.datetime.fromisoformat(issue["created_at"])
            age = (now - created).total_seconds() / 86400
            labels = {label["name"] for label in issue.get("labels", [])}
            action = due_action(age, self.comments(issue["number"]), labels)
            if action is None:
                continue
            kind, days = action
            owners = [assignee["login"] for assignee in issue.get("assignees", [])]
            try:
                if kind == "ping":
                    body = ping_body(days, owners, created)
                else:
                    url = self.open_removal_pr(key, issue)
                    body = (
                        f"{REMOVAL_MARKER}\nThis sample has failed for {REMOVAL_DAYS} days. "
                        f"Removal PR: {url}\nFixing the sample (or an extension) before it merges keeps the sample; "
                        "close the removal PR in that case."
                    )
                self.github.request("POST", f"/issues/{issue['number']}/comments", {"body": body})
                print(f"#{issue['number']} ({key}): {kind} at {days} days")
            except (urllib.error.HTTPError, RuntimeError) as error:
                print(f"::error::#{issue['number']} ({key}): {kind} failed: {error}")
                failed += 1
        return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Print writes instead of sending them.")
    args = parser.parse_args()
    repo = os.environ["GITHUB_REPOSITORY"]
    repo_url = f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{repo}"
    github = reporter.GitHub(repo, os.environ.get("GH_TOKEN", ""), args.dry_run)
    return Remediator(github, repo_url, args.dry_run).run(datetime.datetime.now(datetime.UTC))


if __name__ == "__main__":
    sys.exit(main())
