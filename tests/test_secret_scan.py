"""Real commits, the real gitleaks. The questions are which commits it reads and
what a pull request can do to silence it, and a stub would answer neither."""
import json
import os
import subprocess
import urllib.error

import pytest

from agentic_review import review, secret_scan, status
from agentic_review.errors import ReviewError

# Assembled, so this file does not itself contain something shaped like a key.
KEY = "ghp" + "_" + "k3VbN8xQ2mZr7TfLw9YdHc4JsPg6AuEe1RtX"

if not secret_scan._binary():
    if os.environ.get("CI"):
        pytest.fail("gitleaks is not installed, so nothing here was tested",
                    pytrace=False)
    pytest.skip("gitleaks is not installed", allow_module_level=True)


class Origin:
    """A repository with one base commit; `commit` adds to the pull request."""

    def __init__(self, path):
        self.path = path
        path.mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("config", "uploadpack.allowAnySHA1InWant", "true")
        self.shas = []
        self.base = self.write({"app.py": "x = 1\n"})
        self.shas = []

    def git(self, *a):
        return subprocess.run(
            ["git", "-C", str(self.path), "-c", "user.name=t", "-c",
             "user.email=t@example.com", "-c", "commit.gpgsign=false",
             "-c", "core.hooksPath=/dev/null", *a],
            check=True, capture_output=True, text=True).stdout.strip()

    def write(self, files, drop=()):
        for name, text in files.items():
            f = self.path / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)
        for name in drop:
            (self.path / name).unlink()
        self.git("add", "-A", "-f")
        self.git("commit", "-q", "-m", "c")
        self.shas.append(self.git("rev-parse", "HEAD"))
        return self.shas[-1]

    def scan(self, config=""):
        with secret_scan.fetch(f"file://{self.path}", self.shas[-1],
                               len(self.shas) + 1, dict(os.environ)) as d:
            return secret_scan.scan(d, self.shas, config)


@pytest.fixture
def origin(tmp_path):
    return Origin(tmp_path / "origin")


def test_a_key_is_found_and_never_printed(origin):
    sha = origin.write({"src/a.py": f'\ntoken = "{KEY}"\n'})
    [f] = origin.scan()
    assert f["severity"] == "high" and f["title"] == secret_scan.TITLE
    assert "`src/a.py` line 2" in f["detail"] and sha[:7] in f["detail"]
    assert KEY not in json.dumps(f)


def test_a_key_added_then_deleted_is_still_found(origin):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    origin.write({"a.py": "token = load()\n"})
    assert len(origin.scan()) == 1


def test_a_key_already_on_the_base_is_not_this_pull_requests(tmp_path):
    o = Origin(tmp_path / "o")
    o.write({"old.py": f'token = "{KEY}"\n'})
    o.shas = []
    o.write({"new.py": "y = 2\n"})
    o.write({"new.py": "y = 3\n"})
    assert o.scan() == []


def test_merging_the_base_in_does_not_blame_this_pull_request(tmp_path):
    o = Origin(tmp_path / "o")
    o.git("checkout", "-q", "-b", "pr")
    mine = [o.write({"new.py": "y = 2\n"})]
    o.git("checkout", "-q", "main")
    for n in range(4):
        o.write({"old.py": f'n = {n}\ntoken = "{KEY}"\n'})
    o.git("checkout", "-q", "pr")
    o.git("merge", "-q", "--no-edit", "main")
    mine.append(o.git("rev-parse", "HEAD"))
    o.shas = mine
    assert o.scan() == []


@pytest.mark.parametrize("excuse", [
    {".gitleaks.toml": "[extend]\nuseDefault = true\n[[allowlists]]\npaths = ['''.*''']\n"},
    {".gitleaksignore": "a.py:github-pat:1\n"},
])
def test_a_pull_request_cannot_allowlist_its_own_key(origin, excuse):
    origin.write({"a.py": f'token = "{KEY}"  # gitleaks:allow\n', **excuse})
    assert len(origin.scan()) == 1


def test_the_trusted_config_does_allow(origin):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    assert origin.scan("[extend]\nuseDefault = true\n[[allowlists]]\n"
                       f"regexes = ['''{KEY}''']\n") == []


def test_an_env_file_is_a_finding_whatever_is_in_it(origin):
    origin.write({"svc/.env.prod": "API_KEY=short\n"})
    [f] = origin.scan()
    assert "`svc/.env.prod`" in f["detail"] and "environment file" in f["detail"].lower()


def test_an_env_file_holding_keys_is_one_finding(origin):
    origin.write({".env": f"A={KEY}\nB={KEY[:-1]}Z\n"})
    assert len(origin.scan()) == 1


def test_editing_an_env_file_the_repository_tracks_is_fine(tmp_path):
    o = Origin(tmp_path / "o")
    o.write({".env": "VITE_URL=a\n"})
    o.shas = []
    o.write({".env": "VITE_URL=b\n"})
    assert o.scan() == []


@pytest.mark.parametrize("path,is_env", [
    (".env", True), (".env.prod", True), ("a/prod.env", True), ("a/.ENV", True),
    (".env.example", False), (".env.prod.sample", False), ("env.py", False),
    ("src/environment.ts", False), (".envrc.md", False),
])
def test_which_names_are_env_files(path, is_env):
    assert secret_scan.is_env_file(path) is is_env


def test_a_broken_config_is_an_error_not_a_clean_scan(origin):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    with pytest.raises(ReviewError):
        origin.scan("not [ toml")


def test_a_commit_that_is_missing_is_an_error_not_a_clean_scan(origin):
    origin.write({"a.py": "y = 2\n"})
    with secret_scan.fetch(f"file://{origin.path}", origin.shas[-1], 2,
                           dict(os.environ)) as d:
        with pytest.raises(ReviewError):
            secret_scan.scan(d, ["f" * 40])


# --- through main() ---------------------------------------------------------

BOT = "review-bot"


@pytest.fixture
def pull(origin, monkeypatch):
    """`main()` on a pull request whose git and gitleaks are real and whose
    GitHub is this dict."""
    state = {"reviews": [], "posted": [], "agent": 0, "base_config": None,
             "dismissed": []}
    real_fetch = secret_scan.fetch
    monkeypatch.setattr(secret_scan, "fetch", lambda url, *a: real_fetch(
        f"file://{origin.path}", *a))
    monkeypatch.setattr(review, "_git_env", lambda: dict(os.environ))
    monkeypatch.setattr(review, "_me", lambda: BOT)
    monkeypatch.setattr(review, "pr_diff", lambda *a: ("diff --git a/x b/x\n+one\n", [], []))
    monkeypatch.setattr(review, "_reviews", lambda *a: list(state["reviews"]))
    monkeypatch.setattr(review, "_someone_replied_since", lambda *a: False)
    monkeypatch.setattr(review, "commit_messages", lambda *a: [])
    monkeypatch.setattr(review.sys, "argv", ["x", "repo", "1"])

    def gh(path, method="GET", body=None, accept=""):
        if "/contents/" in path:
            assert path.endswith(f"?ref={origin.base}")
            if state["base_config"] is None:
                raise urllib.error.HTTPError(path, 404, "no", {}, None)
            return state["base_config"]
        if method == "PUT" and path.endswith("/dismissals"):
            rid = int(path.split("/")[-2])
            state["dismissed"].append(rid)
            state["reviews"][rid]["state"] = "DISMISSED"
            return "{}"
        if method == "POST" and path.endswith("/reviews"):
            state["posted"].append(body)
            state["reviews"].append({
                "id": len(state["reviews"]),
                "user": {"login": BOT}, "state": "CHANGES_REQUESTED",
                "commit_id": origin.shas[-1], "body": body["body"]})
            return "{}"
        return json.dumps({
            "state": "open", "title": "SCRUM-1: x", "body": "",
            "commits": len(origin.shas), "user": {"login": "dev"},
            "head": {"sha": origin.shas[-1]}, "base": {"sha": origin.base}})
    monkeypatch.setattr(review, "gh", gh)
    monkeypatch.setattr(review, "_paged",
                        lambda *a, **k: [{"sha": s} for s in origin.shas])

    class AgentAsked(Exception):
        pass

    def checkout(*a):
        state["agent"] += 1
        raise AgentAsked

    monkeypatch.setattr(review, "checkout", checkout)

    def run():
        try:
            review.main()
        except AgentAsked:
            pass
        return state
    state["run"] = run
    return state


def _agent_finds_nothing(monkeypatch):
    monkeypatch.setattr(review, "checkout", lambda *a: None)
    monkeypatch.setattr(review, "build_context", lambda *a: "")
    monkeypatch.setattr(review, "conversation", lambda *a: "")
    monkeypatch.setattr(review, "changed_since_last_review", lambda *a, **k: "")
    monkeypatch.setattr(review, "build_prompt", lambda *a, **k: ("", ""))
    monkeypatch.setattr(review, "review_findings", lambda *a: [])
    monkeypatch.setattr(review, "_look_again", lambda *a: [])
    monkeypatch.setattr(review, "_revise", lambda found, *a: (found, []))
    monkeypatch.setattr(review.checks, "run_all", lambda *a, **k: [])


def test_a_key_blocks_the_pr_and_the_model_is_never_asked(origin, pull):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    pull["run"]()
    [r] = pull["posted"]
    assert r["event"] == "REQUEST_CHANGES" and KEY not in r["body"]
    assert "not reviewed" in r["body"]
    assert pull["agent"] == 0


def test_a_clean_pr_goes_on_to_the_model(origin, pull):
    origin.write({"a.py": "y = 2\n"})
    pull["run"]()
    assert pull["posted"] == [] and pull["agent"] == 1


def test_a_key_already_on_the_base_does_not_block(origin, pull):
    """One generation short, and the first commit reads as adding every file."""
    origin.base = origin.write({"old.py": f'token = "{KEY}"\n'})
    origin.shas = []
    origin.write({"a.py": "y = 2\n"})
    pull["run"]()
    assert pull["posted"] == [] and pull["agent"] == 1


def test_the_scan_can_be_turned_off(origin, pull, monkeypatch):
    monkeypatch.setattr(secret_scan, "SECRET_SCAN", "0")
    origin.write({"a.py": f'token = "{KEY}"\n'})
    pull["run"]()
    assert pull["posted"] == [] and pull["agent"] == 1


def test_turning_the_scan_off_is_a_way_out_of_a_block(origin, pull, monkeypatch):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    pull["run"]()
    monkeypatch.setattr(secret_scan, "SECRET_SCAN", "0")
    monkeypatch.setattr(review, "SECRET_SCAN", "0")
    _agent_finds_nothing(monkeypatch)
    pull["run"]()
    assert pull["dismissed"] == [0]


def test_the_same_commit_is_not_blocked_twice(origin, pull):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    pull["run"]()
    pull["run"]()
    assert len(pull["posted"]) == 1


def test_a_rewritten_branch_is_reviewed_although_the_diff_is_the_same(origin, pull):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    origin.write({"a.py": "y = 2\n"})
    pull["run"]()
    assert pull["agent"] == 0
    origin.git("reset", "-q", "--hard", origin.base)
    origin.shas = []
    origin.write({"a.py": "y = 2\n"})
    pull["run"]()
    assert pull["agent"] == 1


ALLOW = ("[extend]\nuseDefault = true\n[[allowlists]]\n"
         f"regexes = ['''{KEY}''']\n")


def test_allowing_the_value_on_the_base_clears_it_at_the_same_commit(
        origin, pull, monkeypatch):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    pull["run"]()
    pull["base_config"] = ALLOW
    _agent_finds_nothing(monkeypatch)
    pull["run"]()
    assert len(pull["posted"]) == 2 and pull["dismissed"] == [0]


def test_a_review_that_dies_leaves_the_block_standing(origin, pull):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    pull["run"]()
    pull["base_config"] = ALLOW
    pull["run"]()                               # `checkout` raises
    assert pull["agent"] == 1 and pull["dismissed"] == []


def test_a_clean_branch_with_nothing_to_review_is_unblocked(origin, pull, monkeypatch):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    pull["run"]()
    pull["base_config"] = ALLOW
    monkeypatch.setattr(review, "pr_diff", lambda *a: ("", [], []))
    pull["run"]()
    assert len(pull["posted"]) == 1 and pull["dismissed"] == [0]


def test_a_clean_branch_whose_only_file_is_too_large_is_unblocked(
        origin, pull, monkeypatch):
    """The third exit. It posts a COMMENT, which clears nothing by itself."""
    origin.write({"a.py": f'token = "{KEY}"\n'})
    pull["run"]()
    pull["base_config"] = ALLOW
    monkeypatch.setattr(review, "pr_diff", lambda *a: ("", ["big.json"], []))
    pull["run"]()
    assert [p["event"] for p in pull["posted"]] == ["REQUEST_CHANGES", "COMMENT"]
    assert pull["dismissed"] == [0]


def test_a_dismissal_that_failed_is_tried_again(origin, pull, monkeypatch):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    pull["run"]()
    pull["base_config"] = ALLOW
    _agent_finds_nothing(monkeypatch)
    working = review.gh

    def refuses(path, *a, **k):
        if path.endswith("/dismissals"):
            raise OSError("down")
        return working(path, *a, **k)
    monkeypatch.setattr(review, "gh", refuses)
    pull["run"]()
    assert len(pull["posted"]) == 2 and pull["dismissed"] == []
    monkeypatch.setattr(review, "gh", working)
    pull["run"]()
    assert len(pull["posted"]) == 2 and pull["dismissed"] == [0]


def test_a_dry_run_dismisses_nothing(origin, pull, monkeypatch):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    pull["run"]()
    pull["base_config"] = ALLOW
    monkeypatch.setenv("DRY", "1")
    monkeypatch.setattr(review, "pr_diff", lambda *a: ("", [], []))
    pull["run"]()
    assert pull["dismissed"] == []


def test_a_block_says_when_not_every_commit_was_scanned(origin, pull, monkeypatch):
    origin.write({"a.py": f'token = "{KEY}"\n'})
    origin.write({"a.py": "y = 2\n"})
    monkeypatch.setattr(review, "_paged", lambda *a, **k: [{"sha": origin.shas[0]}])
    pull["run"]()
    assert "Only 1 of 2 commits were scanned" in pull["posted"][0]["body"]


def test_a_clean_scan_leaves_every_other_block_alone(origin, pull, monkeypatch):
    """A colleague's, and our own about the code."""
    origin.write({"a.py": "y = 2\n"})
    pull["reviews"] += [
        {"id": 0, "user": {"login": "human"}, "state": "CHANGES_REQUESTED",
         "commit_id": "0" * 40, "body": f"**{secret_scan.TITLE}**"},
        {"id": 1, "user": {"login": BOT}, "state": "CHANGES_REQUESTED",
         "commit_id": "0" * 40, "body": "**a bug** — `a.py:1`"}]
    _agent_finds_nothing(monkeypatch)
    pull["run"]()
    assert len(pull["posted"]) == 1 and pull["dismissed"] == []


@pytest.mark.parametrize("gone", [True, False])
def test_without_a_scan_a_block_stays(origin, pull, monkeypatch, gone):
    """Uninstalling gitleaks is not evidence that the secret was removed."""
    origin.write({"a.py": f'token = "{KEY}"\n'})
    pull["run"]()
    if gone:
        monkeypatch.setattr(secret_scan, "_binary", lambda: None)
    else:
        monkeypatch.setattr(secret_scan, "GITLEAKS_CONFIG", "/nonexistent.toml")
    with pytest.raises(ReviewError, match="REVIEW_SECRET_SCAN=0"):
        pull["run"]()
    assert pull["dismissed"] == [] and pull["agent"] == 0


@pytest.mark.parametrize("broken", [True, False])
def test_the_posted_review_says_when_the_scan_failed(origin, pull, monkeypatch, broken):
    origin.write({"a.py": "y = 2\n"})
    if broken:
        monkeypatch.setattr(secret_scan, "GITLEAKS_CONFIG", "/nonexistent.toml")
    _agent_finds_nothing(monkeypatch)
    pull["run"]()
    [r] = pull["posted"]
    assert ("NOT scanned for secrets" in r["body"]) is broken


def test_the_shared_config_applies_when_the_base_has_none(origin, pull, monkeypatch, tmp_path):
    cfg = tmp_path / "shared.toml"
    cfg.write_text(f"[extend]\nuseDefault = true\n[[allowlists]]\nregexes = ['''{KEY}''']\n")
    monkeypatch.setattr(secret_scan, "GITLEAKS_CONFIG", str(cfg))
    origin.write({"a.py": f'token = "{KEY}"\n'})
    pull["run"]()
    assert pull["posted"] == [] and pull["agent"] == 1


@pytest.mark.parametrize("mode", ["required", "auto"])
def test_a_scan_that_cannot_run(origin, pull, monkeypatch, mode):
    """`required` owes a scan, so it fails the review; `auto` says so and goes on."""
    origin.write({"a.py": "y = 2\n"})
    monkeypatch.setattr(review, "SECRET_SCAN", mode)
    monkeypatch.setattr(secret_scan, "SECRET_SCAN", mode)
    monkeypatch.setattr(secret_scan, "GITLEAKS_CONFIG", "/nonexistent.toml")
    if mode == "required":
        with pytest.raises(ReviewError, match="REVIEW_GITLEAKS_CONFIG"):
            pull["run"]()
        assert pull["agent"] == 0
    else:
        pull["run"]()
        assert pull["agent"] == 1


def test_required_without_gitleaks_fails_the_review(origin, pull, monkeypatch):
    origin.write({"a.py": "y = 2\n"})
    monkeypatch.setattr(review, "SECRET_SCAN", "required")
    monkeypatch.setattr(secret_scan, "SECRET_SCAN", "required")
    monkeypatch.setattr(secret_scan, "_binary", lambda: None)
    with pytest.raises(ReviewError, match="not installed"):
        pull["run"]()
