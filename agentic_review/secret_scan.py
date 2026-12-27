"""Did any COMMIT on this pull request add a secret?

`gitleaks` answers, not the model. The model reads the final diff, and a key
added in one commit and deleted in the next is absent from it while still
sitting in history for anyone who can read the repository.

It runs BEFORE the agent, so a key found here is never sent to a model provider.

Nothing in the pull request can switch it off: the allowlist is read from the
BASE commit, inline `gitleaks:allow` comments are ignored, and the scan runs in
a bare repository, where a `.gitleaks.toml` or `.gitleaksignore` added by the
pull request is only another file being scanned.

Known gap: `git log -p` prints no diff for a merge commit, so a secret typed
into a conflict resolution, and nowhere else, is not seen.
"""
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile

from .config import GITLEAKS_CONFIG, SECRET_SCAN
from .errors import ReviewError

#: Every finding from here has this title, and `review.py` recognises an earlier
#: block of ours by it.
TITLE = "secret committed"

SCAN_TIMEOUT = 180

#: A GitHub Actions step gets a short PATH, without Homebrew's directory.
_EXTRA_PATH = "/opt/homebrew/bin:/usr/local/bin"

#: `.env`, `.env.prod`, `prod.env`. Not `.env.example` and friends, which exist
#: to be committed. By NAME, because a short or low-entropy value in one of these
#: matches no content rule.
_ENV_FILE = re.compile(r"(^|/)(\.env(\.[^/]+)?|[^/]+\.env)$", re.I)
_ENV_EXAMPLE = re.compile(r"\.(example|sample|template|dist)$", re.I)


def is_env_file(path):
    return bool(_ENV_FILE.search(path)) and not _ENV_EXAMPLE.search(path)


def _binary():
    return shutil.which("gitleaks", path=os.pathsep.join(
        [os.environ.get("PATH", ""), _EXTRA_PATH]))


def _git(into, *args, env=None):
    p = subprocess.run(["git", "-C", into, *args], capture_output=True,
                       text=True, errors="replace", timeout=SCAN_TIMEOUT, env=env)
    if p.returncode:
        raise ReviewError(f"secret scan: git {args[0]} failed: "
                          f"{(p.stderr or '').strip()[-300:]}")
    return p.stdout


def _env_files_added(git_dir, shas):
    """`(sha, path)` for each env file a commit ADDS. An edit to one that is
    already tracked is left alone: some repositories track one on purpose."""
    out = _git(git_dir, "log", "--no-walk=unsorted", "--no-renames",
               "--diff-filter=A", "--name-only", "-z", "--format=%x01%H", *shas)
    found = []
    for block in out.split("\x01")[1:]:
        sha, *paths = block.split("\0")
        found += [(sha.strip(), p) for p in (q.lstrip("\n") for q in paths)
                  if p and is_env_file(p)]
    return found


def _leaks(git_dir, shas, binary, config):
    """`(sha, path, line, rule)` per gitleaks hit. Never the value: gitleaks
    redacts it, and `Match` / `Secret` are not read even so."""
    # `GITLEAKS_CONFIG*` in the environment would outrank gitleaks' own defaults.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GITLEAKS_")}
    with tempfile.TemporaryDirectory() as tmp:
        report = pathlib.Path(tmp, "report.json")
        cmd = [binary, "git", git_dir, "--no-banner", "--no-color",
               "--log-level", "error", "--redact", "--ignore-gitleaks-allow",
               "--gitleaks-ignore-path", tmp,
               "--report-format", "json", "--report-path", str(report),
               # Not 1, which is also what gitleaks exits with on an error.
               "--exit-code", "42",
               "--log-opts", "--no-walk=unsorted " + " ".join(shas)]
        if config:
            path = pathlib.Path(tmp, "config.toml")
            path.write_text(config)
            cmd += ["--config", str(path)]
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                           timeout=SCAN_TIMEOUT, env=env)
        if p.returncode not in (0, 42):
            raise ReviewError(f"secret scan: gitleaks exited {p.returncode}: "
                              f"{(p.stderr or '').strip()[-300:]}")
        hits = json.loads(report.read_text() or "[]") or []
    if p.returncode == 42 and not hits:
        raise ReviewError("secret scan: gitleaks found something and reported nothing")
    return [(h["Commit"], h["File"], h["StartLine"], h["RuleID"]) for h in hits]


def _finding(where, what):
    return {
        "severity": "high", "file": "", "line": 0, "kind": "deterministic",
        "title": TITLE,
        "detail": (
            f"{what}: {where}. Deleting it in a later commit does not help: it "
            "stays in the branch's history. Replace the secret with a new one "
            "first, because this one has been pushed. Then rewrite the branch "
            "without it and force-push, which clears this finding. If it is not "
            "a secret, allow that exact value in the default branch's "
            "`.gitleaks.toml`; an allowlist added by this pull request is not "
            "read."),
    }


def _code(path):
    """A path as inline code. It comes from the pull request, so it may not close
    the span it is quoted in."""
    return "`" + re.sub(r"[`\r\n]", "?", path) + "`"


def scan(git_dir, shas, config=""):
    """Findings for secrets added by the commits `shas`, all in `git_dir`, a BARE
    repository that also holds each one's parents."""
    binary = _binary()
    if not binary:
        raise ReviewError("secret scan: gitleaks is not installed")
    if not shas:
        return []
    by_file = {}
    for sha, path, line, rule in _leaks(git_dir, shas, binary, config):
        by_file.setdefault((path, sha), []).append((line, rule))
    env_files = _env_files_added(git_dir, shas)
    out = []
    for sha, path in env_files:
        by_file.pop((path, sha), None)      # one finding per file, not per key
        out.append(_finding(f"{_code(path)} in commit `{sha[:7]}`",
                            "An environment file was committed"))
    for (path, sha), hits in by_file.items():
        lines = ", ".join(str(n) for n in sorted({n for n, _ in hits})[:5])
        rules = ", ".join(sorted({r for _, r in hits}))
        out.append(_finding(
            f"{_code(path)} line {lines} in commit `{sha[:7]}`",
            f"This looks like a secret ({rules})"))
    return out


def fetch(url, head, depth, env):
    """A bare clone of `head` with `depth` generations, in a context manager.

    DEPTH IS COMMITS + 1. Every commit's parent must be present: at a shallow
    boundary git shows a commit as adding the whole tree, and the scan would
    blame this pull request for everything already in the repository.
    """
    tmp = tempfile.TemporaryDirectory()
    try:
        _git(tmp.name, "init", "-q", "--bare")
        for attempt in (1, 2):
            try:
                _git(tmp.name, "fetch", "-q", "--no-tags", "--depth", str(depth),
                     url, head, env=env)
                break
            except (ReviewError, subprocess.TimeoutExpired):
                if attempt == 2:
                    raise
    except BaseException:
        tmp.cleanup()
        raise
    return tmp


def shared_config():
    """The operator's own allowlist (`REVIEW_GITLEAKS_CONFIG`), or empty.

    A path that is set and unreadable is an error: falling back to the defaults
    would bury the operator in the findings the file exists to allow.
    """
    if not GITLEAKS_CONFIG:
        return ""
    try:
        return pathlib.Path(GITLEAKS_CONFIG).expanduser().read_text()
    except OSError as e:
        raise ReviewError(f"secret scan: cannot read REVIEW_GITLEAKS_CONFIG "
                          f"({GITLEAKS_CONFIG}): {type(e).__name__}") from e


def enabled():
    """Off with `0`; on when asked for, or when gitleaks is there to run."""
    if SECRET_SCAN == "0":
        return False
    return SECRET_SCAN == "required" or bool(_binary())
