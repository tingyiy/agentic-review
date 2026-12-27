#!/usr/bin/env python3
"""AI code review, driven by the hermes agent so it can READ THE REPOSITORY.

WHY AN AGENT AND NOT ONE CALL. The questions actually worth asking of a diff —
does this duplicate something we already have, does it re-implement logic a
module beside it owns, does it break a pattern the rest of the codebase keeps —
are all statements about code the diff does not contain. A single call can only
answer them from context somebody pre-selected for it, which means it answers
them from a guess. Three earlier one-shot runs produced nothing but hypotheticals
about unseen code ("if the parser normalizes severity differently…"), which is
the honest output of a reviewer that cannot look.

Measured, on a real repository: asked which scripts call one particular
helper, the agent grepped the tree and answered correctly. That traversal is the
whole reason this exists.

PR-Agent was evaluated first and is a good tool — MIT, GitHub Action, LiteLLM —
but its free tier extends diff HUNKS with surrounding lines rather than exploring
the repo; the repository-wide similar-code retrieval is the paid tier. That is
the same architecture we already had, so it would not have bought the one thing
we needed.

REASONING IS OFF, and that is measured rather than inherited. deepseek's thinking
shares the completion budget, so max_tokens is a cliff and not a cap. On a real
30k-char diff:

    none / 6k     6.8s     771 out  ->  6 findings
    low  / 6k    41.4s    6000 out  ->  NOTHING (finish=length, billed in full)
    low  / 20k   31.1s    3985 out  ->  1 finding
    high / 32k  235.3s   32000 out  ->  NOTHING
    max  / 32k  192.5s   32000 out  ->  NOTHING

Higher effort cost up to 15x and returned less, or nothing at all. The agent LOOP
is where deliberation belongs here — each tool result is grounded evidence, which
is worth more than unbounded thinking about a diff it has not looked past.

Usage:  pr-review.py <repo> <pr-number>          # posts the review
        DRY=1 pr-review.py <repo> <pr-number>     # prints it instead
"""
import base64
import collections
import difflib
import hashlib
import json
from functools import lru_cache
import os
import pathlib
import re
import subprocess
import sys
import time
import tempfile
import urllib.error
import urllib.request

from . import agent
from . import checks
from . import context as ctx
from . import env
from . import github
from . import llm
from . import secret_scan
from . import status
from . import tracker
from .config import (AGENT_TIMEOUT, MAX_DIFF, MAX_FILE_DIFF, MAX_FINDINGS,
                     MAX_PASSES, ORG, PASS_DEADLINE, SECRET_SCAN)
from .errors import AgentFailed, PRClosed, ReviewError, Superseded


#: Generated files are volume without signal, and they dominate a diff by size.
#: Lockfile names, written ONCE. `SKIP` is built from this and `LOCKFILE`
#: matches it, so a format cannot be checkable without being skipped or the
#: reverse — which is what a comment claiming "these cannot drift" beside two
#: hand-written lists bought: three of seven formats were in neither (found by
#: this reviewer on the PR that added them).
_LOCK_NAMES = (r"package-lock\.json|yarn\.lock|poetry\.lock|uv\.lock"
               r"|bun\.lockb|pnpm-lock\.yaml|Cargo\.lock|Gemfile\.lock")

#: The skipped files a deterministic check still wants to read.
LOCKFILE = re.compile(r"(^|/)(" + _LOCK_NAMES + r")$")

SKIP = re.compile(
    r"(" + _LOCK_NAMES +
    r"|\.(png|jpe?g|gif|svg|ico|webp|woff2?|map|snap|pdf|zip|onnx|wasm)$"
    r"|/dist/|/\.output/|/node_modules/)")


def gh(path, method="GET", body=None, accept="application/vnd.github+json"):
    return github.request(path, method=method, body=body, accept=accept)


#: Paths the cap should spend itself on LAST. A test or a doc is worth
#: reviewing, but if only some of a PR fits, the source is where the defects
#: are — and a test file that fits while its subject does not produces a review
#: that assesses the proof and never sees the claim.
_LOW_PRIORITY = re.compile(
    r"(^|/)(tests?|spec|__tests__|e2e|docs?)(/|$)|\.(md|rst|txt|snap)$|"
    r"(^|/)CLAUDE\.md$", re.I)


class _Skipped(list):
    """The skipped paths, which still counts and formats as the number of them.

    `pr_diff`'s third value was an int, and three call sites — including the
    posted review's "N generated/binary files skipped" — read it as one. The
    paths are what a filter needs; the count is what the prose needs. This is
    both, so no caller had to change and none can silently get the wrong one.
    """

    def __index__(self):
        return len(self)

    def __format__(self, spec):
        return format(len(self), spec)

    def __eq__(self, other):
        if isinstance(other, int):
            return len(self) == other
        return list.__eq__(self, other)

    # NOT hashable, deliberately: it is a mutable list, and giving it a hash
    # while `__eq__` also matches an int would put `_Skipped([...])` and `2`
    # in a set as one key or two depending on the order they arrived.
    __hash__ = None


def pr_diff(repo, pr):
    """The reviewable part of the diff, and — by name — what was left out.

    Returns (diff, excluded, skipped): the diff for the FIRST review pass, the
    paths of files no pass had room for, and the count of generated files
    dropped on sight. `diff` is a `_Diff` — a string, so every caller that
    treats it as one still works — carrying `.overflow`, the diffs of the
    further passes, and `.full`, every file the PR touches.

    ONE GATE WAS THE WRONG SHAPE. `MAX_DIFF` used to be the budget for the
    whole pull request, so anything past it was dropped to a skeleton and
    named in a caveat. On caeli-marketing#240 the diff was 172,511 chars and
    `components/shop/product-pdp.tsx` alone was 69,366 — larger than the entire
    budget, so it could never fit at any packing order, and five files went
    unreviewed including both test files. That is ~43k tokens against a
    1M-token context: the budget is ours, not the model's.

    So `MAX_DIFF` is the budget for ONE review call now, and what does not fit
    goes into the next one. A file bigger than a whole budget becomes the first
    file of its own pass, which the "never split a file, and the first file
    always fits" rule below already handles. `MAX_PASSES` is what stops a
    monster PR; the skeleton is what is left for whatever it cuts.

    WHOLE FILES ONLY. The old cap cut the concatenated diff at a character
    count, so the last file that fit arrived as half a hunk and the files after
    it were simply absent — the model was told "the diff was truncated" and
    never which files that meant, so it could not go and read them. Measured on
    caeli-marketing#212: 10 of 25 files reached the model, and the caveat said
    nothing about the other fifteen.

    Tingyi's call, 2026-09-02: for a big PR, review what fits and SAY WHICH
    FILES WERE NOT REVIEWED in the posted comment, rather than growing the cap
    or summarising. A separate review can be launched for the rest; the goal is
    a fast, reliable reviewer for day-to-day changes, and a partial review that
    names its gaps is honest where a summarised one is a guess.

    Source files first, then tests and docs, so the cap is spent where the
    defects are. Order within each group is git's.
    """
    raw = gh(f"/repos/{ORG}/{repo}/pulls/{pr}", accept="application/vnd.github.v3.diff")
    files, skipped_paths, lock_blobs = [], [], {}
    for i, chunk in enumerate(raw.split("\ndiff --git ")):
        blob = chunk if i == 0 else "diff --git " + chunk
        if not blob.strip():
            continue
        header = blob.split("\n", 1)[0]
        m = re.search(r"^\+\+\+ b/(.+)$", blob, re.M)
        if not m:
            # A DELETION HAS NO `+++ b/` — it is `/dev/null`. Recording the
            # `diff --git a/x b/x` header as the path made a deletion large
            # enough to be excluded unrecoverable: nothing downstream could
            # match it against a real path, so it fell out of the since-list
            # and the touched-paths set (SCRUM-1265).
            m = re.search(r"^--- a/(.+)$", blob, re.M)
        path = m.group(1).strip() if m else header
        if SKIP.search(header):
            # THE PATH, not just a tally. A caller that knows only "3 files
            # were skipped" cannot tell that a changed `uv.lock` IS part of
            # this PR, and anything reasoning about which files the change
            # touches then treats it as untouched.
            skipped_paths.append(path)
            if LOCKFILE.search(path):
                lock_blobs[path] = blob
            continue
        files.append((path, blob))
    files.sort(key=lambda f: bool(_LOW_PRIORITY.search(f[0])))
    # TOO BIG FOR ANY PASS. "The first file always fits" stops a cap smaller
    # than one file from producing an empty review, and multi-pass turned that
    # into a promise that an over-budget file gets a pass of its own — so one
    # 2 MB file became a 2 MB prompt, the transcript hit its budget on turn
    # one, and the model answered in 32 characters with no tool calls
    # (infra#180). A file this size is data: it gets a skeleton, like every
    # other file the diff cannot show.
    oversized = [(p, b) for p, b in files if len(b) > MAX_FILE_DIFF]
    if oversized:
        print(f"  {len(oversized)} file(s) over {MAX_FILE_DIFF:,} chars — "
              f"skeleton, not a pass: {', '.join(p for p, _ in oversized)}",
              flush=True)
    files = [(p, b) for p, b in files if len(b) <= MAX_FILE_DIFF]
    passes, remaining = [], files
    while remaining and len(passes) < MAX_PASSES:
        kept, rest, used = [], [], 0
        for path, blob in remaining:
            # Never split a file; a half hunk is worse than a named omission.
            if used + len(blob) + 1 > MAX_DIFF and kept:
                rest.append((path, blob))
                continue
            kept.append(blob)
            used += len(blob) + 1
        passes.append("\n".join(kept))
        remaining = rest
    out = _Diff(passes[0] if passes else "")
    out.overflow = passes[1:]
    # EVERY FILE, for the questions that are about the pull request rather than
    # about one prompt: which paths it touches, and the fingerprint that decides
    # whether anything has changed since the last review. Hashing only what was
    # SHOWN meant a push confined to an over-budget file left the fingerprint
    # untouched and was skipped as "the base moved, this PR's own changes did
    # not" — a commit reviewed by nothing, again.
    # `full` KEEPS THE OVERSIZED FILE. It answers "what does this PR touch"
    # and feeds the fingerprint — dropping it there would make a push that
    # changes only that file invisible to the nothing-new guard, which is the
    # bug the fingerprint was widened to fix in the first place.
    out.full = "\n".join(blob for _, blob in files + oversized)
    out.oversized = [p for p, _ in oversized]
    out.lockfiles = lock_blobs
    return (out, [p for p, _ in remaining] + [p for p, _ in oversized],
            _Skipped(skipped_paths))


class _Diff(str):
    """The first pass's diff, carrying what the other passes hold.

    A STRING FIRST. Every existing caller — the fingerprint, `_diff_paths`, the
    length in the log line — treats this as text and must keep working, and a
    test that stubs `pr_diff` with a plain `str` must too. So the extra parts
    are attributes with safe defaults, read through `getattr` at the call site.
    """
    #: Diffs for the further review passes, in order. Empty for a PR that fits.
    overflow = ()
    #: Every file the PR touches, whichever pass shows it.
    full = ""
    #: The diffs of lockfiles this PR changes, keyed by path.
    #:
    #: A lockfile is SKIPPED for the model — burning a review budget on 40,000
    #: generated lines buys nothing — which made it the one part of a pull
    #: request no reviewer looks at, human or otherwise. A deterministic check
    #: can read it cheaply, so the blob is kept here rather than thrown away
    #: with the rest of the skipped text (SCRUM-1269).
    lockfiles = ()

    #: Of the excluded, the ones no pass could hold — over `MAX_FILE_DIFF`
    #: rather than merely past the pass budget. They need a different knob, so
    #: the caveat has to be able to tell them apart.
    oversized = ()

    def __new__(cls, value=""):
        out = super().__new__(cls, value)
        out.full = str(value)
        return out


#: git stderr that means THE NETWORK, not the repository. Used only to word the
#: error — the retry below fires either way, because a permanent fault fails the
#: same way twice and costs one cheap attempt to say so.
#: How long a single fetch may take before it counts as hung.
FETCH_TIMEOUT = 300

_TRANSIENT_GIT = (
    "could not resolve host", "couldn't connect to server", "failed to connect",
    "connection reset", "connection timed out", "operation timed out",
    "temporary failure in name resolution", "the remote end hung up",
    "rpc failed", "empty reply from server", "ssl", "tls",
)


def _fetch_head(into, sha, env, attempts=2):
    """Fetch the PR head, retrying once, and NAME what went wrong.

    This is the most network-dependent step in the run, and it was the only one
    that neither retried nor explained itself. Measured on slack-app#367,
    2026-08-29 01:07:36:

        fatal: unable to access 'https://github.com/<org>/<repo>.git/':
        Failed to connect to github.com port 443 after 405 ms: Couldn't connect
        to server

    One TCP connect failed on a box whose network was fine two seconds either
    side — the reviewer fetch succeeded at 01:07:33 and the diff at 01:07:35.
    That cost the whole review.

    AND THE ALERT NAMED THE WRONG THING. `subprocess.CalledProcessError` escaped
    raw, so the page read "pr-review crashed: CalledProcessError ... exit status
    128" — which reads like a bug in the reviewer. git's stderr, the one line
    that explained it, went to the run log and never reached the alert. Two
    wrong theories (a deleted SHA, then a force-push) were chased before anyone
    read it.

    So: capture stderr, retry once, and raise a ReviewError that carries the
    reason. Everything else here already retries a transient — the agent reply,
    the judge call, the canary run — this was the omission.
    """
    last = "exit before any attempt"
    for attempt in range(attempts):
        try:
            p = subprocess.run(
                ["git", "-C", into, "fetch", "-q", "--depth", "1", "origin", sha],
                capture_output=True, text=True, timeout=FETCH_TIMEOUT, env=env)
        except subprocess.TimeoutExpired:
            # A HANG is the transient this retry most exists for, and the one
            # the first version missed: `subprocess.run` RAISES on timeout
            # rather than returning a non-zero result, so a loop inspecting
            # `returncode` never saw it. Uncaught it escapes as a bare
            # TimeoutExpired into guard_main's generic handler and is announced
            # "pr-review crashed" — the misleading page this function was
            # written to remove, reached by the other door. `_run_agent`
            # already guards its own subprocess call this way; same rule, one
            # call over.
            last = f"operation timed out after {FETCH_TIMEOUT}s waiting for github.com"
        else:
            if p.returncode == 0:
                return
            tail = (p.stderr or p.stdout or "").strip().splitlines()
            last = tail[-1].strip() if tail else f"exit {p.returncode}"
        if attempt + 1 < attempts:
            print(f"  fetch of {sha[:7]} failed ({last[:110]}) — retrying once",
                  flush=True)
            time.sleep(3)
    reason = (" — github.com was unreachable from this runner, which is a "
              "network fault rather than anything about this PR"
              if any(f in last.lower() for f in _TRANSIENT_GIT) else "")
    raise ReviewError(f"could not fetch {sha[:7]} after {attempts} attempts"
                    f"{reason}: {last[:220]}")


def _git_env():
    """The environment for a git fetch as the bot. See `checkout` for why the
    token travels here and never in a URL."""
    token = github.token()
    auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return {
        **os.environ,
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
        "GIT_CONFIG_VALUE_0": f"Authorization: Basic {auth}",
        # A prompt would hang until the timeout; fail fast instead.
        "GIT_TERMINAL_PROMPT": "0",
    }


def checkout(repo, sha, into):
    """The PR's head, shallow. The agent needs the code AS PROPOSED — reviewing
    against main would have it 'find' the very changes under review.

    THE TOKEN NEVER TOUCHES THE URL. Embedding it (`https://x-access-token:{t}@…`)
    puts a write-scoped org credential in two places it must not be: the argv of
    `git remote add`, and then `<checkout>/.git/config`, verbatim, for as long as
    the review runs. That second one is the real problem — we hand THIS DIRECTORY
    to the agent and tell it to read whatever it needs, while the diff it is
    reasoning about is attacker-influenced content. A credential inside the
    thing being explored is a credential offered up.

    So authentication goes through `GIT_CONFIG_*`, which git reads from the
    environment: not in argv, and never written to the checkout. The remote is
    dropped afterwards regardless, so nothing about the fetch survives into the
    directory the agent sees.
    """
    env = _git_env()
    url = f"https://github.com/{ORG}/{repo}.git"
    subprocess.run(["git", "init", "-q", into], check=True, timeout=60)
    subprocess.run(["git", "-C", into, "remote", "add", "origin", url], check=True, timeout=60)
    try:
        _fetch_head(into, sha, env)
        subprocess.run(["git", "-C", into, "checkout", "-q", "FETCH_HEAD"],
                       check=True, timeout=120)
    finally:
        # Belt and braces: the extraheader lived only in the env, but a future
        # edit that reintroduces a credentialed URL should still not leave one
        # behind for the agent to read.
        subprocess.run(["git", "-C", into, "remote", "remove", "origin"],
                       check=False, timeout=60)


PROMPT = """You are reviewing a pull request in {repo}. You are IN a checkout of it
at {path} — read whatever you need. That is the point: the questions worth asking
cannot be answered from the diff alone.

THE CHANGE:
```diff
{diff}
```
{caveats}{context}
Review it. In priority order:

1. Correctness — logic errors, null/undefined, races, unhandled failure paths.
2. Security — injection, missing authz/ownership checks, secrets in code or logs,
   PII exposure.
3. Data integrity — money, rounding, migrations, anything writing state it cannot
   undo.
4. DUPLICATION AND REUSE — grep before you claim it. Does this add something the
   repo already has? Re-implement what a neighbouring module owns? NAME the
   existing thing and its path; a duplication finding without a path is a guess.
5. Consistency — the repository's own rules, quoted above, are AUTHORITATIVE.
   They record decisions that already have reasons. If the diff contradicts one,
   that is a finding and you should quote the rule. If the diff looks odd and a
   rule explains why, that is NOT a finding — say nothing.
   Intent counts here too: if a ticket is quoted above, a change that is correct
   and does not do what the ticket asked is a finding, and a more useful one
   than anything you will find in the code.
6. Tests — and check WHICH LAYER they exercise, not just that they exist.
   Three shapes, all real:
   - a behaviour change with no test at all;
   - a test that would pass with or without the fix (mutate the guard in your
     head: if the diff were reverted, would this test go red? if not, say so);
   - A TEST THAT CALLS BELOW THE CHANGE. If the diff changes what an ENTRY
     POINT accepts or forwards — a handler, a route, a message consumer, a
     published payload — a test that calls the inner helper directly proves the
     helper works and proves nothing about the contract that moved. Name the
     entry point that is untested and the regression that would slip through.
     This is the finding a diff-only reviewer makes and an exploring one
     forgets, because the test file it is reading looks thorough.

RULES:
- Point at code. Every finding needs a concrete failure: the input or state, and
  the wrong result. "Consider adding validation" is not a finding.
- VERIFY BEFORE YOU CLAIM. You can read the repo, so "if X is not defined" is not
  a finding — go and look. That was the failure mode of the reviewer this
  replaces.
- FOLLOW THE CALL; do not infer it from the name. Sibling functions often sound
  like one path and reach different services. Before asserting that code path A
  produces request B, read the body of the function that issues it.
- THE FIX IS A CLAIM TOO, and earns the same scrutiny as the defect. If your
  remedy names an existing helper, constant or pattern, OPEN IT and confirm it
  applies HERE — a guard written for a different surface is not the guard you
  want. If it moves a value between hosts, modules or branches, trace what else
  reads it. A wrong remedy is worse than none: it arrives with the authority of
  a correct diagnosis.
- SKETCH THE FIX IN AT MOST TWO LINES. Not the patch — the DIRECTION. "Re-read
  the doc inside the transaction, not before it", "guard with the same
  `_normalize` the sibling uses", "add the field to CompanyPayload so the
  provisioning path carries it". Name the helper, the field or the ordering.
  The author knows their codebase better than you do and will write the code
  faster from a direction than from a patch they have to check.
  WRITING IT OUT IN FULL IS WORSE, not better: a verbatim remedy costs the
  budget the next finding needs, cannot be applied in one click anyway (this is
  a fenced block, not a GitHub suggestion), and carries an authority it has not
  earned — this reviewer once proposed `generation_config` for a key the SDK
  calls `config`, confidently, and it read exactly like a correct fix.
  If you cannot see the direction, leave `fix` empty. "This is wrong, because
  X" is already a complete finding.
- SAY WHETHER YOU CHECKED IT. `fix_verified` is true only if you OPENED the
  helper, field or signature your sketch names and confirmed it at this head.
  Naming something from memory of how a library behaves is false.
- NAME WHAT CROSSES A WIRE. You have ONE repo. If this diff adds, removes or
  changes the MEANING of a field in an HTTP response or a message payload, list
  those field names in `wire_fields` — other repositories consume them and you
  cannot read those repositories, so the review cannot speak for them. Only
  fields whose contract actually moved; a renamed local variable is not one, and
  a padded list makes the caveat worthless. Empty is the normal answer.
- Severity describes the DEFECT, not your confidence. `high` means you can see it
  and it will bite. A doubt is at most `low`.
- No style, formatting or naming unless it changes behaviour. A linter owns those.
- No praise, no summary of the PR. The author wrote it.
- Finding nothing is a valid and useful result. An invented finding costs the
  next reader their trust in all of them.
{prior}
Reply with ONLY this JSON, no prose around it:
{{"wire_fields":["response_field_whose_contract_moved"],
"findings":[{{"file":"path","line":123,"severity":"high|medium|low",
"title":"one specific line","detail":"the concrete failure and why",
"fix":"at most two lines: the direction, naming the helper/field/ordering",
"fix_verified":true}}]}}"""


#: How much prior conversation the reviewer is shown. Generous on purpose: the
#: cost of forgetting is a reviewer that argues with its own earlier advice,
#: which is worse than any token bill and is what a 12-item cap actually bought.
#: What `build_prompt` lets the diff take, as ONE constant rather than the same
#: expression written twice. The transcript floor below is arithmetic on this
#: number, and `expand_hunks` is NOT bounded by it — its docstring says it
#: returns the ORIGINAL diff when expanding would breach the cap, and that diff
#: is bounded by `MAX_FILE_DIFF` (2 * MAX_DIFF), half again as large. `_capped`
#: is what actually holds the line, so the floor depends on `_capped`'s limit
#: and this constant being the same thing. Raised by the reviewer, whose point
#: was that a margin of 8,560 characters should not rest on two literals
#: agreeing.
#:
#: A FUNCTION, NOT A CONSTANT. Frozen at import it stopped tracking `MAX_DIFF`,
#: and `test_the_prompt_itself_is_capped` — which patches `MAX_DIFF` to prove
#: the cap sits at the CALL SITE rather than inside `expand_hunks` — went red.
#: That test is there because a single big file reaching the model whole is what
#: emptied the transcript on infra#180, and it caught this within the minute.
def shown_diff_cap():
    return int(MAX_DIFF * 1.6)

#: AND WHAT IT SPENDS OF THE AGENT'S TRANSCRIPT, because nothing read the two
#: together until the reviewer asked. `conversation()` lands in `{prior}`, so it
#: is in the user message of every pass and counts against
#: `agent.MAX_TRANSCRIPT_CHARS`, past which the loop is FORCED to answer — and
#: `agent.py` records what that costs: "round 4 answered in 77 characters after
#: reading every changed file".
#:
#:     instructions                                     5,440
#:     expanded diff, capped (MAX_DIFF * 1.6)          96,000
#:     conversation, at this ceiling                  250,000
#:     ------------------------------------------------------
#:     turn one, worst case                           351,440   59% of 600,000
#:     left for tool results                          248,560
#:
#: PER PASS, NOT PER REVIEW. `prior` is built once and handed to `build_prompt`
#: for every pass, so each of `MAX_PASSES` starts a fresh `agent.run` carrying
#: the same conversation — the floor above holds for each of them separately,
#: which is what matters, but the cost is paid that many times. `_look_again`
#: and `_revise` RESUME a pass rather than starting one, and `agent.resume`
#: deliberately allows `inherited + RESUME_HEADROOM`, past
#: `MAX_TRANSCRIPT_CHARS`: a forced pass is at the budget by construction, so a
#: resume sharing the absolute cap would be forced on turn 1 with zero tool
#: calls (measured on caeli-marketing#212). Enlarging the conversation enlarges
#: `inherited` and so that allowance too. That is the documented design, not a
#: leak — noted here because this paragraph is where someone will come looking.
#:
#: THAT FLOOR IS PROVABLY ENOUGH: `MAX_TURNS` is 40 and `MAX_TOOL_CHARS` is
#: 6,000, so the loop cannot generate more than 40 clipped tool results before
#: it stops of its own accord. NOT 240,000 CHARACTERS, THOUGH — `agent._truncate`
#: appends its "[... truncated: N more chars …]" note AFTER the cut, exactly the
#: shape fixed in `_capped_item` one function over and not carried across, so a
#: clipped result is `MAX_TOOL_CHARS` plus about 120. Forty of them is ~245,200
#: and the real margin is ~3,360, not the 8,560 this paragraph used to claim.
#: It still clears, and the test now computes the need with the marker included
#: rather than restating a number that was quietly optimistic. Raised by the
#: reviewer.
#:
#: The transcript budget is NOT raised to buy more room. Its own comment says
#: raising it "should be paid for by a measurement, not by the fact that the
#: model would allow it", and every turn re-sends the transcript, so a longer
#: one costs more than linearly across a loop.
CONVERSATION_BUDGET = int(env.get("REVIEW_CONVERSATION_BUDGET") or 250_000)

#: How much of ONE item is shown, by kind. These are a guard against a
#: pathological reply — the 62,451-character looping one is on record — and NOT
#: a budget. The budget is above, and it is the thing that should bind.
#:
#: IT DID NOT. When the 12-ITEM cap became a 120,000-CHARACTER budget, these
#: were left at the values that made sense while only twelve items got through,
#: and the constraint silently moved from "how many items" to "how much of each
#: item". MEASURED over 24 closed pull requests in four repositories, against
#: the old caps of 1,200 / 800 / 800 / 1,500:
#:
#:     kind        n   median    p90     max   truncated   of text SHOWN
#:     review     60     4,167  7,137  10,706         83%             27%
#:     comment    63     1,100  1,817   2,317         70%             64%
#:     commit     77       507  1,643   3,992         10%             89%
#:     inline     87       340    460     614          0%            100%
#:
#: INLINE WAS NEVER THE PROBLEM, and it is the one number here not chosen from
#: a breach. 87 inline replies across 185 pull requests in nine repositories:
#: the longest was 614 characters and the OLD 800 cap already showed all of
#: them. It is raised anyway, to 3,000, for the same reason as the rest — these
#: are a guard against a pathological item, not a budget, and 87 samples do not
#: prove the next one is short. That is headroom, not a measurement, and saying
#: so is the point of this paragraph. (Asked for by the reviewer on the PR that
#: set it: the guard test below could not fail for the one kind whose value had
#: nothing behind it.)
#:
#: The reviewer was shown 27% OF WHAT IT HAD ITSELF SAID. That is the mechanism
#: behind "it re-raises a point I already answered": not that it ignores the
#: reply, but that it reads four endpoints and then throws most of them away. On
#: caeli-marketing#391 all 21 author rebuttals were over the comment cap; the cut
#: on the one disputing a finding landed mid-sentence, just before the paragraph
#: naming the mechanism, and the point came back three more times.
#:
#: Set past p90 so the budget limits and these do not. A 3-5 round PR carries
#: ~27,000 characters and never reaches either number; a 19-round one carries
#: ~165,000 and fits. The cost lands only on long contested PRs, which is where
#: the failure was.
#:
#: BOTH NUMBERS MOVE TOGETHER OR NEITHER DOES. The budget fills newest-first, so
#: raising these alone would spend it on our own verbose reviews and push the
#: author's replies out — the exact opposite of the point.
#: READ FROM THE ENVIRONMENT, like `CONVERSATION_BUDGET` above and
#: `MAX_TRANSCRIPT_CHARS` in the agent — and READ AT IMPORT, like both of them,
#: so changing one needs a restart. That is the whole claim. An earlier version
#: of this comment said it let "an operator meeting a pathological item raise
#: the cap that was doing the cutting", which is not true of any of the three:
#: the run that met the item is already over. What it buys is that an adopter
#: tuning this reviewer can set every budget the same way, instead of finding
#: that the one doing the cutting is the one they have to fork the code to move.
#: THROUGH `env.get`, NOT `os.environ`, so `REVIEW_ENV_FILES` reaches them.
#: That file is how a self-hosted runner supplies everything else — an Actions
#: step inherits `LANG` and little else — and it was wired only to credentials.
#: An operator putting `REVIEW_ITEM_CAP_REVIEW=20000` in the env file their
#: runner already uses would have silently got 8,000. Raised by the reviewer.
#: `CONVERSATION_BUDGET` above goes the same way; `MAX_DIFF` and
#: `MAX_TRANSCRIPT_CHARS` still read `os.environ` directly and are left alone
#: here rather than half-migrated in a PR about the conversation.
#: REVIEW IS 13,000 BECAUSE 8,000 WAS SET FROM A POOLED p90, AND POOLING WAS
#: THE ORIGINAL MISTAKE HERE. 8,000 came from p90 = 7,137 over 24 pull requests
#: with four repositories' reviews in one bucket. Re-measured per repository
#: over 92 bot reviews:
#:
#:     repo          n   median    p90     max   shown@8k   shown@13k
#:     slack-app    60    4,293  9,765  14,277        91%         99%
#:     infra        32    2,665  5,075   6,800       100%        100%
#:
#: The pooled figure is dominated by short reviews on quiet pull requests, and
#: the cap only ever binds on the loud ones. On the pull request that prompted
#: this — 16 rounds, 121 findings, 7.6 per round on payment code — the median
#: review was 12,609 and FIFTEEN OF SIXTEEN were over 8,000: 69% of its own
#: prior text. At 13,000 that is 98%, and the conversation is 205,412 of the
#: 250,000 budget.
#:
#: 13,000 IS THE CEILING, NOT A PREFERENCE. `test_no_single_kind_can_monopolise
#: _the_budget` requires 19 x cap <= CONVERSATION_BUDGET, so the largest legal
#: value is 13,157; and the budget itself cannot rise to make room, because the
#: transcript floor caps it at 254,600 against today's 250,000. Wanting more
#: than this means moving `MAX_TRANSCRIPT_CHARS`, which its own comment says
#: must be paid for by a measurement.
#: NAMED SEPARATELY FROM THE RESOLVED CAPS, because the measurement that
#: justifies them is about these numbers and not about whatever an operator
#: exported. A test comparing the RESOLVED caps to the measured ones went red
#: on any box with `REVIEW_ITEM_CAP_REVIEW` set — a documented, supported
#: override — and told the reader to re-measure two pull requests that were
#: still correct.
ITEM_CAP_DEFAULTS = {"review": 13_000, "inline": 3_000,
                     "comment": 3_000, "commit": 4_000}

ITEM_CAPS = {kind: int(env.get(f"REVIEW_ITEM_CAP_{kind.upper()}") or default)
             for kind, default in ITEM_CAP_DEFAULTS.items()}


def _capped_item(body, cap):
    """Cut an over-long conversation item, and SAY SO where it was cut.

    A silent cut hands the model half a sentence as if it were a whole thought.
    These caps are now a guard against a pathological reply rather than a
    budget, so one firing is unusual and the model should know it happened —
    the same reason the block below says when the history itself is incomplete.
    Half a rebuttal read as a complete one is exactly how an answered point
    comes back.
    """
    if len(body) <= cap:
        return body
    # THE MARKER COUNTS AGAINST THE CAP. Appending it after the cut made
    # `ITEM_CAPS["review"] = 8_000` produce an 8,045-character item — honest in
    # the budget, which charges `len(text)`, but a constant that does not mean
    # what its name says. Room is reserved for it instead.
    #
    # Two passes, because the reserved room changes the remainder and the
    # remainder can gain a digit. It converges immediately; the loop is the
    # proof, not an expectation of many rounds.
    keep = cap
    for _ in range(4):
        marker = f"\n[… cut here: {len(body) - keep:,} more characters]"
        if keep + len(marker) <= cap:
            break
        keep = cap - len(marker)
        if keep <= 0:
            # A cap too small to hold the marker AND any text. Saying "cut" and
            # showing nothing of what was cut is worse than the silent cut this
            # marker exists to replace, so the body wins the space.
            return body[:cap]
    return body[:keep] + marker


def conversation(repo, pr):
    """Its own past reviews and the author's replies. Without this it re-raises
    an answered point on every push — and tells an author who explained why
    something is deliberate that they were not heard."""
    # FOUR endpoints, because GitHub splits a PR conversation across three and
    # the fourth is not a conversation endpoint at all.
    # `/issues/{n}/comments` is only the top-level thread; a reply typed under a
    # diff line — the DEFAULT way an author answers a specific finding, and the
    # place they answer THIS tool — is a review comment and lives in
    # `/pulls/{n}/comments`. Reading only the first two presents the most common
    # "this is deliberate, here is why" as though nothing had been said, and the
    # point gets re-raised on the next push: exactly the loop this exists to end.
    #
    # COMMIT MESSAGES ARE THE FOURTH, and on some PRs they are the ONLY one.
    # An author who cannot comment as the repo owner — an agent working on
    # somebody's behalf — answers a finding in the commit that responds to it.
    # Measured on caeli-marketing#182 and tests#291: every rebuttal across five
    # rounds ("this fix would zero the funnel, here is why", "declined, with
    # four measurements") lived in a commit message, and this function returned
    # an empty conversation on every round. The block below then told the model
    # not to repeat itself while showing it nothing it had already been told.
    items, cut_short, cut_read = [], False, 0
    for path, kind, cap in (
        # `per_page=100` ON ALL FOUR. Three of these were left at GitHub's
        # default of 30 because "they never exceed it" — but the default returns
        # the OLDEST 30, so the failure is silent and lands exactly on a
        # contested PR, where the rebuttal is comment 31.
        # PAGED, not merely `per_page=100`: these return OLDEST first, so on a
        # contested PR the rebuttal this block exists to show is on the LAST
        # page. Raising 30 to 100 moved that cliff rather than removing it.
        (f"/repos/{ORG}/{repo}/pulls/{pr}/reviews", "review", ITEM_CAPS["review"]),
        (f"/repos/{ORG}/{repo}/pulls/{pr}/comments", "inline", ITEM_CAPS["inline"]),
        (f"/repos/{ORG}/{repo}/issues/{pr}/comments", "comment", ITEM_CAPS["comment"]),
        (f"/repos/{ORG}/{repo}/pulls/{pr}/commits", "commit", ITEM_CAPS["commit"]),
    ):
        try:
            page = _paged(path)
            # THE NEWEST EXCHANGE IS WHAT IS MISSING when a walk truncates, and
            # this block's whole instruction is "you already said this". Told
            # that over an incomplete history, the model can be scolded for
            # repeating something it was never shown (SCRUM-1265).
            if getattr(page, "truncated", False):
                cut_short = True
            for c in page:
                if kind == "commit":
                    # A commit is shaped differently: the prose is under
                    # `commit.message`, and the author is the committer rather
                    # than a `user`. Its date must come from the commit too —
                    # `created_at` is absent, and defaulting to "" would sort
                    # every commit before every comment and scramble the order
                    # the block below depends on.
                    detail = c.get("commit") or {}
                    body = (detail.get("message") or "").strip()
                    who = ((detail.get("author") or {}).get("name")
                           or (c.get("author") or {}).get("login") or "?")
                    when = (detail.get("author") or {}).get("date") or ""
                    if body:
                        cut_read += len(body) > cap
                        items.append((when, f"[{who} — commit]\n{_capped_item(body, cap)}",
                                      len(body) > cap))
                    continue
                body = (c.get("body") or "").strip()
                if not body:
                    continue  # a bare APPROVE carries no argument
                who = (c.get("user") or {}).get("login", "?")
                where = f" on {c['path']}" if kind == "inline" and c.get("path") else ""
                tag = c.get("state", kind) if kind == "review" else kind
                # `submitted_at` FIRST: a review object carries that and never
                # `created_at`, so keying on `created_at` alone gave every
                # review the empty string. They then sorted as one undated
                # block ahead of everything dated — measured on infra#106, the
                # model was handed six reviews followed by seven commits
                # instead of the argument they actually form. That destroys the
                # adjacency this whole function exists for: a finding and the
                # commit answering it end up in different halves of the text.
                # The comment endpoints carry no `submitted_at`, so the chain
                # is safe for them.
                cut_read += len(body) > cap
                items.append((c.get("submitted_at") or c.get("created_at") or "",
                              f"[{who} — {tag}{where}]\n{_capped_item(body, cap)}",
                              len(body) > cap))
        except Exception as e:
            # One endpoint failing must not discard the other two — losing the
            # whole conversation is what makes the tool repeat itself.
            print(f"[pr-review] could not read {kind}s: {type(e).__name__}")
    # Chronological, then the most recent — an argument reads in order, and the
    # newest exchange is the one a re-review is answering.
    # A CHARACTER BUDGET, NOT AN ITEM COUNT — and it took a self-contradiction
    # to notice. caeli-marketing#212 had 54 conversation items (16 reviews, 6
    # inline, 16 comments, 16 commits) and this handed the model TWELVE. Round
    # 13 told the author to remove an install CTA that round 12 had told them to
    # widen; the words "Safari", "Firefox" and "same defect" from round 12's
    # advice were all outside the cut. The reviewer did not contradict itself
    # knowingly — it was never shown what it had said.
    #
    # Twelve items was ~12,000 characters against a model that holds 1,048,576
    # TOKENS. The scarce thing here is not context, it is coherence.
    #
    # Newest first while filling, because if anything must be dropped it is the
    # oldest — then re-sorted into order, because an argument reads forwards and
    # a finding must sit next to the commit that answered it.
    chosen, used = [], 0
    for stamp, text, was_cut in sorted(items, key=lambda x: x[0], reverse=True):
        if used + len(text) > CONVERSATION_BUDGET and chosen:
            break
        chosen.append((stamp, text, was_cut))
        used += len(text)
    dropped = len(items) - len(chosen)
    out = [text for _, text, _ in sorted(chosen, key=lambda x: x[0])]
    # TWO POPULATIONS, BECAUSE ONE NUMBER CANNOT CARRY BOTH FACTS, and trying
    # to make it took three review rounds going in a circle.
    #
    #   cut_read  — caps that FIRED, over everything read. The operator signal:
    #               a cap that did not take (`REVIEW_ITEM_CAP_REVIEWS`, plural)
    #               shows up here and nowhere else.
    #   cut_kept  — cuts in what the model is actually handed.
    #
    # Counting only the second went silent when the pathological item was old
    # enough for the budget to drop it — exactly the case the line exists to
    # catch. Counting only the first says "cut" about items nobody saw. Both are
    # printed, and the second only when it differs, so neither claim is made of
    # the other's population.
    # CARRIED, NOT INFERRED FROM THE TEXT. `sum("[… cut here:" in text ...)`
    # counted any item whose body merely QUOTES the marker — this repository's
    # own source does, and so does every PR that discusses this code, including
    # the one that introduced the line. A conversation in which nothing was cut
    # would then print "(M of them kept)" with M below N, corrupting the single
    # signal the clause exists to carry. `_capped_item`'s decision is recorded
    # where it is made.
    cut_kept = sum(was_cut for _, _, was_cut in chosen)
    # SAY WHEN A CAP BITES, not what the caps are set to. A cap firing is
    # unusual — every kind is set past its measured p90 — so one that fires is
    # either a genuinely pathological item or a cap that did not take. The
    # second is easy to produce: `ITEM_CAPS` builds its keys from a fixed tuple,
    # so `REVIEW_ITEM_CAP_REVIEWS` (plural — the endpoint is `/reviews`) is
    # accepted by `os.environ.get` and silently ignored, and on a self-hosted
    # runner the only feedback is a review that still cuts. Echoing the resolved
    # config would answer that too, but the effect is the thing worth a line:
    # it is also true when the cap is right and the item is enormous.
    #
    # AND WHEN THE PAGING FUSE BIT. That is the one incompleteness the caps
    # cannot explain — the newest items never arrived at all — and it is the
    # case this summary was silent for, because nothing was over a cap and
    # nothing was dropped. `_paged` prints its own line, but it names an
    # endpoint path rather than the conversation. Raised by the reviewer.
    if dropped or cut_read or cut_short:
        parts = [f"{len(chosen)} of {len(items)} items ({used:,} chars)"]
        if cut_read:
            # NOT "shown": this function returns a block that `main`
            # concatenates and interpolates two thousand lines away, so what
            # the model finally sees is not a claim `conversation()` can make.
            clause = f"{cut_read} item(s) over their cap and cut"
            if cut_kept != cut_read:
                clause += f" ({cut_kept} of them kept)"
            parts.append(clause)
        if dropped:
            parts.append(f"{dropped} older item(s) dropped")
        if cut_short:
            parts.append("history INCOMPLETE — a paging fuse bit, newest items missing")
        print("  conversation: " + "; ".join(parts), flush=True)
    if not out:
        # AN EMPTY HISTORY AND AN EMPTY-BUT-TRUNCATED ONE ARE NOT THE SAME.
        # Every surviving item can have an empty body (bare APPROVEs) while the
        # newest — the ones that did not fit — are the whole conversation. This
        # return ran BEFORE the incomplete-history branch, so exactly that case
        # showed the model nothing and read as a clean empty thread: the silent
        # truncation this change exists to end. Found by the reviewer on the PR
        # that added it.
        return ("\nSAID ON THIS PR SO FAR — this history is INCOMPLETE (its newest\n"
                "items did not fit) and nothing survived the cut, so treat the\n"
                "absence of a conversation here as unknown rather than as\n"
                "silence.\n") if cut_short else ""
    # THE INSTRUCTION SOFTENS WHEN THE HISTORY IS INCOMPLETE. "Do not repeat
    # yourself" over a conversation missing its newest items is an instruction
    # to be wrong in the direction of silence.
    #
    # WHICH END WENT MISSING IS THE WHOLE POINT, and the first version said
    # "its newest items did not fit" for both cases. They are opposite: the
    # budget above fills NEWEST-FIRST, so `dropped` means the OLDEST were cut
    # and the newest are present — telling the model otherwise invites it to
    # hedge about a rebuttal sitting in front of it. `cut_short` is the one
    # where the newest are gone. Found by the reviewer on this PR; the log line
    # already said "older item(s) dropped" and the prompt contradicted it.
    if cut_short:
        return ("\nSAID ON THIS PR SO FAR — this history is INCOMPLETE and it is the\n"
                "NEWEST items that did not fit, so treat it as context rather than\n"
                "as a full record: do not overrule the author, and where something\n"
                "here answers a point, it is answered. Commit messages count.\n\n"
                + "\n\n".join(out) + "\n")
    if dropped:
        return ("\nALREADY SAID ON THIS PR — the NEWEST exchanges, with the oldest\n"
                "dropped for length. Do not repeat yourself, and do not overrule the\n"
                "author. A reasoned rejection is a DECISION, not an open defect. If\n"
                "you still disagree, say so ONCE, acknowledge their reason, and say\n"
                "what it does not cover. Commit messages count.\n\n"
                + "\n\n".join(out) + "\n")
    return ("\nALREADY SAID ON THIS PR — do not repeat yourself, and do not overrule\n"
            "the author. A reasoned rejection is a DECISION, not an open defect. If\n"
            "you still disagree, say so ONCE, acknowledge their reason, and say what\n"
            "it does not cover. Commit messages count: an author who cannot comment\n"
            "here answers you there, and a fix declined WITH A REASON is answered.\n\n"
            + "\n\n".join(out) + "\n")


#: A fuse against a pathological thread, not a budget: 20 pages is 2,000 items.
MAX_PAGES = 20


class _Paged(list):
    """A paged list that knows whether it is the WHOLE list.

    The fuse stops at `MAX_PAGES`, and these endpoints are oldest-first — so a
    thread long enough to hit it returns the 2,000 OLDEST items and silently
    drops every newer one. That is the precise failure paging exists to fix,
    one threshold higher, and a caller that anchors on "the newest review"
    would anchor on a stale one and report already-reviewed files as new. So
    say it, and let each caller decide.
    """
    truncated = False


def _paged(path, page_cap=None, get=None):
    """Every item of a list endpoint, oldest first. Raises what `gh` raises.

    `per_page=100` IS A CEILING, NOT PAGINATION — the mistake this file has
    made twice. GitHub returns these lists OLDEST first, so the newest item,
    which is the one every caller here actually wants, is on the LAST page. A
    PR with 101 reviews fails exactly as one with 31 did before the ceiling was
    raised. A short page means the end.
    """
    # Resolved here, not in the signature: a default bound at import time
    # cannot be changed, and the fuse is the one thing a test has to move.
    page_cap = MAX_PAGES if page_cap is None else page_cap
    # `get` lets a module that imports `gh` by name (objection.py) page through
    # ITS binding — the one its tests stub — rather than this module's.
    get = gh if get is None else get
    sep = "&" if "?" in path else "?"
    out = _Paged()
    for page in range(1, page_cap + 1):
        items = json.loads(get(f"{path}{sep}per_page=100&page={page}"))
        if not isinstance(items, list):
            break
        out.extend(items)
        if len(items) < 100:
            return out
    # Fell out of the loop with a full last page: there is more, and what is
    # missing is the newest of it.
    out.truncated = True
    print(f"[pr-review] {path} stopped at the {page_cap}-page fuse — "
          f"the newest items are missing", flush=True)
    return out


def _reviews(repo, pr):
    """Every review on the PR. Never raises; unreadable is indistinguishable
    from none, and both callers treat the two the same way — one reviews, the
    other stays quiet."""
    try:
        return _paged(f"/repos/{ORG}/{repo}/pulls/{pr}/reviews")
    except Exception as e:  # noqa: BLE001 — unanswerable means "review it"
        print(f"[pr-review] could not read prior reviews ({type(e).__name__})")
        return []


#: The sha a past review says it READ, recovered from its own body.
#:
#: NOT `commit_id`: GitHub stamps that with the head at POST time, so a push
#: that lands mid-run re-attributes a review to code it never saw (measured on
#: slack-app#348). The body is the honest record — every review renders one of
#: these two forms — and `commit_id` is only the fallback for a review posted
#: before they existed.
_READ_AT = re.compile(r"(?:It read|read the change at) `([0-9a-f]{7,40})`")

#: Paths listed before the tail is summarised. Long enough for a normal round
#: of fixes, short enough that a rebase onto a moved base cannot flood the
#: prompt with the whole PR.
MAX_SINCE_PATHS = 40


def _read_sha(review):
    """The sha THIS review looked at: its body first, `commit_id` after.

    GitHub stamps `commit_id` with the head at POST time, so a push landing
    mid-run re-attributes a review to a commit it never read (slack-app#348).
    Every skip below that compares a review to the current head has to ask the
    body, or a commit that nothing has read is skipped as already reviewed —
    and that commit is exactly the one a mid-run push produced.
    """
    if not isinstance(review, dict):
        return ""
    found = _READ_AT.findall(review.get("body") or "")
    return found[-1] if found else (review.get("commit_id") or "")


def _reviewed_this_head(review, head_sha):
    """Did this review read the commit we are looking at? Abbreviations count
    — the body carries seven characters, the API forty."""
    sha = _read_sha(review)
    return bool(sha and (head_sha or "").startswith(sha))


def _last_review_read(mine):
    """The sha the most recent of our own reviews looked at, or "".

    THE LAST MATCH, not the first. The footer that carries this is the last
    line of the body, and everything above it is findings — a finding that
    quotes the phrase (this file now contains it) would otherwise anchor the
    comparison at whatever sha it quoted.
    """
    if not mine:
        return ""
    last = max(mine, key=lambda r: r.get("submitted_at") or "")
    return _read_sha(last)


#: GitHub's compare endpoint returns at most this many files, with no flag
#: saying it truncated. At the cap the list is no longer "the only parts that
#: moved", and a prompt that says it is points the reviewer AWAY from real new
#: work — so the wording changes instead of the list being trusted.
COMPARE_FILE_CAP = 300


def changed_since_last_review(repo, pr, head_sha, pr_paths, revs=None):
    """Which of this PR's files have moved since we last looked. Never raises.

    THE DIFF IS ALWAYS THE WHOLE PULL REQUEST. Round two is handed A, B, C and
    D with nothing saying that C and D arrived after round one — the model has
    to infer it from the order of the conversation block, and a truncated older
    review body takes even that away. So say it outright.

    It does not license skipping A and B: a later commit can break code that
    was fine when it was read, and the round still reviews everything. What it
    changes is where the attention goes first, and it stops the reviewer
    presenting an already-answered file as though it were new material.

    INTERSECTED WITH THE PR'S OWN PATHS. `compare` between two heads of the
    same branch also carries whatever arrived from the base when the author
    merged main — those files really did change in the tree, and they are
    nobody's new work. The PR diff is `merge-base(base, head)..head`, so they
    are absent from it, and intersecting removes exactly that noise.

    NOTHING HERE MAY RAISE. It is context, and `main` calls it inline: a shape
    surprise anywhere in the parsing — a null payload, a truthy non-object
    `user`, a `files` value that is not a list — would abort a whole review to
    save a line of prompt.
    """
    try:
        return _since_note(repo, pr, head_sha, pr_paths, revs)
    except Exception as e:  # noqa: BLE001 — context, never a reason to stop
        print(f"[pr-review] could not build the since-list "
              f"({type(e).__name__}: {e}) — reviewing without it")
        return ""


def _since_note(repo, pr, head_sha, pr_paths, revs=None):
    me = _me()
    revs = _reviews(repo, pr) if revs is None else revs
    mine = [r for r in (revs or [])
            if isinstance(r, dict)
            and (r.get("user") or {}).get("login") == me] if me else []
    # A TRUNCATED LIST HAS THE WRONG NEWEST. Anchoring on it would name files
    # as new that were reviewed long ago, which is worse than saying nothing.
    if getattr(revs, "truncated", False):
        print("[pr-review] the review list was truncated — no since-list, "
              "rather than one anchored on a stale review")
        return ""
    old = _last_review_read(mine)
    # A first review has no "since", and an abbreviated sha that prefixes the
    # head means the last review read this very commit.
    if not old or not isinstance(old, str) or (head_sha or "").startswith(old):
        return ""
    try:
        cmp_ = json.loads(gh(f"/repos/{ORG}/{repo}/compare/{old}...{head_sha}"))
    except Exception as e:  # noqa: BLE001 — a force-push makes `old` unreachable
        print(f"[pr-review] could not compare {old[:7]}..{(head_sha or '')[:7]} "
              f"({type(e).__name__}) — reviewing without a since-list")
        return ""
    files = (cmp_.get("files") if isinstance(cmp_, dict) else None) or []
    want = {os.path.normpath(p) for p in (pr_paths or []) if isinstance(p, str) and p}
    rows = []
    for f in files:
        if not isinstance(f, dict):
            continue
        name = f.get("filename") or ""
        if isinstance(name, str) and name and os.path.normpath(name) in want:
            rows.append((name, f.get("status") or "changed"))
    if not rows:
        return ""
    rows.sort()
    shown = ", ".join(f"`{n}` ({s})" for n, s in rows[:MAX_SINCE_PATHS])
    if len(rows) > MAX_SINCE_PATHS:
        shown += f", and {len(rows) - MAX_SINCE_PATHS} more"
    # AT THE CAP, THE LIST IS NOT THE WHOLE ANSWER and must not claim to be.
    partial = len(files) >= COMPARE_FILE_CAP
    lead = ("these are AT LEAST the parts of it that have moved since you\n"
            "last looked (GitHub stops listing at "
            f"{COMPARE_FILE_CAP} files, and this comparison hit that\nlimit): "
            if partial else
            "these are the only parts of it that have moved since you\n"
            "last looked: ")
    print(f"  since `{old[:7]}`: {len(rows)} of this PR's file(s) changed"
          + (" (compare list truncated)" if partial else ""), flush=True)
    # "ALREADY PRESENT", NOT "ALREADY REVIEWED": a partial review leaves files
    # unopened and says so in its own caveat, and claiming coverage here would
    # contradict that warning on the very next round.
    return ("\nNEW SINCE YOUR LAST REVIEW at `" + old[:7] + "` — the diff above is "
            "the WHOLE\npull request; " + lead + shown + ".\nEverything else was "
            "already present at that review. Read the new material\nfirst, then "
            "re-check what it could have broken — a later commit can break\ncode "
            "that was correct when you read it.\n")


def _capped(diff, limit):
    """The diff, truncated at a whole line, saying so where it stops.

    The last line of defence on prompt size. `expand_hunks` falls back to the
    un-expanded diff rather than truncating, and `pr_diff` keeps the first file
    of a pass at any size, so before this there was no point at all where the
    text handed to the model was bounded.
    """
    if len(diff) <= limit:
        return diff
    cut = diff[:limit].rsplit("\n", 1)[0]
    return (cut + f"\n[diff truncated here: {len(diff):,} chars, showing "
            f"{len(cut):,}. What is missing is the TAIL OF THIS DIFF — whole "
            f"files, or the rest of the last one — open anything you need with "
            f"read_file rather than assuming it is absent.]\n")


def build_prompt(repo, work, part, caveats="", context="", prior=""):
    """The reviewer's prompt, and the diff text it was built from.

    ONE PATH FOR EVERY CALLER, and that is the whole point of it existing.
    The eval harness formatted `PROMPT` itself, and drifted from `main` three
    times: it omitted `diff` (so the cross-reference section measured itself
    as absent), it called the pass and the revision directly and never the
    sequence between them (so an 18-run arm was a second baseline sample),
    and it never expanded hunks at all — so every number taken before
    2026-09-07 measured a reviewer prompted with bare hunks against a
    production one prompted with the code around them. Two of those were
    caught by review; the third was not caught for weeks. A shared path
    cannot drift.

    Returns `(prompt, shown)`. `shown` is what the model was given, which is
    what a pass that wants to reason about coverage must be handed — not the
    canonical diff.

    THE PROMPT GETS THE EXPANDED DIFF; everything else keeps the canonical
    one. `_diff_paths` and the `<!-- caeli-review diff:… -->` fingerprint both
    read the canonical diff, and the fingerprint decides whether anything has
    changed since the last review — expanding it would make every open PR look
    freshly changed.

    BELT AND BRACES on the size. `expand_hunks` returns the ORIGINAL diff when
    expanding would breach the cap — `max_chars` bounds the expansion, not the
    prompt — so nothing downstream of `pr_diff` was guarding what actually
    reaches the model.
    """
    cap = shown_diff_cap()
    shown = _capped(ctx.expand_hunks(part, work, max_chars=cap), cap)
    prompt = PROMPT.format(repo=repo, path=work, diff=shown, caveats=caveats,
                           context=context, prior=prior)
    return prompt, shown


def _other_passes_note(n, parts):
    """What the OTHER passes are holding, named for the pass that is running.

    A reviewer shown two of a change's eighteen files, with no word that the
    rest exist, reads the two as the whole change — and says things like "this
    helper has no caller" about a caller sitting in another pass. So each pass
    is told the paths the others carry, and that they are being reviewed
    separately rather than left out.
    """
    if len(parts) < 2:
        return ""
    mine = _diff_paths_with_deletions(parts[n])
    others = sorted(set(_diff_paths_with_deletions("\n".join(parts))) - mine)
    if not others:
        return ""
    # "SCHEDULED", not "will be reviewed". `PASS_DEADLINE` can cancel a later
    # pass, and a promise the run does not keep is one the model has already
    # shaped its findings around — it was told not to report those files as
    # missing. What is not reached is named in the caveat, so the reader is
    # told; the model should not have been told more than the clock can honour.
    return ("[This change is being reviewed in " + str(len(parts)) + " parts and "
            "this is part " + str(n + 1) + ". The other parts hold: "
            + ", ".join(f"`{p}`" for p in others[:40])
            + (f", and {len(others) - 40} more" if len(others) > 40 else "")
            + ". They are SCHEDULED for their own passes — they exist and they "
            "are part of this change, so do not report them as missing, and do "
            "not repeat a finding that belongs to one of them. You can still open "
            "any of them to check something this part depends on.]\n")


#: How alike two titles at one line have to be before the second is the first
#: one worded again rather than a second defect.
#:
#: MEASURED, not picked. Across 915 reviews this bot posted in eight repos
#: (3,134 findings), 410 pairs of findings landed on the same file AND the same
#: line. Reading every pair: at 0.60 and above they are one defect written
#: twice by two passes ("Tally still counts six UNSUPPORTED rows…" against "The
#: tally still counts six UNSUPPORTED rows…"), and below it they are different
#: points that happen to share a line — an `exit` that re-enters its own trap
#: and the alert that trap posts, both on `infra#317`'s line 33. 77 pairs
#: collapse here.
RESTATEMENT_RATIO = 0.60

#: A ratio means nothing on a short title: "missing test for foo" and "missing
#: test for bar" are 0.9 alike and are two findings. The shortest title among
#: the 77 measured restatements normalises to 38 characters, so this floor
#: costs none of them.
RESTATEMENT_MIN_CHARS = 30


def _finding_key(f):
    """What makes two findings EXACTLY the same one — file, line, and the
    HEADING THE READER SEES reduced to its letters and spaces. Near-misses are
    caught separately by `_is_restatement`, because two passes reaching one
    defect almost never word it identically: one writes "The tally", the other
    "Tally".

    `_finding_title`, not the raw field. `validate_findings` does not require a
    title and `render` falls back to the first sentence of `detail`, so two
    passes can reach one defect with one of them titling it and the other not
    — and keyed on the raw field, the second one's key is the empty string,
    which matches nothing and clears the length floor by failing it. The same
    blind spot cost `_demote_unread_claims` a finding it could never demote.
    """
    return (str(f.get("file") or "").strip().lower(),
            str(f.get("line") or ""),
            re.sub(r"[^a-z0-9]+", " ", _finding_title(f).lower()).strip())


def _is_restatement(a, b):
    """Whether two normalised titles at one place are one defect, worded twice.

    Only ever asked about findings that already share a file and a line, which
    is what makes a prose ratio safe to use at all.
    """
    if len(a) < RESTATEMENT_MIN_CHARS or len(b) < RESTATEMENT_MIN_CHARS:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= RESTATEMENT_RATIO


def _more_severe(a, b):
    """Of two wordings of one defect, the one that withholds more.

    KEEPING THE FIRST WOULD BE A DOWNGRADE, not a tie-break. Before this
    collapsed them both were posted, so the review already carried the higher
    severity and already took the verdict that goes with it; dropping the 🟡
    because a 🔵 pass reached the line first would quietly turn a review that
    withheld approval into one that granted it.
    """
    return b if RANK[normalize_severity(b.get("severity"))] < \
        RANK[normalize_severity(a.get("severity"))] else a


def _collapse_into(kept, more):
    """`kept`, with everything in `more` folded into it.

    THE ONE PLACE THE RULE LIVES. Two callers need it — the pass loop, folding
    every pass into one list, and the revision, folding its additions into the
    findings it kept — and they had separate keys before, which is how the
    weaker of the two came to miss a leading word.

    A restatement is never deleted, it is MERGED: the entry it matches keeps
    its position and takes the more severe of the two wordings. Deleting would
    be the downgrade `_more_severe` exists to prevent, and it is the revision
    path that makes that concrete — before the near-miss was caught at all,
    its addition was simply posted, so a 🟡 addition against a 🔵 finding
    carried the review's verdict.

    Returns (merged, new, restated): the folded list, the entries of `more`
    that were not already there, and how many were a re-wording rather than an
    exact repeat.
    """
    out = list(kept)
    seen, places = {}, collections.defaultdict(list)
    for i, f in enumerate(out):
        key = _finding_key(f)
        seen.setdefault(key, i)
        places[key[:2]].append((key[2], i))
    new, restated = [], 0
    for f in more:
        key = _finding_key(f)
        at = seen.get(key)
        if at is None:
            at = next((i for t, i in places[key[:2]]
                       if _is_restatement(key[2], t)), None)
            if at is not None:
                restated += 1
        if at is not None:
            out[at] = _more_severe(out[at], f)
            # THE KEPT WORDING IS NOW A MATCH TARGET TOO. A third pass can
            # restate the replacement without resembling what it replaced.
            places[key[:2]].append((key[2], at))
            continue
        seen[key] = len(out)
        places[key[:2]].append((key[2], len(out)))
        out.append(f)
        new.append(f)
    return out, new, restated


def _dedupe_findings(findings):
    """One entry per defect, earliest position wins, most severe wording wins.

    Passes share the repository and the conversation, so two of them can reach
    the same line — the second pass opening a file the first already reported
    on is the normal case, not an edge one. Posting it twice reads as two
    defects.

    Measured on caeli-marketing#625, which is why the match is no longer exact:
    of nine findings posted in one review, three were a second pass restating
    one of the other six in different words. The old key held the whole title,
    so a leading "The" was enough to post the same nit twice.
    """
    out, _, restated = _collapse_into([], findings)
    if len(out) < len(findings):
        print(f"  {len(findings) - len(out)} duplicate finding(s) across "
              f"passes ({restated} a restatement rather than a repeat)",
              flush=True)
    return out


REVIEWER_SYSTEM = """You are a senior engineer reviewing a colleague's pull
request. You are sitting IN a checkout of the repository and you have three
tools: read_file, grep and list_files. Use them.

The reason you have them is that the questions worth asking of a diff are all
questions about code the diff does not contain: does this duplicate something
the repo already has, does it re-implement what a neighbouring module owns, does
it break a pattern this codebase keeps, is the helper it calls shaped the way
this caller assumes. A reviewer who cannot look those up can only guess, and a
guess dressed as a finding costs the author more time than it saves.

So: before you assert anything about code outside the diff, OPEN IT. When you
have finished looking, answer with the JSON you were asked for and nothing
else."""


def commit_messages(repo, pr):
    """Every commit message on the PR. Never raises.

    Read for the deterministic checks rather than for the model: an
    agent-attributed commit that links no session is a fact about the messages,
    not a judgement about the code.
    """
    try:
        return [((c.get("commit") or {}).get("message") or "")
                for c in _paged(f"/repos/{ORG}/{repo}/pulls/{pr}/commits")]
    except Exception as e:  # noqa: BLE001 — context, never a reason to stop
        print(f"[pr-review] could not read commits: {type(e).__name__}: {e}")
        return []


def build_context(repo, pr, meta, work, changed, diff, excluded=()):
    """Everything the reviewer is TOLD, as opposed to what it can go and find.

    The order is deliberate and it is the order a human would read in: the
    rules, then what was asked for, then what it connects to, then the map. The
    diff comes before all of it in the prompt — the change is the subject, and
    context that arrives before the subject reads as the subject.

    Nothing here may raise. Every source is optional and every one of them can
    be down; a review with less context is worth having, and a review that did
    not happen because a tracker 500'd is not.
    """
    title, body = meta.get("title") or "", meta.get("body") or ""
    ticket_section = ""
    keys = tracker.ticket_ids(title, body)[:tracker.MAX_TICKETS]
    if keys:
        print(f"  tickets: {', '.join(keys)}"
              + ("" if tracker.available() else " (tracker not configured)"),
              flush=True)
    tickets = [tracker.fetch(k) for k in keys]
    ticket_section = tracker.render([t for t in tickets if t])

    # Ticket text is searched for PR links too: the other half of a paired
    # change is named in the ticket at least as often as in the PR body.
    ticket_text = "\n".join(
        (t.get("description") or "") + " " +
        " ".join(c["body"] for c in t.get("comments") or [])
        for t in tickets if t)
    # The PR body gets both forms; ticket prose gets URLs only. `#3` in a Jira
    # description is a heading or an ordinal, not a pull request.
    refs = ctx.linked_pr_refs(repo, github_texts=[body],
                              url_only_texts=[ticket_text])
    # Never fetch OURSELVES as context for ourselves — `#<n>` appears in a PR's
    # own body more often than you would think, and the result reads as though
    # the change had a mysterious duplicate.
    linked_section = ctx.linked_prs(refs, gh, skip={(repo, int(pr))})
    if refs:
        print(f"  linked PRs: "
              + ", ".join(f"{r}#{n}" for r, n in refs[:ctx.MAX_LINKED_PRS]),
              flush=True)
    ci_section = ctx.check_results(repo, meta["head"]["sha"], gh,
                                   fetch_log=github.job_log)
    if ci_section:
        print("  ci: " + ("pending" if "still running" in ci_section else "results")
              + " on the head commit", flush=True)
    # BEFORE the greps, not after: up to MAX_XREF_NAMES subprocesses run here,
    # each with its own timeout, and a silent four minutes reads as a hang.
    names = ctx.xref_names(diff)
    if names:
        print(f"  cross-refs: searching {min(len(names), ctx.MAX_XREF_NAMES)} "
              f"name(s) used by this change", flush=True)
    xref_section = ctx.cross_references(work, diff, changed,
                                        also_changed=excluded)
    if xref_section:
        # The row marker, not every bullet: the "list cut" line is a bullet too,
        # and counting it reported one name more than the section carries.
        print(f"  cross-refs: {xref_section.count('` also in:')} name(s) also "
              "used outside the diff", flush=True)
    return (ctx.build(work, changed, ticket_section, linked_section, xref_section)
            + ci_section)


def run_agent(prompt, cwd, timeout=None):
    """The review agent: our own tool loop, not a subprocess.

    This used to shell out to `hermes -p cron -z <prompt>`, and the reason it no
    longer does is recorded in `cron/docs/native-reviewer-plan.md`. The short
    version: `-z` writes only the final answer, emits nothing on stderr and logs
    no tool calls, so when four reviews died at exactly the 901s cap on
    2026-09-01 there was nothing to read — while healthy runs on the same branch
    finished in 147-259s with nothing in between. A loop we own prints the turn
    it is on, so the same failure now names itself.
    """
    started = time.monotonic()
    try:
        return _run_agent(prompt, cwd, timeout or AGENT_TIMEOUT,
                          repo=_CURRENT["repo"], pr=_CURRENT["pr"])
    finally:
        print(f"  agent finished in {time.monotonic() - started:.0f}s", flush=True)


#: Set once in `main` so `_run_agent` can ask about its own PR without every
#: caller threading it through. A module global rather than a parameter because
#: `run_agent` is monkeypatched in the A/B harnesses, and adding required
#: arguments to it has broken those twice.
_CURRENT = {"repo": "", "pr": "", "wire_fields": [], "stats": {}}


#: The CALLER's filename. This is the identity that matters, and it is not the
#: obvious one: the reusable workflow (`pr-review.yml`, name "AI PR review")
#: gets NO run entry of its own. Only the caller appears, and it appears under
#: the reviewed repo. Verified against the live API rather than reasoned about —
#: every run of ours comes back as:
#:
#:     name=PR review  path=.github/workflows/pr-review-caller.yml
#:
#: Matched on PATH first because `name:` is cosmetic and one repo editing it
#: would silently stop that repo's supersession from being recognised. The name
#: is kept as a fallback for the same reason in reverse — a rename of the FILE
#: is the more deliberate act and more likely to come with a fix.
CALLER_PATH = ".github/workflows/pr-review-caller.yml"
CALLER_NAME = "PR review"


def _is_our_workflow(run):
    """Is this run OUR reviewer, rather than some other workflow on the repo?"""
    return (run.get("path") == CALLER_PATH) or (run.get("name") == CALLER_NAME)


#: How often to ask whether the PR is still there, while the agent runs.
#: Long enough to be free against a multi-minute review, short enough that a
#: merge does not buy many more minutes of a runner nobody is waiting on.
PR_STATE_POLL = 60


def _pr_is_gone(repo, pr):
    """"merged"/"closed" if there is no longer a PR to review, else None.

    UNANSWERABLE MEANS CARRY ON. A 5xx or an expired token must not abort a
    review in progress — the failure this predicate prevents is wasted work,
    and killing a good review to avoid wasted work is a worse trade than the
    waste. Same direction as every other guard in this file.
    """
    if not repo or not pr:
        return None
    try:
        m = json.loads(gh(f"/repos/{ORG}/{repo}/pulls/{pr}"))
    except Exception as e:  # noqa: BLE001
        print(f"[pr-review] could not check PR state ({type(e).__name__}) "
              "— continuing the review")
        return None
    if m.get("merged"):
        return "merged"
    if m.get("state") and m["state"] != "open":
        return m["state"]
    return None


def _superseding_run_exists(repo, pr):
    """Is a NEWER run of this workflow already queued or running for this PR?

    This is what separates "we were superseded" from "we were killed". Both
    arrive as -9. Only the first has someone else finishing the job.

    FAILS TOWARD ALERTING. If the question cannot be answered — no run id in the
    environment, the API refuses, anything unexpected — the answer is no, and the
    caller pages. Silence is the outcome this whole path exists to prevent, so an
    unknown must never buy it.
    """
    if not repo or not pr:
        return False
    run_id = os.environ.get("GITHUB_RUN_ID")
    if not run_id or not run_id.isdigit():
        return False
    # A WILL-SKIP RUN IS NOT A SUCCESSOR.
    #
    # The route this used to describe is GONE. The group now carries the draft
    # clause, so a draft successor — `synchronize` or `review_requested` — gets
    # its own `run_id` group and cannot cancel an in-flight review at all. The
    # paragraph that stood here said the opposite ("0 mentions of draft in the
    # group"), which stopped being true the moment that clause landed.
    #
    # The guard stays, for the case the group cannot cover: our job is killed by
    # something that is NOT a superseding run — a manual cancel, an OOM, the
    # job-timeout ceiling — while the PR happens to be a draft. Treating that as
    # superseded would buy exactly the silence this predicate exists to prevent,
    # so it keeps failing toward the alert. It is now a backstop rather than the
    # front line, and that is the honest description of it.
    try:
        if bool(json.loads(gh(f"/repos/{ORG}/{repo}/pulls/{pr}")).get("draft")):
            print("[pr-review] PR is a draft, so any successor will skip the "
                  "job — not treating this as superseded")
            return False
    except Exception as e:  # noqa: BLE001 — unanswerable means "no successor"
        print(f"[pr-review] could not check draft state: {type(e).__name__}")
        return False
    try:
        runs = json.loads(gh(
            f"/repos/{ORG}/{repo}/actions/runs"
            f"?event=pull_request&per_page=40"))["workflow_runs"]
    except Exception as e:  # noqa: BLE001 — an unanswerable question is a "no"
        print(f"[pr-review] could not check for a superseding run: "
              f"{type(e).__name__}")
        return False
    mine = int(run_id)
    for r in runs:
        if r.get("id", 0) <= mine:
            continue                       # same run, or older
        if not _is_our_workflow(r):
            continue                       # a different workflow is not our successor
        if r.get("status") not in ("queued", "in_progress"):
            continue                       # finished ones cannot post for us
        if str(pr) not in [str(x.get("number")) for x in (r.get("pull_requests") or [])]:
            continue                       # a newer run on a DIFFERENT PR is irrelevant
        return True
    return False


def _run_agent(prompt, cwd, timeout=AGENT_TIMEOUT, repo="", pr=""):
    # The PR-merged check runs BETWEEN TURNS. Under hermes it had to be a poll
    # against a subprocess that was then killed, because `subprocess.run` blocks
    # until the timeout — a PR merged two minutes into a twelve-minute review
    # held the single self-hosted runner for the other ten and then posted onto
    # a merged PR. Owning the loop makes that a function call.
    # `None`, not 0.0: `time.monotonic()` counts from an arbitrary origin —
    # boot, in practice — so on a box up for less than PR_STATE_POLL the first
    # probe never fired. Found by the first CI run of this suite (SCRUM-1230):
    # green on Mini, up for hours; red on a fresh GitHub runner.
    last = {"at": None}

    def between_turns(turn):
        if not repo or not pr:
            return
        now = time.monotonic()
        if last["at"] is not None and now - last["at"] < PR_STATE_POLL:
            return
        last["at"] = now
        gone = _pr_is_gone(repo, pr)
        if gone:
            raise PRClosed(f"the PR was {gone} while the review ran")

    stats = {}
    try:
        text, _transcript = agent.run(
            REVIEWER_SYSTEM, prompt, cwd, deadline=timeout,
            on_turn=between_turns, stats=stats,
            answer_schema=ANSWER_SCHEMA, schema_reask=False)
        # HOW MUCH LOOKING HAPPENED, kept where the verdict is decided. The
        # confirmation pass approves on the model's own account of what it
        # checked, and that account is worth exactly as much as the tool calls
        # behind it.
        # ACCUMULATE the opened paths, replace everything else. `stats` is
        # per-pass and the last pass wins, which is right for turn counts and
        # wrong for this: a file read during the first pass or the revision
        # would be reported as never opened because a later pass overwrote the
        # record of it.
        _CURRENT["stats"] = dict(stats)
        _merge_opened(stats)
        # STICKY across passes, like the opened set: a shortened answer in
        # pass one is still a shortened review after pass two overwrites
        # `stats`.
        if stats.get("shortened"):
            _CURRENT["answer_shortened"] = True
        return text.strip()
    except agent.Timeout as e:
        _print_transcript(e.transcript)
        # A cancelled run is not a broken one. Under hermes this was inferred
        # from a signal; here the loop simply runs out of clock while GitHub is
        # already starting the review that supersedes us.
        if _superseding_run_exists(repo, pr):
            raise Superseded(str(e)) from e
        raise AgentFailed(str(e)) from e
    except agent.AgentError as e:
        _print_transcript(e.transcript)
        raise AgentFailed(str(e)) from e


def _print_transcript(transcript):
    """Put the turn log on the run page when the loop fails.

    The point of the rewrite. A failure that says only "timed out after 900s" is
    the state this replaced; a failure that says which turn, which tool and
    which arguments is a diagnosis. Best-effort — never let logging a failure
    become a second failure.
    """
    try:
        if not transcript:
            return
        print("  --- agent transcript ---", flush=True)
        for line in transcript[-60:]:
            print(f"  {line}", flush=True)
        print("  --- end transcript ---", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"  (could not print transcript: {type(e).__name__}: {e})")


def parse_findings(reply):
    """The agent's reply as a dict, tolerating how an AGENT actually answers.

    `llm.parse_json_reply` is built for a json_mode completion, where the
    whole body is the object. An agent narrates: it reported what it had read
    before the JSON ("I've read the checkout. Key verification: …"), and its
    prose contained braces and quotes, so a whole-body parse died on a delimiter
    error 489 chars in — with a perfectly good object sitting at the end.

    So take the LAST object in the reply that actually answers. Last, not first,
    because the narration quotes fragments of the schema on the way past; the
    answer is what it finished with.

    THE SCAN USES THE REAL DECODER, not brace counting. Counting `{` and `}` to
    find a balanced span cannot tell a brace in CODE from a brace in a STRING,
    and this reviewer's whole job is quoting code back at you — the reply that
    broke it was a review of a workflow file, discussing `${{ … }}` expressions
    and a `concurrency.group` key. One unbalanced brace inside a quoted snippet
    and the span is wrong; the parse then fails on a reply that is perfectly
    valid JSON, and a completed review is thrown away.

    `json.JSONDecoder.raw_decode` already knows where strings end, because it is
    the parser. Trying it at each `{` costs a few hundred cheap failures on a
    30k reply and removes the entire class of bug.
    """
    try:
        return llm.parse_json_reply(reply)
    except ReviewError:
        pass
    decoder = json.JSONDecoder()
    answer = fallback = None
    # The FIRST failure at the reply's first `{` — i.e. the outermost object,
    # which is the one that was supposed to parse. Keeping it makes the error
    # say WHERE the JSON broke instead of only that it did, and that message is
    # what the retry hands back to the model.
    outer_err = None
    i, n = 0, len(reply)
    while i < n:
        if reply[i] != "{":
            i += 1
            continue
        try:
            obj, end = decoder.raw_decode(reply, i)
        except ValueError as e:
            if outer_err is None:
                outer_err = e
            i += 1
            continue  # a brace in prose, or the start of something malformed
        # SKIP PAST what was just consumed, so only TOP-LEVEL objects are
        # candidates. Without this the scan walks back into the object it just
        # decoded, and a NESTED dict that happens to carry a `findings` key wins
        # the slot by being later — turning a real review into an empty one:
        #
        #   {"findings": [{… "meta": {"findings": []}}]}   -> APPROVE
        #
        # A silent approval on a review that did find something is the worst
        # outcome this module has, so nesting has to be excluded structurally
        # rather than hoped against.
        i = end
        if not isinstance(obj, dict):
            continue
        fallback = obj
        if "findings" in obj:
            answer = obj  # a later top-level one supersedes a quoted example
    if answer is not None:
        return answer
    if fallback is not None and outer_err is None:
        # The top-level object decoded FINE and simply is not an answer — `{}`,
        # `{"checked": [...]}`, the model's defeat-shrug. Hand it to
        # validate_findings, which declines naming what came back instead.
        return fallback
    if fallback is not None:
        # A DIFFERENT CASE, and it used to take the branch above. The outermost
        # object did NOT decode; `fallback` is a fragment scavenged from inside
        # it — one finding out of the list. Returning that produced "parsed but
        # carried no `findings` list (keys: ['detail', 'file', ...])", which
        # describes the fragment and says nothing about the syntax error that
        # cost us the real object. The 2026-08-31 caeli-marketing run failed
        # exactly here and the page never named the unescaped quote.
        at = getattr(outer_err, "pos", 0) or 0
        raise ReviewError(
            f"the agent's {len(reply)}-char reply has a malformed top-level "
            f"object: {outer_err.msg} at char {at}. Around there: "
            f"{reply[max(0, at - 90):at + 50]!r}")
    if outer_err is not None:
        at = getattr(outer_err, "pos", 0) or 0
        raise ReviewError(
            f"the agent's {len(reply)}-char reply is not valid JSON: "
            f"{outer_err.msg} at char {at}. Around there: "
            f"{reply[max(0, at - 90):at + 50]!r}")
    raise ReviewError(
        f"no parseable JSON object in the agent's {len(reply)}-char reply; "
        f"tail={reply[-200:]!r}")


def validate_findings(parsed):
    """The findings list out of a parsed reply, or raise.

    Pure, and separate from main(), because this is the one code path where a
    regression is silent AND wrong in the worst direction: an empty list means
    APPROVE, so anything that degrades to "no findings" turns a review that
    never happened into a formal approval.

    `.get("findings", [])` was the original bug — `{}`, a missing key, a null
    and a wrong-typed value all collapse to falsy, and three of those are the
    model failing to answer rather than the code being clean. Every one of them
    now declines instead.
    """
    if not isinstance(parsed, dict):
        raise ReviewError(
            f"the agent's reply parsed to {type(parsed).__name__}, not an object "
            "— refusing to post a review it did not make")
    if "findings" not in parsed or not isinstance(parsed["findings"], list):
        raise ReviewError(
            "the agent's reply parsed but carried no `findings` list "
            f"(keys: {sorted(parsed)[:6]}) — refusing to post a review it did not make")
    findings = parsed["findings"]
    # Every element must be an object. `findings: ["oops"]` clears the check
    # above and then dies in render() on `.get`, which guard_main turns into an
    # undifferentiated "pr-review crashed" — the right DIRECTION (nothing is
    # posted) reached by the wrong route, naming neither the cause nor the fix.
    # The same model demonstrably drops fields from findings, so a wrong SHAPE
    # is a live failure mode rather than a theoretical one.
    bad = [f for f in findings if not isinstance(f, dict)]
    if bad:
        raise ReviewError(
            f"{len(bad)} of {len(findings)} findings are not objects "
            f"(first: {bad[0]!r:.80}) — refusing to post a malformed review")
    # UNION, NOT REPLACE. An approval only ever comes from the CONFIRMATION
    # pass, so a replace made `_CURRENT["wire_fields"]` the confirmation's
    # answer alone — and the caveat went silent on exactly the verdict this
    # exists for. Adding the key to CONFIRM_PROMPT fixes the schema; the union
    # fixes the failure DIRECTION, because a second pass that simply forgets to
    # repeat a field would otherwise delete the caveat without a trace. A field
    # named once is worth disclosing; a lost one is silent, which is the thing
    # this module keeps being bitten by.
    _CURRENT["wire_fields"] = _merge_wire_fields(
        _CURRENT.get("wire_fields"), _wire_fields(parsed))
    return findings


def _merge_wire_fields(existing, new):
    """Everything either pass named, order-stable, deduped and capped."""
    out = list(existing or [])
    for name in new:
        if name not in out:
            out.append(name)
    return out[:8]


def _wire_fields(parsed):
    """Field names this diff moves across a wire, as the agent reported them.

    NEVER RAISES. A malformed or absent value means no caveat, because this is a
    footnote and `validate_findings` is the one path where declining costs a
    whole review. Anything that is not a list of non-empty strings is dropped.

    Capped and de-duplicated: the value is model-written and lands in markdown
    this bot posts under its own name, so it goes through `_code_span` at render
    rather than into the page.
    """
    raw = parsed.get("wire_fields")
    if not isinstance(raw, list):
        return []
    seen, out = set(), []
    for item in raw:
        name = str(item).strip() if isinstance(item, (str, int)) else ""
        if name and name not in seen:
            seen.add(name)
            out.append(name[:60])
    return out[:8]


#: Severity -> what the review DOES, not just what it says.
#:
#: The tool already classifies severity and then threw the distinction away,
#: posting COMMENT for a 🔴 and a nit alike. That is how a critical finding rode
#: along on a merge: COMMENT neither blocks nor withholds an approval, so it is
#: advisory by construction.
#:
#: With `required_approving_review_count: 1`, these become real:
#:   high    -> REQUEST_CHANGES, blocks until dismissed or superseded
#:   medium  -> COMMENT, withholds approval (blocks, but quietly)
#:   low     -> APPROVE, nits recorded in the body
#:
#: Note that medium ALSO blocks under that setting — it grants no approval. The
#: difference from high is visibility, not effect.
EVENT_BY_SEVERITY = {
    "high": "REQUEST_CHANGES",
    "medium": "COMMENT",
    "low": "APPROVE",
    # A word we were not expecting. It withholds approval, so it is NOT a nit,
    # and `normalize_severity` funnels every unrecognised value here so the
    # verdict and the rendering cannot disagree about what it means.
    "unknown": "COMMENT",
}

#: How each severity is drawn, and how findings sort. Keyed by the SAME
#: vocabulary as the events above — the two used to be independent, and drifted:
#: `review_event` treated an unknown severity as blocking while `render` drew it
#: with the blue nit icon, so a review that was withholding approval looked
#: exactly like one granting it.
ICON = {"high": "🔴", "medium": "🟡", "unknown": "⚠️", "low": "🔵"}
RANK = {"high": 0, "medium": 1, "unknown": 2, "low": 3}


def normalize_severity(value):
    """A finding's severity as one of the four words the rest of the code uses.

    One place decides what an unrecognised value means, because two places
    deciding independently is how the icon and the verdict came to disagree.
    """
    sev = str(value or "").strip().lower()
    return sev if sev in EVENT_BY_SEVERITY else "unknown"


CONFIRM_PROMPT = """A first review of this change found nothing.

That is a real possibility. It is also exactly what this model produces when it
gives up — measured on this prompt, seven of twelve replies were a bare
`{{"findings":[]}}`, several after fewer than ten output tokens. So this pass is
NOT a re-run, and answering it the same way is not useful.

Answer a different question: SHOW YOUR WORK. Open the files this change touches
and the ones around them, and record what you actually verified in each. Only
then say whether it is sound.

{original}

Reply with ONLY this JSON:
{{"wire_fields":["response_field_whose_contract_moved"],
"findings":[ …same shape as before, empty if genuinely none… ],
  "checked":[{{"file":"path","verified":"what you confirmed there"}}]}}

`checked` MUST NOT be empty. A review that cannot say what it looked at is not a
clean review, and will be rejected."""


#: The job's own cap — `timeout-minutes: 25` in pr-review.yml. Two agent runs at
#: AGENT_TIMEOUT each (900s) exceed it, so a retry started too late dies to the
#: JOB timeout instead of the parse: the same lost review, plus a long noisy run
#: holding the single runner. The retry is budgeted against what is left.
JOB_BUDGET = 25 * 60
JOB_SAFETY = 90
_STARTED = time.monotonic()


def _remaining_budget():
    return JOB_BUDGET - JOB_SAFETY - (time.monotonic() - _STARTED)


def _agent_timeout():
    """Never start a run that cannot finish inside the JOB's cap.

    Budgeting only the retry left the arithmetic wrong where it matters most: a
    review pass near its 900s cap that finds nothing, followed by a 900s
    confirmation, totals ~1800s against a 1410s budget — so Actions kills the
    process mid-confirmation and the `left < 120` gate is never reached, because
    nothing raises. A killed job loses the review AND holds the single runner,
    which is precisely what the budget was added to prevent.
    """
    return max(30, min(AGENT_TIMEOUT, _remaining_budget()))


def _usable(reply, need_evidence=False):
    """The parsed reply, or raise if it cannot be used as a review.

    `need_evidence` is the CONFIRMATION pass's extra bar: an empty result there
    must carry `checked`. It belongs here rather than after the call, because
    "unusable" has to mean the same thing to the retry as it does to the caller —
    otherwise the pass's single most common non-answer, a bare
    `{"findings": []}`, sails through as usable and is rejected a moment later
    with no second ask, while a rarer `{}` gets one.

    BOTH checks, deliberately. `parse_findings` is lenient by design — its
    fallback returns ANY top-level object and raises only when nothing decodes at
    all — so gating a retry on it alone catches "no JSON whatsoever" and nothing
    else. Measured on this module: `{}` and `{"checked": […]}` both parse, and
    both are unusable; only plain prose raises. `{}` is the model's defeat-shrug,
    i.e. the COMMON garbled shape, so a retry that skipped it would have covered
    the rare case and missed the frequent one.
    """
    parsed = parse_findings(reply)
    findings = validate_findings(parsed)
    if need_evidence and not findings:
        checked = parsed.get("checked")
        if not isinstance(checked, list) or not checked:
            raise ReviewError(
                "the confirmation approved without saying what it checked "
                f"(checked={checked!r})")
    return parsed


#: How much of a refused reply to keep from each end. The TAIL is the half that
#: matters for the commonest cause — a reply cut off mid-object — and the HEAD
#: says whether the wrapper was ever emitted. The middle is the findings the
#: review would have posted, and is the least useful part when diagnosing why
#: nothing could be read.
UNUSABLE_KEEP_CHARS = 4000


def _keep_unusable_reply(reply, reason, what=""):
    """Put a reply we REFUSED on the run page, so the next one is diagnosable.

    A refused reply used to be discarded entirely: the raise carried six key
    names and the text was gone. clientportal-prelaunch-site#33 failed twice in
    a row on 2026-08-28 — two independent agent runs, ~160s each, the same
    malformed shape — and it still could not be explained afterwards, because
    the only evidence had already been thrown away. The leading theory (a
    truncated reply, so only the inner finding objects parsed as top-level) fits
    the key set exactly and remains unproven.

    That is the same rule this module applies everywhere else, pointed at
    itself: `fix_verified` says whether the model checked, the footer names the
    commit it read and the consumers it could not, and an alert carries the
    artifact behind it. A guard that refuses without keeping what it refused
    asks the next person to re-derive the cause from nothing.

    THE RUN PAGE, not the PR. A reply that could not be parsed is an operator
    problem, and pasting a malformed model answer into a pull request tells the
    author nothing and costs them the thread.

    NEVER RAISES. It runs while a ReviewError is already in flight; a failure here
    would replace the real cause with an IO error and lose the diagnosis twice
    over.
    """
    body = str(reply or "")
    note = f"{what} reply was refused" if what else "reply was refused"
    if len(body) > 2 * UNUSABLE_KEEP_CHARS:
        omitted = len(body) - 2 * UNUSABLE_KEEP_CHARS
        body = (body[:UNUSABLE_KEEP_CHARS]
                + f"\n\n… [{omitted} chars omitted from the middle] …\n\n"
                + body[-UNUSABLE_KEEP_CHARS:])
    # Model-written text going into markdown, so the same fence discipline the
    # findings get: a reply full of code samples will contain backticks.
    fence = _fence_for(body)
    lines = [
        f"### ⚠ {note}",
        "",
        f"**Why:** {reason}",
        "",
        f"Reply was {len(str(reply or ''))} chars. Preserved so the cause can be "
        "read rather than inferred.",
        "",
        fence,
        body,
        fence,
        "",
    ]
    # TWO SURFACES, because they are not the same page. GITHUB_STEP_SUMMARY
    # renders on the run SUMMARY; stdout is what the JOB LOG shows — and the job
    # log is where a red check on the PR takes you. Preserving to the summary
    # alone means the text exists but not where anyone following the failure
    # actually lands.
    print(f"\n===== {note} — {len(str(reply or ''))} chars, verbatim below =====",
          flush=True)
    print(body, flush=True)
    print("===== end of refused reply =====\n", flush=True)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return False  # not in Actions; stdout above is the whole record
    try:
        with open(summary, "a") as f:
            f.write("\n".join(lines))
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[pr-review] could not write the run-page copy: {type(e).__name__}",
              flush=True)
        return False


def _ask(prompt, work, need_evidence):
    """One ask, keeping the reply if it turns out to be unusable.

    The reply is bound to a NAME rather than passed inline. That is the whole
    change: `_usable(run_agent(...))` had nothing to preserve by the time it
    raised.
    """
    reply = run_agent(prompt, work, timeout=_agent_timeout())
    try:
        return _usable(reply, need_evidence)
    except ReviewError as e:
        _keep_unusable_reply(reply, e)
        raise


def _reply(prompt, work, what, need_evidence=False):
    """The agent's reply, asked again once if the first is unusable.

    A reply that cannot be parsed loses the whole review: the job exits non-zero,
    nothing is posted, and the PR shows a red check with no findings. Recovering
    costs a human noticing and re-requesting — which is exactly what happened to
    tests#289, where the review completed, produced 2145 characters, and was
    thrown away.

    It is a TRANSIENT, and measured as one: re-running the same review by hand
    parsed cleanly. The same content that breaks it also tends to be the content
    worth reading — reviews quoting code, which is most of them.

    So it asks once more, the same discipline `e2e_canary` uses for a failed run
    and the confirmation pass uses for an empty one. A second unreadable reply
    still raises: two in a row is not a blip, and a reviewer that cannot say what
    it found must be loud rather than silent.
    """
    try:
        return _ask(prompt, work, need_evidence)
    except AgentFailed:
        # hermes did not answer at all. Re-rolling that spends the remaining
        # budget on a provider that is down and mislabels the cause; let it out.
        raise
    except ReviewError as first:
        left = _remaining_budget()
        if left < 120:
            # Better to fail naming the real cause than to start a run that
            # cannot finish and lose the review to the job timeout instead.
            raise ReviewError(
                f"{what} reply was unusable ({first}) and only {left:.0f}s of the "
                f"job budget remained — not retrying") from first
        print(f"  {what} reply was unusable ({str(first)[:90]}) — asking once more "
              f"({left:.0f}s left)", flush=True)
        prompt = prompt + _correction(first)
    return _ask(prompt, work, need_evidence)


def _correction(err):
    """What to append to the prompt on the second ask.

    THE RETRY USED TO RE-SEND THE PROMPT UNCHANGED, which is a second draw from
    the same distribution rather than a correction — this file's own words about
    the confirmation pass, applied here. Measured on the 2026-08-31
    caeli-marketing scrum-1194 run: both draws failed the same way, and the
    second was worse. The model wrote

        "title": "... asserts "none qualify" for `check`-tier products ..."

    — an unescaped `"` inside a string value — in both replies, while escaping
    correctly inside the `fix` field of the same object. It is a mechanical
    slip, and nothing in the re-ask told it what had gone wrong, so it made the
    slip again.

    Handing back the parser's own message is the same grounded-correction the
    recipe-validator's retry loop relies on (workspace CLAUDE.md: "each retry
    feeds back a real execution error or validator diff"). It is also why the
    error above carries the decoder's position and surrounding text rather than
    just the tail: that text IS the correction.
    """
    return (
        "\n\n---\nYOUR PREVIOUS REPLY WAS REJECTED. Do not repeat it.\n\n"
        f"The parser reported: {str(err)[:700]}\n\n"
        "Send ONE JSON object and nothing else — no prose before or after, no "
        "``` fence. Inside a string VALUE, a double quote must be written as "
        '\\" and a newline as \\n. If you want to quote a phrase, prefer '
        "'single quotes' so the question does not arise. Every finding's text "
        "must survive `json.loads` unchanged.\n"
    )


#: Findings scoring at or below this are dropped. 0 is "this is wrong" in the
#: rubric below, so the default drops only what the model itself calls incorrect.
#: Raising it trades recall for noise and should be measured, not guessed.
REVISE = """Before I post that, go back over it — you have the files in front of
you, so this costs you nothing but attention.

Here is what you said, numbered:

{findings}

For EACH one, decide, and be willing to disagree with yourself:

  drop  — ONLY for these four, and OPEN THE FILE before you say so:
            (a) the code does not do what the finding says it does;
            (b) the symbol, path or field the finding names is not there;
            (c) the same case is already handled, and you can name where;
            (d) the thing the finding asks for is present at this head.
          "Deliberate", "intentional", "a product decision", "documented in a
          comment" are NOT reasons to drop — they mean the behaviour is real
          and chosen, which is `edit`. A drop says the finding is FALSE. Say
          what you opened to establish that; a drop with nothing opened will
          not be honoured.
  edit  — it is REAL but you said it wrong. The severity is off, the title
          overstates it, the mechanism is not quite what you described — or it
          is deliberate behaviour rather than a defect, in which case turn it
          into a QUESTION for the author ("is it intended that X? because Y")
          and lower it to `low`. Send back the corrected fields.
  keep  — it is right as written. Most findings that survived a careful first
          pass are; do not drop to look decisive.

Then, what did you NOTICE and NOT report? Findings get dropped for reasons that
have nothing to do with whether they are real — you were summarising, you had
written several already, one seemed small. Look again at:

  - a path in the diff that NOTHING under a test directory exercises, especially
    an entry point whose tests call the layer BELOW it;
  - a second writer to something this change writes, or a read that can now see
    a half-written state;
  - a promise in a docstring, comment or message the code no longer keeps;
  - a caller, config value or other repository this moves the ground under;
  - anything you checked, half-believed, and moved on from.

Adding nothing is a perfectly good answer to a complete first pass. Padding this
costs the author more than an empty list does.

Reply with ONLY this JSON:
{{"revisions":[{{"index":0,"action":"keep|drop|edit","why":"one line: what you
checked","severity":"high|medium|low","title":"...","detail":"...","fix":"..."}}],
"additions":[{{"file":"path","line":123,"severity":"high|medium|low",
"title":"one specific line","detail":"the concrete failure and why",
"fix":"at most two lines: the direction","fix_verified":true}}]}}

Every finding above needs exactly one revision entry, `index` matching its
number. On `edit`, send the fields you are changing; anything you omit keeps its
current value. On `keep` and `drop`, `why` alone is enough."""




#: The revision's answer shape, enforced by the provider rather than asked for.
#:
#: `working` IS FIRST AND IT IS LOAD-BEARING. With a bare `{"revisions": [...]}`
#: schema the model answered with vacuous filler — "The finding is incorrect
#: based on the provided context or evidence" — and with a free-text field ahead
#: of the verdicts it produced 2,534 characters of real reasoning about React's
#: reconciler before deciding. Same call, same cost; the field is where the
#: thinking is allowed to happen.
#:
#: This also closes the failure that made the schema necessary. On
#: caeli-marketing#212 the revision reasoned CORRECTLY for 7,410 characters,
#: caught all three React claims the author later disputed by hand, and then
#: finished with a plain-text score list instead of JSON — so the whole
#: judgement was discarded and eight findings were posted where four should have
#: been. Reasoning in-band and a provider-enforced shape are not in tension;
#: they were only in tension because the shape was a request.
#: THE SHAPE A FORCED ANSWER IS HELD TO. Attached to the review and
#: confirmation passes for the turns where the tools are switched off — the
#: clock, the turn cap, the transcript budget, or a second cycle. Replayed on a
#: captured forced turn from caeli-marketing#268 (2026-09-07), 4 samples each:
#: without a schema the model narrated 8k-60k chars of prose or cycled, and
#: produced usable JSON ONCE in 24 across six sampling settings; with this
#: schema, 12 of 12 answered in 4-11s with 2-5 findings. Free answers are not
#: re-asked against it (`schema_reask=False`): they parse as they are, and
#: the re-ask would spend a call per pass to reformat what already parsed.
#: `checked` is the confirmation pass's evidence list; the review pass may
#: leave it out, and `_usable` still applies its own bar to both.
ANSWER_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "review",
        "schema": {
            "type": "object",
            "properties": {
                "wire_fields": {"type": "array", "items": {"type": "string"}},
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "file": {"type": "string"},
                            "line": {"type": "integer"},
                            "severity": {"type": "string",
                                         "enum": ["high", "medium", "low"]},
                            "title": {"type": "string"},
                            "detail": {"type": "string"},
                            "fix": {"type": "string"},
                            "fix_verified": {"type": "boolean"},
                        },
                        "required": ["file", "line", "severity", "title",
                                     "detail"],
                    },
                },
                "checked": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"file": {"type": "string"},
                                       "verified": {"type": "string"}},
                        "required": ["file", "verified"],
                    },
                },
            },
            "required": ["findings"],
        },
    },
}

REVISION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "revision",
        "schema": {
            "type": "object",
            "properties": {
                "working": {
                    "type": "string",
                    "description": (
                        "Think it through HERE first, at whatever length you "
                        "need: for each finding, what you checked and what you "
                        "found. Write this before deciding anything below."),
                },
                "revisions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer"},
                            "action": {"type": "string",
                                       "enum": ["keep", "drop", "edit"]},
                            "why": {"type": "string"},
                            "severity": {"type": "string"},
                            "title": {"type": "string"},
                            "detail": {"type": "string"},
                            "fix": {"type": "string"},
                        },
                        "required": ["index", "action", "why"],
                    },
                },
                "additions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "file": {"type": "string"},
                            "line": {"type": "integer"},
                            "severity": {"type": "string"},
                            "title": {"type": "string"},
                            "detail": {"type": "string"},
                            "fix": {"type": "string"},
                            "fix_verified": {"type": "boolean"},
                        },
                        "required": ["file", "line", "severity", "title",
                                     "detail"],
                    },
                },
            },
            "required": ["working", "revisions"],
        },
    },
}


def _listed(findings):
    return "\n".join(
        f"[{i}] ({f.get('severity')}) {f.get('file')}:{f.get('line')} — "
        f"{f.get('title')}\n    {str(f.get('detail'))[:600]}"
        for i, f in enumerate(findings))


def _merge_opened(stats):
    """Fold one pass's reading into the review's running record.

    Every pass reads files and every pass keeps its own `stats`, so this
    merges rather than replaces — the last pass winning would report a file
    opened by an earlier one as never opened.

    THE RANGES MERGE TOO, and that is the part that was missing: a file is
    marked opened only once its windows cover it, and the windows can land in
    DIFFERENT passes — the review pass reads lines 1-200, the revision reads
    the rest. Merging only the finished `opened` sets left that file reported
    as never opened, which is a false caveat. Found by this reviewer.
    """
    stats = stats or {}
    ranges = _CURRENT.setdefault("read_ranges", {})
    for path, seen in (stats.get("_read_ranges") or {}).items():
        into = ranges.setdefault(path, {"total": None, "covered": []})
        into["covered"].extend(seen.get("covered") or [])
        if seen.get("total") is not None:
            into["total"] = max(into["total"] or 0, seen["total"])
    opened = set(_CURRENT.get("opened") or set()) | set(stats.get("opened") or set())
    for path, seen in ranges.items():
        if agent.covers_whole_file(seen):
            opened.add(path)
    _CURRENT["opened"] = opened


#: The answer shape, apart from the prompt that first asks for it, because the
#: second look asks for the same thing and a drifting copy would be a silent
#: schema mismatch.
ANSWER_SHAPE = """Reply with ONLY this JSON, no prose around it:
{"findings":[{"file":"path","line":123,"severity":"high|medium|low",
"title":"one specific line","detail":"the concrete failure and why",
"fix":"at most two lines: the direction, naming the helper/field/ordering",
"fix_verified":true}]}"""

#: WHAT THE REVISION MAY ASK FOR, named so the optional pass can reserve it.
#: Both resume the conversation from the same `_remaining_budget()` pool and
#: the second look goes first, so without a reservation a long second look
#: drives the revision to its 60s floor — which is the forced-on-turn-one,
#: zero-tool-calls failure `RESUME_HEADROOM` exists to prevent, except now
#: caused by an OPTIONAL pass degrading a mandatory one.
REVISE_DEADLINE = 300

#: And what the second look may ask for: less, because it is the optional
#: one. It reads a handful of files it has already been pointed at, which is
#: a smaller job than reconsidering every finding.
GAP_DEADLINE = 120

#: How many unread paths to name. The list is a pointer, not a work order —
#: past a dozen the pass has bigger problems (that is the partial-review
#: caveat's territory) and a long list crowds the conversation it resumes.
MAX_GAP_PATHS = 12

#: TELL IT WHERE IT DID NOT LOOK. A generic "what else do you find?" was
#: measured on 2026-09-02 (rounds 7 and 8, three PRs, n=3): 28 findings became
#: 39, but it can only re-report the reading the pass already did, so it
#: plateaus on exactly the misses that matter — a defect in a file the agent
#: never opened is not recoverable by asking again.
#:
#: The gap is not a guess. `read_ranges` records which LINES of which file were
#: actually shown, so "changed files whose surrounding code was never read" is
#: arithmetic. The diff hunks were in the prompt either way; what is missing is
#: the code around them, which is where the cross-reference misses live.
LOOK_AGAIN = """Before I take that as your answer: this pass is reviewing {n} file(s) you never opened.

{paths}

You saw their diff hunks in the prompt, but not the code around them — the callers, the tests, the types, the neighbouring functions. That is where the defects you cannot see from a hunk live.

Read them now, then report ONLY what you find that is NOT already in your answer above. If they are genuinely clean, say so with an empty list rather than restating what you already said.

{shape}"""


def _unread_changed(shown_diff):
    """Changed files this review has not actually read, worst first.

    A file counts as read once the windows the agent asked for cover it —
    `_merge_opened` already maintains that, and the same record drives the
    posted "never opened" caveat. This asks it a question the caveat does not:
    while there is still budget to do something about it.
    """
    ranges = _CURRENT.get("read_ranges") or {}
    opened = _CURRENT.get("opened") or set()

    def unseen(path):
        seen = ranges.get(path)
        total = (seen or {}).get("total")
        if not total:
            return None  # never opened at all, or size unknown
        covered = set()
        for lo, hi in seen.get("covered") or []:
            # A WINDOW WITH NO FOOTER RAN TO THE END OF THE FILE, and its end
            # is recorded as None — `covers_whole_file` clamps it to `total`
            # and this must use the same rule. It did not, and `hi + 1` raised
            # a TypeError that killed 6 of 18 eval runs on 2026-09-07.
            covered.update(range(lo, (total if hi is None else hi) + 1))
        return max(0, total - len(covered))

    # ONE SPELLING ON BOTH SIDES. `read_ranges` and `opened` are keyed by
    # `os.path.normpath` (that normalisation exists because `./src/big.py`
    # once never matched `src/big.py`), while a diff header is raw. Comparing
    # the two spellings reports a read file as unread, and then drops the
    # finding it asked for.
    out = []
    for path in sorted(os.path.normpath(p) for p in _diff_paths(shown_diff)):
        if path in opened:
            continue
        out.append((path, unseen(path)))
    # Never-opened first, then by how much of the file is still unseen.
    return sorted(out, key=lambda t: (t[1] is not None, -(t[1] or 0)))


def _look_again(findings, work, repo, shown_diff):
    """One resumed turn, aimed at the files this pass never opened.

    Returns findings to ADD. Never loses a review: any failure, any unusable
    reply, returns nothing extra and the pass's own findings stand.
    """
    if not os.environ.get("REVIEW_GAP_PASS"):
        return []
    # AN EXTRA LOOK MUST NEVER COST THE REVIEW IT IS ADDED TO. The arithmetic
    # below reads a record maintained elsewhere, and when it raised, it raised
    # OUTSIDE the try around the model call — so a bug in an optional extra
    # would have been reported as "pr-review BROKEN". Everything here is
    # inside the guard now, including working out what to ask.
    try:
        unread = _unread_changed(shown_diff)
    except Exception as e:  # noqa: BLE001
        print(f"  second look skipped ({type(e).__name__}: {str(e)[:90]})",
              flush=True)
        return []
    if not unread:
        return []
    messages = (_CURRENT.get("stats") or {}).get("messages")
    if not messages:
        return []
    # RESERVE THE REVISION'S SHARE BEFORE SPENDING. An extra look that leaves
    # the revision on its floor has made the review worse, not better.
    room = _remaining_budget() - REVISE_DEADLINE
    if room < 60:
        print("  second look skipped — not enough budget left to also revise",
              flush=True)
        return []
    deadline = min(GAP_DEADLINE, room)
    listed = "\n".join(
        f"  · {p}" + (f" ({n:,} lines unread)" if n else "")
        for p, n in unread[:MAX_GAP_PATHS])
    if len(unread) > MAX_GAP_PATHS:
        listed += f"\n  · …and {len(unread) - MAX_GAP_PATHS} more"
    print(f"  {len(unread)} changed file(s) never opened — sending it back",
          flush=True)
    stats = {}
    try:
        reply, _ = agent.resume(
            messages,
            LOOK_AGAIN.format(n=len(unread), paths=listed, shape=ANSWER_SHAPE),
            work, deadline=deadline,
            stats=stats, answer_schema=ANSWER_SCHEMA, schema_reask=False)
    except (Superseded, PRClosed):
        raise
    except Exception as e:  # noqa: BLE001 — an extra look must never lose one
        print(f"  second look unavailable ({type(e).__name__}: {str(e)[:90]})",
              flush=True)
        _merge_opened(stats)
        return []
    _merge_opened(stats)
    if stats.get("shortened"):
        _CURRENT["answer_shortened"] = True
    try:
        extra = validate_findings(parse_findings(reply))
    except ReviewError as e:
        print(f"  second look unusable ({str(e)[:90]})", flush=True)
        return []
    # IT WAS SENT TO SPECIFIC FILES AND ITS ANSWER MUST COME FROM THEM. Without
    # this the pass is a second "what else", which is the thing measured to
    # plateau: a model asked to find more will restate a finding about a file
    # it had already read rather than return nothing.
    aimed = {p for p, _ in unread}
    kept = [f for f in extra
            if os.path.normpath(str(f.get("file", "") or ".")) in aimed]
    if len(kept) < len(extra):
        print(f"  {len(extra) - len(kept)} second-look finding(s) were not "
              f"about the unread files — dropped", flush=True)
    if kept:
        print(f"  second look: {len(kept)} finding(s) the first pass missed "
              f"({stats.get('tool_calls') or 0} tool call(s))", flush=True)
    return kept


def _revise(findings, work, repo):
    """One pass that can drop, correct and add — against the conversation that
    already read the code.

    THIS REPLACED TWO PASSES, and the reason is that both were asking the same
    model about the same evidence from different chairs. The old shape was a
    "second look" that could only ADD, then a separate `_reflect` that could
    only DELETE — and `_reflect` was a fresh agent loop with its own tools,
    spending ~84s re-reading files the review pass already had in context.

    Measured on caeli-marketing#212, which is why the third action exists: of
    eight findings posted, the author took one, disputed two with measurements,
    and escalated one as a PRODUCT CALL rather than a defect. Deleting that last
    one would have been wrong and keeping it as written was wrong too — it
    needed re-casting as a question. Neither old pass could do that.

    It RESUMES the review's conversation with the tools still on, so it can
    check a claim before dropping it — and because the prefix is unchanged, the
    whole thing is a cache hit.

    The risk this takes on is self-consistency: the model is judging findings it
    is invested in, without the fresh framing a separate pass gave it. The
    prompt names that directly ("be willing to disagree with yourself", "the
    action you will be most reluctant to take") because it cannot be designed
    away, only asked for and then measured.

    Never loses a review: any failure returns the originals untouched, and a
    revision list that does not cover every finding is refused wholesale — an
    unjudged finding must never be deleted.

    Returns (kept, withdrawn) with withdrawn as (finding, score, why) so the
    post can still show its work.
    """
    if not findings:
        return findings, []
    messages = (_CURRENT.get("stats") or {}).get("messages")
    if not messages:
        return findings, []
    # RESUMED WITH TOOLS ON, not asked in isolation. The most valuable action
    # here is `drop`, and "this is already handled in crud.py" or "nothing under
    # tests/ names this route" are lookups — a model that cannot look can only
    # drop what it can disprove from memory. The conversation already holds the
    # code the review pass read, so most revisions need no tool; the budget is
    # small because this is a revision, not a second review.
    stats = {}
    try:
        reply, _ = agent.resume(
            messages, REVISE.format(findings=_listed(findings)), work,
            deadline=min(REVISE_DEADLINE, max(60, _remaining_budget())),
            stats=stats,
            answer_schema=REVISION_SCHEMA)
    except (Superseded, PRClosed):
        raise
    except Exception as e:  # noqa: BLE001 — a revision must never lose a review
        print(f"  revision unavailable ({type(e).__name__}: {str(e)[:90]}) — "
              f"posting all {len(findings)} finding(s) as written", flush=True)
        _merge_opened(stats)
        return findings, []
    # BEFORE the reply is judged. `_run_agent` accumulates what its own pass
    # opened; this pass had its own `stats` and dropped them on every path,
    # including the three that return early — so a file the reviewer opened
    # while reconsidering was still reported as never opened. Whether the reply
    # parsed has nothing to do with whether the file was read.
    _merge_opened(stats)
    # A shortened revision cannot drop a finding (an incomplete list is
    # refused wholesale) but it can lose an addition; the reader is told.
    if stats.get("shortened"):
        _CURRENT["answer_shortened"] = True
    if not reply:
        return findings, []
    try:
        parsed = parse_findings(reply)
        revisions = parsed.get("revisions")
        if not isinstance(revisions, list):
            raise ReviewError(f"no revisions list (keys: {sorted(parsed)[:6]})")
        by_i = {}
        for r in revisions:
            if isinstance(r, dict) and isinstance(r.get("index"), int):
                by_i[r["index"]] = r
        missing = [i for i in range(len(findings)) if i not in by_i]
        if missing:
            # STRICT. A missing entry is a broken revision, not a verdict of
            # "keep" and certainly not one of "drop" — coercing either way
            # silently decides something the model never said.
            raise ReviewError(f"no revision for finding(s) {missing}")
    except ReviewError as e:
        print(f"  revision unusable ({str(e)[:100]}) — posting all "
              f"{len(findings)} finding(s) as written", flush=True)
        try:
            _keep_unusable_reply(reply, str(e), what="revision")
        except Exception as keep_error:  # noqa: BLE001
            print(f"  (could not preserve the revision reply: {keep_error})")
        return findings, []

    # A DROP NEEDS EVIDENCE BEHIND IT, the same rule the approval already has.
    # Measured on caeli-marketing#212 at the labelled commit, two runs: the
    # revision dropped 5 of 5 and then 10 of 10 findings — every one — with
    # ZERO tool calls, on reasons like "deliberate per the ticket comment" and
    # "correct as written". It judged from memory and abandoned the single
    # finding the author later took. The old separate pass, which re-read the
    # files, scored the same set 3 wrong and 4 real. A blanket drop with nothing
    # opened is the model looking decisive, not looking.
    looked = (stats.get("tool_calls") or 0) > 0
    kept, withdrawn = [], []
    for i, f in enumerate(findings):
        r = by_i[i]
        action = str(r.get("action") or "").strip().lower()
        why = str(r.get("why") or "")[:300]
        if action == "drop" and not looked:
            print(f"  drop of [{i}] NOT honoured — the revision opened nothing "
                  f"({why[:70]})", flush=True)
            action = "keep"
        if action == "drop":
            print(f"  dropped [{i}] {str(f.get('title'))[:60]} — {why[:90]}",
                  flush=True)
            withdrawn.append((f, 0, why))
            continue
        if action == "edit":
            # Only the fields it actually sent. An omitted field keeps its
            # current value, so a terse edit cannot blank a finding's detail.
            edited = dict(f)
            for key in ("severity", "title", "detail", "fix"):
                value = r.get(key)
                if isinstance(value, str) and value.strip():
                    edited[key] = value
            if edited != f:
                print(f"  edited [{i}] {str(f.get('title'))[:50]} — {why[:70]}",
                      flush=True)
            kept.append(edited)
            continue
        kept.append(f)

    added = []
    for a in (parsed.get("additions") or []):
        # `validate_findings` is deliberately lenient — it is built for the
        # review pass, where a finding missing a field is still worth showing.
        # An ADDITION with neither a title nor a detail is not a finding at all,
        # and would render as an empty bullet under the review's own name.
        if (isinstance(a, dict)
                and (str(a.get("title") or "").strip()
                     or str(a.get("detail") or "").strip())):
            added.append(a)
    if added:
        try:
            added = validate_findings({"findings": added})
        except ReviewError as e:
            print(f"  additions unusable ({str(e)[:80]}) — ignoring them",
                  flush=True)
            added = []
        # FOLDED IN, NOT FILTERED OUT. An addition restating something kept
        # can be the more severe wording of it, and dropping it would take the
        # verdict with it. `_collapse_into` promotes the entry instead.
        kept, added, _ = _collapse_into(kept, added)
    print(f"  revision: {len(kept) - len(added)} kept, {len(withdrawn)} "
          f"dropped, {len(added)} added "
          f"({stats.get('tool_calls', 0)} tool call(s))", flush=True)
    return kept, withdrawn


def _withdrawn_note(withdrawn):
    """What the reflection pass dropped, and why it says it was wrong.

    Shown rather than silently discarded: a finding that disappears between the
    review and the post is invisible to everyone, and if the scoring is wrong
    this is the only place a person can catch it.
    """
    # DEFANGED, like every other model-written string that reaches a post.
    # `_defang_links` exists for exactly this surface — the text is paraphrased
    # from a diff the PR author controls, and a link the model writes goes out
    # under the bot's identity (infra#110). render() applies it to every
    # finding's title and detail; this note reached the same body without it,
    # including the fresh second-pass rationale, which is newly generated text
    # nothing else had ever screened.
    rows = "\n".join(
        f"- ~~{_defang_links(str(f.get('title')))[:120]}~~ — scored {n}: "
        f"{_defang_links(str(why))[:220]}"
        for f, n, why in withdrawn)
    return (f"\n\n<details><summary>{len(withdrawn)} finding(s) withdrawn on "
            f"review</summary>\n\nRe-read in the checkout and scored 0 — the "
            f"code does not do this, the cited symbol is not there, or it is "
            f"already handled at this head.\n\n{rows}\n\n</details>")


def _apply_withdrawals(body, event, findings, withdrawn):
    """The posted body and event once reflection has dropped things.

    Pure, so the branch can be tested by calling it. The earlier version of
    this test grepped `inspect.getsource(main)` and failed on the word
    `approval_body` appearing in a COMMENT — which is exactly why this repo's
    own rule says never to assert on source text.
    """
    if not withdrawn:
        return body, event
    if findings:
        return body + _withdrawn_note(withdrawn), event
    # EVERY FINDING WITHDRAWN, ON EVIDENCE: that is an approval, and a better
    # founded one than an empty first pass. A drop is only honoured when the
    # revision opened at least one file (`looked`, above), so reaching here
    # means the model went back to the checkout and explained each finding
    # away in writing. That bar is LOWER than `review_findings`' one for an
    # empty first pass (which also demands a `checked` list): the difference is
    # accepted, because here there is a named finding per withdrawal to argue
    # with. This used to post a COMMENT headed "NOT a clean review" asking a
    # person to re-verify the retractions; on new-employer-portal#34 that meant
    # three correct withdrawals and a PR nobody approved, because nobody
    # re-verifies a reviewer's own retractions. The withdrawals stay in the
    # body so that the second pass can still be checked — and the headline says
    # what happened, rather than the plain "no findings" a clean first pass posts.
    #
    # The event is whatever the composition decided (APPROVE, or COMMENT when
    # files were excluded): the partial-review cap applies here as everywhere.
    n = len(withdrawn)
    # "verdict", not "approval": with files excluded the event is a COMMENT
    # and the partial-review note above says so — the body must not assert an
    # approval the event does not post (the review's 🔵 on this PR).
    verdict = "approval" if event == "APPROVE" else "verdict"
    body = body.replace(
        "### AI review — no findings\n\n",
        f"### AI review — no findings stood\n\n"
        f"This review raised {n} finding(s), went back to the checkout, and "
        f"could not stand behind any of them. The {verdict} rests on "
        f"that re-read, not on the first pass; the withdrawals are listed below "
        f"so it can be checked.\n\n", 1)
    return body + _withdrawn_note(withdrawn), event


def _finding_detail(f):
    """A finding's detail, as it will be RENDERED.

    One derivation, because three things need the same string: `render` draws
    it, `_finding_title` falls back to its first sentence, and
    `_demote_unread_claims` reads that heading to decide what the finding
    cites. The demotion used to call `_finding_title(f)` while `render` called
    `_finding_title(f, detail)` with its own copy — identical expressions
    today, so they agreed, but a change to either side would have silently
    reopened the divergence this whole helper exists to close. Raised by the
    reviewer, which pointed out that the demotion was the one caller not
    passing the value the renderer actually used.
    """
    return _defang_links(_unescape_backticks(f.get("detail")).strip())


def _finding_title(f):
    """The title this finding will RENDER with, synthesis included.

    ONE DEFINITION, because two things read it: `render` draws it, and
    `_demote_unread_claims` has to know which paths land on the 🔴 line — the
    line `_dismiss_stale_block` later parses. Reading the raw `title` was not
    the same question: `validate_findings` does not require one, and a finding
    without it renders its first SENTENCE OF DETAIL as the heading. So

        {"file": "src/app.py", "severity": "high",
         "detail": "The `data/huge.json` map is stale."}

    renders `🔴 **The `data/huge.json` map is stale.** — [`src/app.py:12`]`, the
    dismissal reads both paths off it and refuses to clear, while a demotion
    keyed on the raw (empty) title left the finding blocking. Not demoted so it
    blocks, blind non-empty so it can never clear — the exact trap, reached
    through the fallback rather than through a title the model wrote.
    """
    detail = _finding_detail(f)
    title = _defang_links(str(f.get("title", "")).strip())
    if title:
        return title
    # The model dropped `title` on a real run and rendered "(untitled)" four
    # times; the heading is what makes a list scannable.
    return re.split(r"(?<=[.!?])\s", detail)[0][:110] if detail else "(no detail)"


def _demote_unread_claims(findings, excluded):
    """A finding about a file this run never opened cannot be `high`.

    caeli-marketing#519 blocked on a 🔴 that asserted what was in
    `data/image-dims.json` — a file the SAME review body listed under "were NOT
    opened". Measured at that head the test it predicted failing passed 10/10
    and both ids it called absent were present. The file is over
    `MAX_FILE_DIFF`, so no later pass could ever reach it either: the claim was
    unfalsifiable by the reviewer, and because the head never moved
    `_dismiss_stale_block` correctly refused to clear it. A human had to.

    DECIDABLE FROM THE REVIEW'S OWN TWO HALVES — a finding names a file, the
    caveat names the files nobody read — which is why this is arithmetic here
    rather than something asked of the model. Both sides were already computed
    and only ever compared AFTERWARDS, in the dismissal guard.

    DEMOTED, NOT DROPPED. An unread file is not proof the finding is wrong, and
    silently deleting it would hide a real defect the agent inferred from a
    caller it did read. What it cannot do is BLOCK: `high` is the only severity
    that posts REQUEST_CHANGES, and a blocking claim about unread bytes is an
    authority the review has not earned. The note says which file and why, so
    the author is not left guessing why a 🔴 reads as a nit.
    """
    def _key(path):
        # LEADING SLASHES STRIPPED, which `os.path.normpath` keeps. The model
        # sometimes writes `/data/huge.json` and `_where_link` renders that
        # span verbatim, so an absolute-looking `file` matched nothing in the
        # unread set and the finding kept its 🔴. Measured: `_cited_tokens`
        # misses it too, so the dismissal still clears — this is a demotion
        # MISS, not the undismissable trap. Widening only here is the safe
        # direction; the dismissal guard is deployed and conservative, and
        # making it stricter could clear a block it should keep.
        return os.path.normpath(str(path or "")).lstrip("/")

    unread = {_key(p) for p in (excluded or []) if p}
    if not unread:
        return findings, []
    out, demoted = [], []
    for f in findings:
        path = _key(f.get("file"))
        # A FINDING WITH NO `file` IS OUT OF SCOPE FOR BOTH HALVES, not covered
        # by the claim below: `_where_link` renders `_the pull request_`, so
        # the 🔴 line carries no path, the dismissal reads none either, and a
        # PR-level finding (a missing ticket id, an unsigned agent commit) is
        # not a claim about unread bytes in the first place.
        #
        # THE SAME TOKENS THE DISMISSAL WILL READ, AND DELIBERATELY A FEW MORE.
        # `_key` strips a leading slash and `_cited_tokens` does not, so any
        # token this side reads — the `file` field AND the title's backticks —
        # can match an unread path that the dismissal would miss. A finding
        # whose `file` is `/data/huge.json` demotes here and is invisible to
        # the dismissal; so does one whose TITLE cites `/data/huge.json`. That asymmetry is on purpose and only runs one way:
        # this side may demote something the dismissal would not have held, which
        # costs a 🔴 that becomes a 🔵; the reverse — the dismissal holding a
        # block this side left blocking — is the trap, and widening here is what
        # prevents it. An earlier version of this comment claimed the two token
        # sets were identical, which contradicted the note on `_key` six lines
        # up. Raised by the reviewer, which asked which of the two was the whole
        # story; this is.
        #
        # The shared part, which is where the trap actually lives: the two halves disagree
        # about what "a claim about an unread file" is. `_dismiss_stale_block`
        # intersects `_cited_tokens(body, _BLOCKING_LINE)` with the unread set,
        # and the rendered 🔴 line is `**{title}** — [`{file}:{line}`](…)` —
        # `detail` and `fix` are on their own lines and never reach it. So the
        # only divergence is a path backticked in the TITLE, and it is the trap
        # shape exactly: not demoted, so it blocks; blind non-empty, so it can
        # never clear. Measured before fixing, with `data/huge.json` unread:
        #
        #   dismissal reads   ['data/huge.json', 'src/app.py']
        #   demotion keyed on  src/app.py        -> BLOCKS and CANNOT CLEAR
        #
        # Widening here rather than narrowing the dismissal keeps that guard's
        # conservatism and makes the undismissable case non-blocking instead.
        cited = {path} | {_key(m.group(1))
                          for m in _CITED.finditer(_finding_title(f))}
        # DERIVED, NOT RESTATED. Which severities post REQUEST_CHANGES is
        # `EVENT_BY_SEVERITY`'s fact, and `_blocking_pattern` already exists so
        # the dismissal reads it from there rather than hardcoding 🔴. A second
        # literal here puts the two halves back out of step the moment a
        # `medium` entry lands — the dismissal would treat a 🟡 on an unread
        # file as blocking and refuse to clear it, while this left it blocking.
        blocks = EVENT_BY_SEVERITY.get(
            normalize_severity(f.get("severity"))) == "REQUEST_CHANGES"
        if (cited & unread) and blocks:
            # THE FINDING'S OWN FILE FIRST. `cited` also holds the title's
            # backticks, so the alphabetically-first match could name a path
            # the finding is not about — telling the reader the wrong file is
            # why the severity dropped. Falls back to the sorted set only when
            # the finding's own file was read and a cited one was not.
            hits = cited & unread
            path = path if path in hits else sorted(hits)[0]
            f = dict(f, severity="low")
            f["detail"] = (f.get("detail") or "").rstrip() + (
                f"\n\nSeverity lowered automatically: this review did not open "
                f"`{path}`, so it cannot make a blocking claim about what is in "
                f"it. The finding may still be right — check it against the "
                f"file.")
            demoted.append(path)
        out.append(f)
    # PRINTED HERE, NOT AT A CALL SITE. `main` demotes before logging the
    # severity breakdown and `_finalize_review` demotes again so no caller can
    # post a blocking claim about unread bytes — and when the caller printed
    # it, the second call found nothing left to demote and the line fired ZERO
    # times in a real run. One place, once per actual demotion.
    if demoted:
        print(f"  {len(demoted)} finding(s) lowered to low — a blocking claim "
              f"about a file this run never opened: "
              f"{', '.join(sorted(set(demoted)))}", flush=True)
    return out, demoted


def _finalize_review(findings, withdrawn, truncated=False, skipped=0,
                     head_sha="", repo="", wire_fields=(), diff="",
                     excluded=(), saw_every_change=None, oversized=()):
    """The exact body and event this review will post.

    The WHOLE composition, not just the withdrawal branch, because the previous
    seam left a source-grep as the only thing guarding the wiring — and a grep
    for `_apply_withdrawals(` passes while the call is fed the wrong arguments.
    Pulling the choice of approval-vs-render in here means a test can assert
    what actually gets posted for a given (findings, withdrawn) pair, which is
    the thing that matters.
    """
    unseen = False
    findings, _ = _demote_unread_claims(findings, excluded)
    body = (approval_body(head_sha, repo=repo, wire_fields=wire_fields, diff=diff,
                          excluded=excluded, oversized=oversized)
            if not findings
            else render(findings, truncated, skipped, head_sha=head_sha,
                        repo=repo, wire_fields=wire_fields, diff=diff,
                        excluded=excluded, oversized=oversized))
    event = review_event(findings)
    # A PARTIAL REVIEW NEVER APPROVES. An approval is the one outcome that
    # carries authority, and one that covered 10 of 25 files reads exactly like
    # one that covered all of them. The files are named in the body either way;
    # the verdict has to stop short too, or the name is a footnote on a green
    # tick.
    # `saw_every_change` is the honest question: an agent that OPENED an
    # excluded file read it at head and still never saw the diff. Defaults to
    # "whatever `excluded` says" so every existing caller keeps its behaviour.
    if event == "APPROVE" and not (
            saw_every_change if saw_every_change is not None else not excluded):
        event = "COMMENT"
        unseen = True
    body, event = _apply_withdrawals(body, event=event,
                                     findings=findings, withdrawn=withdrawn)
    # LAST, so it rewrites whatever prose actually survived. With every
    # excluded file opened there is no unreviewed-files note to carry the news,
    # so the approval wording would otherwise stand above a COMMENT — the same
    # false-clean verdict as a refused approval, reached by a different route.
    # ONLY WHEN THERE IS NO OTHER NOTE. If files remain unopened,
    # `_unreviewed_files_note` is already at the top saying this is not an
    # approval, and two notes making overlapping claims read as a bug.
    if unseen and not excluded:
        body = _changes_unseen_note() + body.replace(
            "### AI review — no findings\n",
            "### AI review — no findings, and not an approval\n").replace(
            "**What this approval is.**", "**What this would have been.**")
    return body, event


def _one_pass(prompt, work, what):
    """A parsed, shape-checked set of findings from one agent pass."""
    return validate_findings(_reply(prompt, work, what))


#: claudelint's default (https://claudelint.com/rules/claude-md/claude-md-size).
#: The number matters because of what happens past it: Claude Code warns about
#: degraded performance and MAY TRUNCATE the file. An oversize CLAUDE.md is not
#: untidy, it is instructions that silently stop being read — which is the one
#: failure a repo's own rules file cannot report about itself.
def _diff_paths(diff):
    """Every path a unified diff touches."""
    return {m.group(1) for m in re.finditer(r"^\+\+\+ b/(.+)$", diff or "",
                                           re.M)} - {"dev/null"}


def _diff_paths_with_deletions(diff):
    """`_diff_paths` plus the files the diff DELETES.

    A deletion's `+++` line is `/dev/null`, so `_diff_paths` deliberately
    returns nothing for it — which is right for "what can be read at head" and
    wrong for "what does this PR touch". Anything intersecting a list of paths
    against the PR would silently drop every removal.
    """
    gone = {m.group(1) for m in re.finditer(r"^--- a/(.+)$", diff or "", re.M)}
    return (_diff_paths(diff) | gone) - {"dev/null"}


def review_findings(prompt, work, repo=""):
    """The findings for a change, with an EMPTY result confirmed by a second run.

    A DEGRADED REPLY MUST NOT LOOK LIKE A CLEAN ONE. `validate_findings` already
    refuses the malformed shapes — no `findings` key, null, wrong type, non-object
    elements. What it cannot refuse is a syntactically perfect empty answer, and
    that is the one that posts a formal APPROVE.

    The model produces exactly that on its own. Measured on this PR's own review
    prompt, n=3 per setting, 131k budget:

        none     5 findings | 0 | 1        <- best, and still 1-in-3 vacuous
        low      0 | 0 | 2
        high     unparseable | 0 | 0       (one run: 458s, 44k tokens, 0 findings)
        omitted  0 | unparseable | 0

    Seven of those twelve replies were the literal 15-character `{"findings":[]}`,
    several after only single-digit output tokens. That is a shrug, not a review,
    and nothing downstream can tell it from a genuinely clean one.

    So an empty result is asked again — the same discipline `e2e_canary` already
    applies, where a single failure is re-run before it is believed. It costs
    almost nothing: the empty case is the FAST case (3-13s), so the second pass is
    only paid when the first found nothing.

    THE SECOND PASS ASKS A DIFFERENT QUESTION, deliberately. Re-running the same
    prompt is a second draw from the same distribution, not a confirmation — and
    the draws are CORRELATED, because the shrug is a state the model gets into
    rather than independent noise. Two empties would then be a lowered-probability
    approval dressed up as a verified one.

    So the confirmation pass asks it to SHOW ITS WORK instead: name the files it
    opened and what it verified in each. A model that has given up cannot produce
    that list, while a model that genuinely read the change can. The `checked`
    evidence is the artifact a shrug cannot fake, and an empty one is refused.

    Anything unreadable RAISES rather than approving. One empty result plus one
    unreadable one is not evidence of clean code, and this repo's rule is that a
    scanner which cannot confirm coverage must be loud.
    """
    findings = _one_pass(prompt, work, "review")
    if findings:
        return findings

    print("  no findings — asking it to show its work before approving", flush=True)
    try:
        parsed = _reply(CONFIRM_PROMPT.format(original=prompt), work, "confirmation",
                        need_evidence=True)
        second = validate_findings(parsed)
    except AgentFailed:
        # hermes did not answer. Re-labelling that "could not be read" is the
        # content-vs-infra mix-up AgentFailed exists to stop, and the first-pass
        # path already gets it right — this one did not.
        raise
    except ReviewError as e:
        raise ReviewError(
            f"first pass found nothing and the second could not be read ({e}) — "
            "refusing to approve on an unconfirmed empty review") from e
    if second:
        print(f"  second pass found {len(second)} the first missed", flush=True)
        return second

    # AN APPROVAL HAS TO SHOW ITS WORK. This is the whole point of the second
    # pass being a different question: `findings: []` is producible by a model
    # that read nothing, `checked: [...]` is not.
    checked = parsed.get("checked")
    if not isinstance(checked, list) or not checked:
        raise ReviewError(
            "the confirmation pass approved without saying what it checked "
            f"(checked={checked!r}) — refusing to approve on an unevidenced "
            "empty review")

    # …AND `checked` IS A CLAIM, NOT EVIDENCE. It is worth exactly as much as
    # the tool calls behind it, and the model is not the authority on whether
    # those happened. Measured on slack-app#375: the confirmation pass made ZERO
    # tool calls, answered in 5.8s, and reported nine files examined. That
    # cleared the gate above word-for-word while examining nothing — a
    # fabricated evidence list is worse than no review, because it satisfies the
    # guard built to catch precisely this.
    #
    # The loop counts calls; this compares the claim against the count. Not
    # `>= len(checked)`, deliberately: one `grep` can legitimately answer for
    # several files, and a reviewer that had to open each one separately would
    # be penalised for being efficient. Zero is the honest bar — it separates
    # "looked and found nothing" from "did not look".
    calls = (_CURRENT.get("stats") or {}).get("tool_calls", 0)
    if not calls:
        raise ReviewError(
            f"the confirmation pass claims to have checked {len(checked)} "
            f"file(s) but made NO tool calls — it read nothing, so there is no "
            f"evidence behind the approval")
    print(f"  confirmed clean after examining {len(checked)} file(s) "
          f"({calls} tool call(s))", flush=True)
    return second


def severity_breakdown(findings):
    """"2 high, 1 unknown, 3 low" — worst first, for the job log.

    The line the job log was missing: `COMMENT: 3 finding(s)` says a review
    happened but not whether it found anything that matters, and those are very
    different runs to scroll past.
    """
    counts = {}
    for f in findings:
        sev = normalize_severity(f.get("severity"))
        counts[sev] = counts.get(sev, 0) + 1
    return ", ".join(f"{n} {sev}" for sev, n in
                     sorted(counts.items(), key=lambda kv: RANK[kv[0]])) or "none"


def review_event(findings):
    """The GitHub review event for a set of findings. Worst severity wins.

    AN UNRECOGNISED SEVERITY NEVER APPROVES. If the model answers "critical" or
    "blocker" — neither of which is in the vocabulary it was given — mapping the
    unknown to low would approve the most serious thing it ever found. Approval
    is the only outcome here that carries authority, so it is granted only for
    severities we actually understand, and anything else falls to COMMENT:
    withholds the approval, without blocking on a word we cannot interpret.
    """
    if not findings:
        return "APPROVE"
    events = {EVENT_BY_SEVERITY[normalize_severity(f.get("severity"))] for f in findings}
    for event in ("REQUEST_CHANGES", "COMMENT", "APPROVE"):
        if event in events:
            return event
    return "COMMENT"  # unreachable; a set built from the map is never empty


#: What GitHub says when it refuses a verdict on your own PR — "Can not approve
#: your own pull request" / "Can not request changes on your own pull request".
#: The refusals GitHub answers a verdict with, and which are ABOUT THE POSTER
#: rather than about the review. Both end the same way — the findings are worth
#: posting, the verdict is not available — so both fall back to a comment.
#:
#:   · your own pull request — a human token reviewing its author's PR;
#:   · a GitHub App's token cannot APPROVE at all, which is what the workflow's
#:     own GITHUB_TOKEN is. Measured on this repository's first hosted
#:     self-review: a clean diff, 0 findings, and the whole review lost to a
#:     422 because approving was the one thing it could not do.
SELF_REVIEW_REFUSAL = "your own pull request"
#: Each names the POSTER as the reason. "Review cannot be submitted" was here
#: too and came out: it is GitHub's generic wrapper, and matching it would send
#: any 422 carrying that phrase — a stale head, a body over the limit — down
#: the same path, which is precisely the silent downgrade this guard exists to
#: prevent. The App refusal is already named by its nested reason.
VERDICT_REFUSALS = (
    SELF_REVIEW_REFUSAL,
    "not permitted to approve",
    "cannot approve",
    "can not approve",
)


#: What the dismissal says. It is a claim about OUR earlier objection, not about
#: the PR — the medium findings in the review being posted alongside it still
#: stand, and a human's blocking review is never touched.
#: Deliberately narrower than the old wording, which claimed "the blocking
#: finding is no longer present at this head" — a fact nothing verified. This
#: says only what was actually established: the code moved, the whole diff was
#: read, and nothing blocking was found in it.
UNAPPROVE_MESSAGE = (
    "Withdrawn: this approval was given at {old}, and a later review of {new} "
    "found something. An approval is a claim about the code that was read, and "
    "GitHub does not retract one when a COMMENTED review follows it — so it "
    "would otherwise sit here, green, next to findings on newer code.\n\n"
    "Nothing is being asserted about severity — and this message CANNOT assert "
    "it. The withdrawal fires on a COMMENT verdict, which `review_event` also "
    "returns for a finding whose severity it did not recognise, precisely "
    "because an unknown word must never approve. Calling those findings "
    "non-blocking would claim the one thing that run declined to decide.\n\n"
    "They carry their own severity in the review that raised them. The point "
    "here is only that the approval no longer describes the head. Re-request a "
    "review once they are addressed and it will approve again if it approves."
)

DISMISS_MESSAGE = (
    "Superseded: this block was raised against {old}, the PR has since moved to "
    "{new}, and a full re-review of that head found nothing blocking.\n\n"
    "That is not a claim the original finding was fixed — it is a claim that it "
    "does not reproduce on the current code. If it was real and is still there, "
    "say so and it will be raised again.\n\n"
    "Any findings posted alongside this dismissal still stand; they are not "
    "severe enough to block."
)


@lru_cache(maxsize=1)
def _me():
    """The login this token posts as.

    `REVIEW_BOT_LOGIN` wins when set: the workflow's own GITHUB_TOKEN cannot
    call `/user` at all, and a self-hosted bot's login is known to the caller
    anyway — asking GitHub is the fallback, not the source of truth.
    """
    known = os.environ.get("REVIEW_BOT_LOGIN", "").strip()
    if known:
        return known
    try:
        return json.loads(gh("/user")).get("login") or ""
    except Exception as e:  # noqa: BLE001 — identity is best-effort
        print(f"[pr-review] could not resolve own login: {type(e).__name__}")
        return ""


def _withdraw_stale_approval(repo, pr, head_sha):
    """Retract OUR OWN earlier APPROVE once a later review has found something.

    GitHub changes a reviewer's state only on APPROVE or REQUEST_CHANGES — a
    COMMENTED review leaves an existing approval standing. So the reviewer can
    approve at one commit, find a real problem at the next, and leave a green
    "approved these changes" sitting beside its own findings. Seen on
    slack-app#363:

        20:25:32  APPROVED   @6b702ab
        20:31:03  COMMENTED  @df3365d   <- found something, newer code

    THE GUARDS ARE DELIBERATELY LOOSER THAN `_dismiss_stale_block`'s, because
    the risk points the other way. Clearing a block wrongly UNBLOCKS a merge, so
    that path demands the head moved and the diff was read whole. Withdrawing an
    approval wrongly only costs a re-request. An approval standing next to a
    finding is incoherent however it arose, so neither a truncated read nor an
    unmoved head is a reason to leave it there.

    NEVER TOUCHES A REVIEW IT DID NOT WRITE — the same and only real safety
    property. A human's approval is theirs to withdraw.

    Best-effort: the review is already posted by the time this runs, so a
    failure leaves the status quo rather than losing anything.
    """
    me = _me()
    if not me:
        return []
    try:
        # PAGED — see `_dismiss_stale_block`: an approval past review 30 was
        # invisible to this loop and stood beside the findings that outdated it.
        reviews = _paged(f"/repos/{ORG}/{repo}/pulls/{pr}/reviews")
    except Exception as e:  # noqa: BLE001
        print(f"[pr-review] could not read reviews to unapprove: {type(e).__name__}")
        return []

    withdrawn = []
    for r in reviews:
        if (r.get("user") or {}).get("login") != me:
            continue                      # someone else's approval, never ours
        if r.get("state") != "APPROVED":
            continue
        approved_at = r.get("commit_id") or ""
        try:
            gh(f"/repos/{ORG}/{repo}/pulls/{pr}/reviews/{r['id']}/dismissals",
               method="PUT",
               body={"message": UNAPPROVE_MESSAGE.format(
                         old=approved_at[:7] or "an earlier commit",
                         new=head_sha[:7] or "the current head"),
                     "event": "DISMISS"})
            withdrawn.append(r["id"])
        except Exception as e:  # noqa: BLE001
            print(f"[pr-review] could not withdraw approval {r.get('id')}: "
                  f"{type(e).__name__}")
    return withdrawn


def _dismiss_stale_block(repo, pr, event, head_sha, truncated, unread=(),
                         pr_files=()):
    """Clear OUR OWN stale CHANGES_REQUESTED once the blocking finding is gone.

    A COMMENTED review does not clear a CHANGES_REQUESTED on GitHub — only an
    APPROVE or an explicit dismissal does. So once this reviewer blocks, every
    later review carrying even one medium finding leaves the PR blocked by an
    objection that no longer exists. Seen on slack-app#344: a high on
    `find_by_domain_match` was fixed, two later reviews found unrelated mediums,
    and the PR sat at CHANGES_REQUESTED with nothing left to change.

    Only fires on COMMENT. A REQUEST_CHANGES is still blocking and must stay;
    an APPROVE already supersedes on GitHub's side and needs no help.

    NEVER TOUCHES A REVIEW IT DID NOT WRITE. Dismissing a human's blocking review
    is not a judgement this tool gets to make — it would silently delete a
    colleague's objection because a model could not see the problem. The login
    check is the whole safety property here.

    Best-effort: a failure to dismiss is logged and swallowed. The review itself
    is already posted by then, so the worst case is the status quo — a stale
    block — rather than a lost review.
    """
    if event != "COMMENT":
        return []
    dismissed = []
    # TRUNCATION ONLY MATTERS WHERE THE BLOCK IS. A truncated review never saw
    # the whole diff, so "no high found" may only mean "did not look there" —
    # run 1 finds a high in the tail, the author pushes something unrelated,
    # run 2 again stops short of that region, and the old code cleared a live
    # block on the strength of not having read it.
    #
    # But a blanket refusal became a TRAP once a file could be excluded
    # permanently: past `MAX_FILE_DIFF` a file is over the ceiling in every
    # future review too, so every review of that PR is truncated and the block
    # can NEVER clear itself. Seen on infra#183 — a 🔴 fixed, three later
    # reviews clean, the PR blocked until a human dismissed it by hand
    # (SCRUM-1293).
    #
    # The question was never "was this review truncated". It is "did this review
    # READ THE FILE THE BLOCK IS ABOUT" — so the refusal is now per review,
    # against the files this run did not read, and a block whose own file was
    # read can clear even from a truncated review.
    unread_paths = {os.path.normpath(p) for p in (unread or []) if p}
    me = _me()
    if not me:
        return []
    try:
        # PAGED, NOT ONE GET. GitHub serves 30 reviews per page, OLDEST first,
        # so on a long PR the block this exists to clear is past the first page
        # and the loop below never sees it — silently: nothing to log about a
        # review it does not know exists. browser-extension#698, 2026-11-28:
        # the block was review 31 of 40, nine clean re-reviews across four
        # heads each cleared nothing, and a human dismissed it by hand.
        reviews = _paged(f"/repos/{ORG}/{repo}/pulls/{pr}/reviews")
    except Exception as e:  # noqa: BLE001
        print(f"[pr-review] could not read reviews to dismiss: {type(e).__name__}")
        return []
    # PAST THE FUSE, THE NEWEST ARE MISSING — and a newer review of ours may
    # have re-raised the very block the list still shows. Clearing wrongly
    # unblocks a merge; leaving a stale block costs a human one click. So the
    # same refusal `_already_reviewed` makes. (`_withdraw_stale_approval` does
    # not refuse: withdrawing wrongly costs only a re-request.)
    if getattr(reviews, "truncated", False):
        print("[pr-review] not dismissing: the review list stopped at the page "
              "fuse, so our newest reviews are missing")
        return []

    for r in reviews:
        if (r.get("user") or {}).get("login") != me:
            continue                              # someone else's — never ours to clear
        if r.get("state") != "CHANGES_REQUESTED":
            continue                              # already dismissed, or not a block
        # THE FILES THAT BLOCK NAMED. Every finding renders `path:line`, so a
        # block that points somewhere this run did not read is exactly the one
        # a clean result cannot speak for.
        body = r.get("body") or ""
        # THE FILES THE BLOCK IS ABOUT, NOT EVERY FILE THE BODY MENTIONS.
        #
        # Only `high` produces REQUEST_CHANGES, so the 🔴s are the entire reason
        # this review blocks. Reading the whole body let a 🔵 keep a 🔴 alive:
        # on caeli-marketing#489 both blocks cited a `.json` this run HAD read
        # and came back clean on, and the refusal was driven by a nit pointing
        # at an unread `brief.md`. The docstring above already said the question
        # is "did this review read the file the block is about"; the code asked
        # a broader one and the docstring was right.
        #
        # It compounds: that PR's diff is 513,579 chars against a ceiling of
        # MAX_DIFF x MAX_PASSES = 180,000, so 65% is unread in EVERY run and
        # some nit will always name a file nobody reached. The block could
        # never clear itself — the SCRUM-1293 trap by a different route, total
        # diff overflow rather than one oversize file.
        #
        # FALLS BACK TO THE WHOLE BODY when no 🔴 parses. A CHANGES_REQUESTED
        # review with no recognisable blocking line is one this code cannot
        # explain, and narrowing on a body it failed to read is exactly the
        # false-clean this function has been burned by four times.
        lines = _BLOCKING_LINE if _BLOCKING_LINE.search(body) else None
        cited = _cited_files(body, pr_files, lines)
        # EXACT MATCH, not a shape test: a token this run did not read is
        # blind whether or not it looks like a path to a regex.
        blind = sorted(_cited_tokens(body, lines) & unread_paths)
        if blind or (truncated and not cited):
            # No parseable file means no way to tell — and an unparseable body
            # under truncation is the case the old blanket rule was right about.
            print(f"[pr-review] not dismissing {r.get('id')}: this review did "
                  f"not read "
                  + (", ".join(blind) if blind
                     else "everything, and that block names no file it can be "
                          "checked against"))
            continue
        blocked_at = r.get("commit_id")
        if not blocked_at or blocked_at == head_sha:
            # The head has not moved since the block. Re-reading the same code
            # and reaching a different verdict is model nondeterminism, not a
            # fix — dismissing on that would let a re-request clear any block by
            # rolling the dice until it came up quiet.
            print(f"[pr-review] not dismissing {r.get('id')}: head unchanged "
                  f"since it was raised")
            continue
        try:
            gh(f"/repos/{ORG}/{repo}/pulls/{pr}/reviews/{r['id']}/dismissals",
               method="PUT",
               body={"message": DISMISS_MESSAGE.format(old=blocked_at[:7],
                                                        new=head_sha[:7]),
                     "event": "DISMISS"})
            dismissed.append(r["id"])
        except Exception as e:  # noqa: BLE001
            print(f"[pr-review] could not dismiss review {r.get('id')}: "
                  f"{type(e).__name__}")
    return dismissed


def _verdict_withheld(body, event):
    """The same findings, with the verdict's own prose taken back out.

    A refused APPROVE fell back to a comment carrying the APPROVAL body —
    which opens "**What this approval is.**" — so the posted comment claimed
    an approval GitHub had just declined to record. That is the false-clean
    verdict this module keeps being bitten by, arriving through the one door
    nobody had checked.
    """
    verdict = event.lower().replace("_", " ")
    # "a `approve`" — the article has to follow the verdict, and the closing
    # sentence has to as well: "nothing has been recorded as an approval" is
    # the load-bearing line under a refused APPROVE and a non-sequitur under a
    # refused REQUEST_CHANGES, where what the reader needs to know is that
    # nothing is blocking them.
    article = "an" if verdict[:1] in "aeiou" else "a"
    tail = ("Nothing here has been recorded as an approval."
            if event.upper() == "APPROVE" else
            "Nothing here blocks the merge.")
    note = (f"> **⚠️ GitHub would not record {article} `{verdict}` from this "
            f"account.** The findings below stand; the verdict does not. "
            f"{tail}\n\n")
    cleaned = body.replace("### AI review — no findings\n",
                           "### AI review — no findings, verdict not recorded\n")
    cleaned = cleaned.replace(
        "**What this approval is.**",
        "**What this would have been.**")
    return note + cleaned


def _write_step_summary(repo, pr, event, body):
    """The run page's copy of what was POSTED. Never raises."""
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    try:
        with open(summary, "a") as fh:
            fh.write(f"## {event} — {repo}#{pr}\n\n{body}\n")
    except OSError as e:
        print(f"  (could not write step summary: {e})", flush=True)


def post_review(repo, pr, event, body, head_sha="", truncated=False,
                unread=(), pr_files=()):
    """POST the review; return the event actually posted.

    THE FALLBACK IS KEYED ON THE REASON, NOT ON THE STATUS. 422 is GitHub's
    catch-all for "unprocessable": the head moved between checkout and POST, the
    body is too long, the PR closed underneath us. Treating every 422 as
    self-review silently downgraded a blocking verdict to a comment AND printed
    a fabricated explanation for why — the failure disappears behind a sentence
    that is simply untrue.

    So only the refusal we can actually name is swallowed. Anything else raises,
    reaching `guard_main`, which alerts. A review that could not be posted is a
    review that did not happen, and this module's whole discipline is that those
    must be loud.
    """
    def post(ev, text=None):
        gh(f"/repos/{ORG}/{repo}/pulls/{pr}/reviews", method="POST",
           body={"event": ev, "body": text if text is not None else body})

    try:
        post(event)
        # AFTER the post, never before: dismissing first would leave a window
        # where the PR is unblocked with nothing said in its place.
        for rid in _dismiss_stale_block(repo, pr, event, head_sha, truncated,
                                        unread=unread, pr_files=pr_files):
            print(f"  dismissed our own stale CHANGES_REQUESTED ({rid})")
        # ONLY on COMMENT. A REQUEST_CHANGES already moves our state off
        # approved on GitHub's side, so the old approval is not misleading
        # there; a COMMENTED review is the one that leaves it standing.
        if event == "COMMENT":
            for rid in _withdraw_stale_approval(repo, pr, head_sha):
                print(f"  withdrew our own now-stale APPROVE ({rid})")
        return event
    except urllib.error.HTTPError as e:
        if e.code != 422 or event == "COMMENT":
            raise
        try:
            detail = e.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 — the body is best-effort context
            detail = ""
        low = detail.lower()
        if not any(r in low for r in VERDICT_REFUSALS):
            raise
        # The verdict is refused, the findings are not. Post them as a comment
        # and SAY which verdict was withheld, so a clean review is not read as
        # an approval that never happened.
        post("COMMENT", _verdict_withheld(body, event))
        # THE SAME RECONCILIATION A REAL COMMENT GETS — and for a long time it
        # was only half of it. This branch withdrew a stale approval and did NOT
        # dismiss a stale block, while `_dismiss_stale_block` returns early on
        # any event that is not "COMMENT" — so it was handed "APPROVE", the
        # verdict GitHub had just refused, and did nothing. On a token that may
        # not approve (every GitHub-hosted run) a clean review could therefore
        # never clear this reviewer's own earlier CHANGES_REQUESTED, and the PR
        # stayed blocked by a finding that was already fixed. Seen on this
        # repository's own #10.
        #
        # "COMMENT" IS THE HONEST EVENT HERE: it is what GitHub recorded.
        for rid in _dismiss_stale_block(repo, pr, "COMMENT", head_sha, truncated,
                                        unread=unread, pr_files=pr_files):
            print(f"  dismissed our own stale CHANGES_REQUESTED ({rid})")
        for rid in _withdraw_stale_approval(repo, pr, head_sha):
            print(f"  withdrew our own now-stale APPROVE ({rid})")
        why = ("own PR" if SELF_REVIEW_REFUSAL in low
               else "this token may not set a verdict")
        return f"COMMENT ({event.lower().replace('_', ' ')} refused — {why})"


@lru_cache(maxsize=1)
def reviewer_version():
    """The commit of THIS reviewer, or "" when it cannot be known.

    Tingyi's question, 2026-09-05, and it recovers what moving to a `deployed`
    tag gave up. The pin used to record, in infra's git history, which version
    judged which pull request; a tag that moves leaves only a line in a job log
    that expires with the run. Saying it in the review body puts the answer
    where the finding is, permanently, and makes the review corpus
    self-describing — a finding is only interpretable against the code that
    produced it.

    `REVIEWER_SHA` first so a caller that knows can say so; otherwise ask the
    checkout the package is sitting in, which is what the fetch step creates.
    Never raises and never blocks: no git, no `.git`, an installed copy — all
    mean the line is simply omitted.
    """
    known = os.environ.get("REVIEWER_SHA", "").strip()
    if known:
        return known[:7]
    root = pathlib.Path(__file__).resolve().parent.parent
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
    except Exception:  # noqa: BLE001 — provenance is never worth a failed review
        return ""
    sha = (out.stdout or "").strip()
    return sha if out.returncode == 0 and re.fullmatch(r"[0-9a-f]{7,40}", sha) else ""


def _version_phrase():
    """A trailing " at `abc1234`", or nothing at all — never a guess."""
    sha = reviewer_version()
    return f" at `{sha}`" if sha else ""


#: A FINDING line — the only place a cited path may be read from.
#:
#: The caveat block renders bare `` `path` `` spans too (the "were NOT opened"
#: list), and reading those as cited would make every truncated review's block
#: undismissable — the blanket behaviour this replaced. Finding lines open with
#: the severity icon; caveat lines open with `>`.
#:
#: BUILT FROM `ICON`, not typed out. The hand-written version listed 🔴 🟡 🔵
#: and forgot ⚠️, which `normalize_severity` gives to any severity outside the
#: vocabulary — so a block citing an unread file through an unknown-severity
#: finding was invisible here and got dismissed. A fourth icon added later
#: would have done it again; this cannot drift.
_FINDING_LINE = re.compile(
    r"(?m)^(?:" + "|".join(re.escape(i) for i in sorted(ICON.values())) + r") .*$")

def _blocking_pattern(events=None, icons=None):
    """Finding lines whose severity is what makes a review BLOCK.

    DERIVED FROM `EVENT_BY_SEVERITY`, NOT `ICON["high"]`. Which severities
    produce REQUEST_CHANGES is that map's fact, and restating it here would be
    the same drift `_FINDING_LINE` above was deliberately built from `ICON` to
    avoid. The failure is not hypothetical in shape: add a second
    REQUEST_CHANGES entry — the comment on that map already notes `medium`
    blocks too under `required_approving_review_count: 1`, differing only in
    visibility — and a hardcoded 🔴 under-reads, so a block raised by a 🟡 on an
    unread file yields no blind paths and `_dismiss_stale_block` clears a LIVE
    block. That is the false-clean this file has been burned by four times,
    reached through the input the narrowed guard stopped reading.

    Takes its inputs so the derivation can be tested against a map other than
    today's, where a literal would pass.

    Falls back to every finding line when nothing maps to REQUEST_CHANGES: an
    empty alternation compiles to a pattern that matches on a bare space, and
    silently narrowing to nothing is the direction that clears live blocks.
    """
    events = EVENT_BY_SEVERITY if events is None else events
    icons = ICON if icons is None else icons
    blocking = sorted(icons[s] for s, e in events.items()
                      if e == "REQUEST_CHANGES" and s in icons)
    if not blocking:
        return _FINDING_LINE
    return re.compile(r"(?m)^(?:" + "|".join(re.escape(i) for i in blocking)
                      + r") .*$")


#: JUST THE FINDINGS THAT MADE THE REVIEW BLOCK — every other line in the body
#: is advisory and is answered by the review that supersedes it, not by the
#: dismissal.
_BLOCKING_LINE = _blocking_pattern()

#: A path inside a code span, with or without a `:line` suffix. `_where_link`
#: renders `path:line` when the finding carries a numeric line and a bare
#: `path` when it does not — `validate_findings` does not require one — so a
#: block mixing the two shapes must not look like it cited only the first.
_CITED = re.compile(r"`([^`\n]+?)(?::\d+)?`")


def _cited_tokens(body, lines=None):
    """Every backticked token a review body's FINDINGS point at, normalised.

    `lines` selects which finding lines to read — all of them by default, or
    `_BLOCKING_LINE` for just the 🔴s that made a review block.

    NO GUESS ABOUT WHAT A PATH LOOKS LIKE. The first version kept only tokens
    containing "/" or "." to filter out prose, and dropped `Makefile`,
    `Dockerfile`, `LICENSE` — real paths `_where_link` renders bare — so a
    block citing an unread `Makefile` was invisible and got dismissed. That was
    the FOURTH shape of one false-clean on this change, after a missing
    argument, a lineless finding and a fourth severity icon.

    So the caller does not classify: it intersects these tokens with the paths
    this run did not read, which is an exact question with an exact answer.
    Prose can never match a real path, and a filename never has to look like
    one.
    """
    return {os.path.normpath(m.group(1))
            for line in (lines or _FINDING_LINE).findall(body or "")
            for m in _CITED.finditer(line)}


def _cited_files(body, pr_files=(), lines=None):
    """Which of a block's cited tokens are FILES OF THIS PULL REQUEST.

    THE LAST GUESS, REMOVED. Asking "does this look like a path" kept a shape
    test alive for the "did this block name a file at all" question — and it
    failed the mirror way: a block citing only `Makefile` named no file by that
    test, so under truncation it could never clear, which is the very trap
    SCRUM-1293 exists to end. A token is a file when it IS one of the files
    this pull request touches. Prose never is; `Makefile` always is.

    Falls back to the shape test only when the caller cannot say what the PR
    touches, where being wrong means refusing to dismiss.
    """
    tokens = _cited_tokens(body, lines)
    known = {os.path.normpath(f) for f in (pr_files or []) if f}
    return (tokens & known) if known else {p for p in tokens
                                           if "/" in p or "." in p}


#: A markdown link or image, and a bare autolink. `detail` and `title` are
#: model-written and land in the review body as RAW MARKDOWN, so these are the
#: constructs that turn model text into something a reader can click.
_MD_LINK = re.compile(r"(!?)\[([^\]]*)\]\(\s*<?([^)\s]*)[^)]*\)")
_MD_AUTOLINK = re.compile(r"<((?:https?|ftp)://[^>\s]+)>")


#: A bare URL, with its immediate neighbours captured so an already-backticked
#: one is left alone. Trailing punctuation is excluded from the match so a URL
#: ending a sentence does not swallow the full stop.
_BARE_URL = re.compile(r"(`?)((?:https?|ftp)://[^\s`<>\]]*[^\s`<>\].,;:!?)])(`?)")


def _bare(url):
    """Backticks inside a URL would close the span we are about to open."""
    return url.replace("`", "")


def _defang_links(text):
    """Neutralise clickable markdown in model-written prose.

    `render` emits `detail` and `title` as raw markdown, so a link the model
    writes becomes a live link posted under this bot's identity. That is a
    phishing surface: the text is paraphrased from a PR's diff, which its author
    controls, and readers trust the reviewer. Demonstrated for real — the review
    on infra#110 rendered `[click](https://attacker.invalid)` as a live anchor
    while describing a NARROWER version of the same bug in `fix`.

    DELIBERATELY NOT CODE-SPAN AWARE, after trying that first and measuring it.
    The obvious design preserves backticked text and defangs only the prose
    between spans. It does not hold: reproducing CommonMark's span pairing means
    matching the renderer exactly, and where the two disagree the escaper has a
    bypass. Verified against GitHub's own /markdown endpoint — a span-aware
    version left the infra#110 payload rendering as a live anchor, because
    earlier backtick runs in the same paragraph shift how the runs pair.

    A blanket rewrite costs almost nothing, because the link pattern needs the
    literal `](` sequence: `dict["key"]` and `items[0]` do not match and survive
    untouched inside or outside a span. What it does change is a link written
    INSIDE a code span, which renders as literal text either way — cosmetic, and
    the safe direction to be wrong in.

    The URL is kept as plain text in parentheses. Citing a doc URL is legitimate;
    the reader can still read it, they just cannot click it from a message they
    did not author.
    """
    text = _MD_LINK.sub(
        lambda m: f"{m.group(2)} (`{_bare(m.group(3))}`)" if m.group(3) else m.group(2),
        text)
    text = _MD_AUTOLINK.sub(lambda m: f"`{_bare(m.group(1))}`", text)
    # A URL left as PLAIN text is not defanged — GFM autolinks bare URLs, and
    # greedily: the first attempt here emitted `click (https://…)` and GitHub
    # turned the whole tail into one anchor, `https://attacker.invalid)\n```\nx=2`.
    # Backticks are what actually stop it, because a code span never autolinks.
    # Only wrap a URL that is not already adjacent to one, which is a cheap local
    # check rather than another attempt to model span pairing.
    return _BARE_URL.sub(
        lambda m: m.group(0) if m.group(1) or m.group(3) else f"`{_bare(m.group(2))}`",
        text)


#: A repo path, restricted hard enough that the result cannot break out of the
#: markdown link it goes into. `file` is MODEL-WRITTEN, so a `](` in it would
#: end the link early and let the rest render as live markdown under this bot's
#: name — the same class of hole `_defang_links` exists for. Every character
#: that survives here is also URL-safe, so the href needs no escaping.
_SAFE_PATH = re.compile(r"[A-Za-z0-9._/-]+")


def _code_span(text):
    """Wrap model-written text in a code span it cannot close early.

    A backtick in the text ends the span and everything after it renders as live
    markdown. MEASURED through GitHub's `/markdown`, with a path the model
    controls:

        `a.py](https://attacker.invalid) [x:3`   -> <code>…</code>, inert
        `a.py`](https://attacker.invalid)`:3`    -> a real <a href> to the host

    So the span is a real defence, but only while it stays intact. CommonMark
    closes it on the first backtick run of EQUAL length, so use one longer; the
    spaces are stripped by the renderer and stop a leading or trailing backtick
    in the text from fusing with the fence.
    """
    text = str(text)
    run = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence, pad = "`" * (run + 1), (" " if run else "")
    return f"{fence}{pad}{text}{pad}{fence}"


def _where_link(repo, path, line, head_sha):
    """`path:line` as a link to the exact blob the reviewer read.

    A review names files it never links to, so following one up means copying a
    path and hunting for it. Pinned to `head_sha` rather than a branch, for the
    same reason the footer names the commit: a link to `main` drifts, and would
    point at code that does not match the finding as soon as anything merges.

    FALLS BACK TO A PLAIN CODE SPAN whenever the link cannot be built honestly —
    no repo, no sha, no path, or a path this cannot vouch for. A wrong link is
    worse than none: it sends the reader somewhere confident and incorrect.
    """
    # A DETERMINISTIC, PR-LEVEL finding (the title names no ticket; an
    # agent-written commit links no session) has no file and no line, and there
    # is nothing dishonest about saying so. Rendering it as `?` implied the
    # reviewer had lost track of where it was.
    if not str(path or "").strip():
        return "_the pull request_"
    where = str(path or "?").strip()
    line = str(line or "").strip()
    # ASCII ONLY, not `.isdigit()` — and not `.isdecimal()` either. Both return
    # True for non-ASCII digits ('٣' passes both, '²' passes isdigit), which
    # would put raw non-ASCII in the href fragment and produce `#L٣`: a link
    # that goes nowhere, which is the one thing this function promises not to
    # emit. The path is allowlisted to ASCII; the line was the only value that
    # was not. The AI review's 🔵 on the PR that added this.
    if re.fullmatch(r"[0-9]+", line):
        where += f":{line}"
    else:
        line = ""
    clean = str(path or "").strip().lstrip("/")
    if not (repo and head_sha and clean
            and _SAFE_PATH.fullmatch(clean)
            and ".." not in clean.split("/")):
        return _code_span(where)
    anchor = f"#L{line}" if line else ""
    url = f"https://github.com/{ORG}/{repo}/blob/{head_sha}/{clean}{anchor}"
    # `where` passed _SAFE_PATH, so it carries no backtick and the plain span
    # inside the link text cannot break out.
    return f"[`{where}`]({url})"


def _unescape_backticks(text):
    """The model escapes backticks as if writing a shell or JS string, and GitHub
    renders `\\`` literally — so a finding that quotes code arrives with visible
    backslashes through the one thing it most needs to show. Seen on infra#106.

    One copy, used by both `detail` and `fix`. It was briefly two, which is how
    the pair drifts: the next escape the model invents gets handled in whichever
    site the fixer happened to be reading.
    """
    return str(text or "").replace("\\`", "`")


def _fence_for(body):
    """A fence long enough that `body` cannot close it.

    CommonMark closes a fenced block on the first run of backticks at least as
    long as the opening fence, so three backticks inside `fix` end the block
    early and everything after renders as LIVE MARKDOWN under this bot's name —
    links and images included. `fix` is derived from a PR's diff, which its
    author controls, so that is reachable rather than theoretical.

    The language token is allowlisted for the same reason; this is the content
    side of the same boundary, which the allowlist alone did not cover.
    """
    longest = max((len(m) for m in re.findall(r"`+", body)), default=0)
    return "`" * max(3, longest + 1)


#: Languages we will echo into a fenced block. An unknown value becomes a bare
#: fence rather than being interpolated — the model picks this string, and it
#: lands inside markdown the bot posts, so it is not allowed to invent syntax.
#: How many lines of `fix` survive rendering. The prompt asks for two.
FIX_SKETCH_LINES = 4

FIX_LANGUAGES = {
    "python", "py", "javascript", "js", "typescript", "ts", "tsx", "jsx",
    "json", "yaml", "yml", "bash", "sh", "swift", "go", "sql", "diff",
    "html", "css", "toml", "ini", "mjs", "cjs",
}


def _fix_block(finding):
    """The proposed change, fenced, with whether the model actually checked it.

    Two things are load-bearing here.

    The fence LANGUAGE comes from an allowlist. `fix_language` is model-written
    and lands in markdown this bot posts under its own name; an arbitrary string
    after the backticks is the model authoring markup rather than content. An
    unknown value degrades to a bare fence, which renders fine.

    The VERIFIED flag is rendered even when true, because the useful signal is
    the contrast. This reviewer proposed `generation_config` for a key that the
    SDK calls `config` (slack-app#341) and argued it confidently; the fix read
    exactly like a correct one. An author who cannot tell "I opened the file"
    from "I recall how this library works" has to re-derive every fix, which is
    the cost this block exists to remove.

    Absent or empty `fix` renders nothing at all. A finding without a remedy is
    still a finding — that is the standing rule and this does not overrule it.
    """
    fix = _unescape_backticks(finding.get("fix")).strip()
    if not fix:
        return []
    # A SKETCH, CAPPED. The prompt asks for two lines; a model that ignores that
    # and pastes a function body re-creates the truncation this shape exists to
    # avoid, and buries the direction inside code the author has to read anyway.
    lines = fix.splitlines()
    if len(lines) > FIX_SKETCH_LINES:
        fix = "\n".join(lines[:FIX_SKETCH_LINES]) + "\n…"
    lang = str(finding.get("fix_language") or "").strip().lower()
    if lang not in FIX_LANGUAGES:
        lang = ""
    verified = finding.get("fix_verified") is True
    label = ("**Suggested direction** — the named symbols were checked at this head"
             if verified else
             "**Suggested direction** — NOT checked against the code; confirm before applying")
    fence = _fence_for(fix)
    return [label, f"{fence}{lang}", fix, fence, ""]


def _unchecked_consumers_note(repo, wire_fields):
    """Say that the review could not speak for other repositories.

    THE REVIEWER HAS ONE REPO. It is cloned into a checkout of the PR's repo and
    nothing else, so a field that other services or clients branch on is
    reviewed from one side only. That is invisible in the output: a clean review
    of a wire change reads exactly like a clean review of an internal one.

    Real case, slack-app#363. The PR changed how "has this program been decided"
    is represented, around `unspecified_keys`. `browser-extension` branches on
    that field in its checkout CTA — 34 references, with tests pinning both the
    empty and non-empty cases — and the reviewer could not see any of it. It
    posted findings on the slack-app side and said nothing about the consumer,
    because it had no way to know one existed.

    This does not fix that; nothing here can read another repo. It makes the gap
    VISIBLE, which is the same move as `fix_verified`, the truncation note, and
    naming the commit that was read: the review states what it did not check
    instead of leaving silence to be read as coverage.
    """
    if not wire_fields:
        return ""
    names = ", ".join(_code_span(f) for f in wire_fields)
    return (f" It read only `{repo or 'this repo'}`, and {names} "
            f"{'cross' if len(wire_fields) > 1 else 'crosses'} a wire boundary — "
            "consumers in other repositories were NOT checked.")


def _changes_unseen_note():
    """Why a clean review is not an approval when the diff did not fit.

    The files were read — that is why there is no unreviewed-files note — but
    `read_file` returns the HEAD version, and their patches were never shown.
    Reading what the code says now is not seeing what the change did to it.
    """
    return ("> **⚠️ Not an approval.** Some changed files did not fit the diff "
            "budget. The agent opened them in the checkout, so nothing went "
            "unlooked-at — but it saw them AS THEY NOW STAND, not the changes "
            "made to them. A clean result on that basis is worth reading and "
            "is not an approval.\n\n")


def _unreviewed_files_note(excluded, oversized=()):
    """Name the files this review did not read. Loud, and first.

    Not a footer: a person deciding whether to merge needs to see it before the
    findings, because "no findings" means something different when fifteen
    files were never opened.

    THE LIST IS FOR A HUMAN, not for a re-request. Telling the author to ask
    for a follow-up review was advice that could not work — the follow-up runs
    the same budget and cuts the same files — and on caeli-marketing#240 it
    produced exactly that loop: five files cut on every round, a follow-up
    requested, the identical caveat back. What clears it is splitting the PR
    or giving the reviewer more passes, so that is what it says.
    """
    if not excluded:
        return ""
    shown = [_code_span(p) for p in excluded[:30]]
    more = f", and {len(excluded) - 30} more" if len(excluded) > 30 else ""
    return (f"> **⚠️ Partial review — {len(excluded)} changed file(s) were NOT "
            f"opened** (they did not fit the diff budget and the agent did not "
            f"read them): {', '.join(shown)}{more}.\n"
            f"> This is not an approval of those files. ADVICE THAT WORKS: a "
            f"follow-up review of the same PR cuts the same files again — the "
            f"budget is the same one — so {_which_knob(excluded, oversized)}"
            f"\n\n")


def _which_knob(excluded, oversized):
    """Name the setting that would actually have shown these files.

    TWO DIFFERENT CEILINGS, and pointing at the wrong one is advice the reader
    can follow to no effect — which is the failure the sentence above was
    rewritten to stop. A file past the PASS budget needs another pass; a file
    over `MAX_FILE_DIFF` is too big for any pass, and raising `MAX_PASSES`
    would not move it by a byte. Found by this reviewer on the PR that added
    the second ceiling: the fix for unactionable advice was reused verbatim one
    branch over, where it became unactionable again.
    """
    big = [p for p in excluded if p in set(oversized or ())]
    if big and len(big) == len(excluded):
        return (f"split the file(s), or raise `REVIEW_MAX_FILE_DIFF` (currently "
                f"{MAX_FILE_DIFF:,}) for this repo — they are larger than any "
                f"one review pass, so more passes would not reach them.")
    if big:
        return (f"split the PR, and note that {', '.join(_code_span(p) for p in big[:5])} "
                f"{'is' if len(big) == 1 else 'are'} over `REVIEW_MAX_FILE_DIFF` "
                f"({MAX_FILE_DIFF:,}) rather than merely past the pass budget "
                f"(`REVIEW_MAX_PASSES`, {MAX_PASSES}).")
    return (f"split the PR, or raise `REVIEW_MAX_PASSES` (currently "
            f"{MAX_PASSES}) for this repo.")


def render(findings, truncated, skipped, head_sha="", repo="", diff="",
           wire_fields=(), excluded=(), oversized=()):
    findings.sort(key=lambda f: RANK[normalize_severity(f.get("severity"))])
    lines = ["### AI review", "", _unreviewed_files_note(excluded, oversized)]
    for f in findings[:MAX_FINDINGS]:
        sev = normalize_severity(f.get("severity"))
        where = _where_link(repo, f.get("file"), f.get("line"), head_sha)
        # The model escapes backticks as if writing a shell or JS string, and
        # GitHub renders `\\`` literally — so a finding that quotes code arrives
        # with visible backslashes through the one thing it most needs to show.
        # Seen on infra#106, where every code span in the review was `\\`${X}\\``.
        detail = _finding_detail(f)
        title = _finding_title(f)
        lines += [f"{ICON[sev]} **{title}** — {where}", detail, ""]
        lines += _fix_block(f)
    if len(findings) > MAX_FINDINGS:
        lines.append(f"_…and {len(findings) - MAX_FINDINGS} more, not shown._")
    notes = []
    if truncated:
        notes.append("some changed files were over the diff budget and are "
                     "named above")
    if skipped:
        notes.append(f"{skipped} generated/binary files skipped")
    if _CURRENT.get("answer_shortened"):
        # The retry after a truncated answer tells the model to keep "the
        # findings you are most confident in" — a licence to drop some. The
        # reader is told, the way a partial review names its unread files.
        notes.append("the model's answer overran its output budget once and "
                     "was re-asked shorter, so this list may be incomplete")
    lines.append("")
    # NAME THE COMMIT THAT WAS ACTUALLY READ.
    #
    # GitHub stamps a review's `commit_id` with the head at POST time, not at
    # read time, so a push that lands mid-run silently re-attributes the review
    # to code it never saw. Measured on slack-app#348: the agent checked out
    # a0d780b at 22:24:38, a push landed, and the review posted at 22:26:53 was
    # recorded against fa9b51f. Every finding was correct for a0d780b and read
    # as flatly wrong against fa9b51f — including one asserting a fix was
    # missing that was, by then, present.
    #
    # There is no way to stop the race; a reviewer necessarily reads a snapshot.
    # What is fixable is the silence about which snapshot. Saying it here makes
    # a stale review self-evident instead of looking like a bad finding.
    read_at = f" It read `{head_sha[:7]}`." if head_sha else ""
    lines.append(f"_Automated review — agentic-review{_version_phrase()} "
                 f"({llm.model_label()}) with "
                 "read access to the repository at this PR's head." + read_at + " It did not run the tests"
                 + ("; " + ", ".join(notes) if notes else "") + "."
                 + _unchecked_consumers_note(repo, wire_fields) + "_")
    if diff:
        lines.append("")
        lines.append(_DIFF_MARK.format(fp=_diff_fp(diff)))
    return "\n".join(lines)


#: `{head}` is filled by `approval_body`. It matters MORE here than on the
#: findings path: an approval unblocks a merge, so a review silently
#: re-attributed to code it never read does its worst on the one verdict that
#: carries authority. GitHub's own staleness UI does not help — it flags a
#: review when the head moves AFTER posting, and the mid-run case is stamped
#: against the NEW head, so it renders as a current, genuine approval.
APPROVAL = (
    "### AI review — no findings\n\n"
    "Reviewed for correctness, security, data integrity, duplication, consistency "
    "with CLAUDE.md, and test coverage — with read access to the repository, not "
    "just the diff.\n\n"
    "**What this approval is.** An agent read the change at `{head}`, explored the "
    "code around it, and found no defect it could point at. It did NOT run the "
    "tests or open the app, and it stopped looking when it was satisfied — so this "
    "is a competent second pair of eyes, not proof the change is safe to ship."
    "{version}")


def approval_body(head_sha="", repo="", wire_fields=(), diff="", excluded=(),
                  oversized=()):
    """APPROVAL with the commit it read, or without the claim if we cannot say.

    Same rule as the findings footer: absent beats wrong. A `{head}` left
    unfilled would render a literal brace to the author, and a blank one would
    assert a commit of "".
    """
    # WHICH REVIEWER SAID SO. `{version}` renders as " It was agentic-review at
    # `abc1234`." or as nothing — the same absent-beats-wrong rule as `{head}`.
    version = (f" It was agentic-review{_version_phrase()}."
               if reviewer_version() else "")
    body = (APPROVAL.replace(" at `{head}`", "").format(version=version)
            if not head_sha
            else APPROVAL.format(head=head_sha[:7], version=version))
    if excluded:
        # The heading says "no findings"; the note says in what. Both true.
        body = _unreviewed_files_note(excluded, oversized) + body
    # THE APPROVAL IS WHERE THIS MATTERS MOST. It is the verdict that unblocks a
    # merge, so a clean result on a change other repos consume is exactly the
    # one that should not read as full coverage.
    return (body + _unchecked_consumers_note(repo, wire_fields)
            + ("\n\n" + _DIFF_MARK.format(fp=_diff_fp(diff)) if diff else ""))



#: Fingerprint of the diff a review actually read, carried in its own body.
#:
#: An update-branch moves the head SHA without changing the PR's own diff, so a
#: SHA comparison alone cannot tell "new work" from "the base moved underneath
#: me". This is invisible in rendered markdown and absent from older reviews,
#: which simply means those fall through and get reviewed — the safe direction.
_DIFF_MARK = "<!-- caeli-review diff:{fp} -->"


def _diff_fp(diff):
    """A fingerprint of WHAT changed, independent of the order files arrive in.

    `pr_diff` packs source before tests, and packing order is a property of the
    reviewer, not of the pull request — a reviewer that reorders its input must
    not mistake that for the author having pushed. Hashing per-file blobs in
    sorted order means the same set of changes always fingerprints the same,
    whatever order they were shown in.
    """
    # Split at LINE STARTS so every blob keeps its `diff --git` header — a
    # `split("\ndiff --git ")` strips the prefix from all but the first, and
    # the same file then canonicalises differently depending on its position,
    # which is the exact order-dependence this exists to remove.
    blobs = [b for b in re.split(r"(?m)^(?=diff --git )", diff) if b.strip()]
    canonical = "\n".join(sorted(b.strip() for b in blobs))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _someone_replied_since(repo, pr, when):
    """Has anyone said anything since our last review at `when`?

    THE DISAGREEMENT PATH. `_already_reviewed` exists so a re-request on an
    unchanged commit does not re-run minutes of work for the same answer. But
    that also removed the only way to argue with a finding: an author who
    replies "this is deliberate, here is why" and asks for another look got
    silence, because the commit had not changed. Pushing an empty commit was
    the only remaining lever, which is a terrible thing to have to know.

    So a re-request is honoured whenever there is something new to read. The
    same FOUR endpoints `conversation()` already reads, because those are the
    places a rebuttal actually lands — a top-level comment, a reply under a
    diff line, another review, or a commit message.
    """
    if not when:
        return False
    newest = ""
    # FOUR endpoints, matching `conversation()`. I wrote "three" in the commit
    # and in CLAUDE.md and dropped the one its own docstring calls "the FOURTH,
    # and on some PRs the ONLY one": an author who cannot comment as the repo
    # owner answers in a COMMIT MESSAGE (measured on caeli-marketing#182 and
    # tests#291, where every rebuttal across five rounds lived there). Reading
    # the other three and not that one leaves those authors with no way to argue
    # at all — which is the precise failure this function was added to end.
    for base in (f"/repos/{ORG}/{repo}/issues/{pr}/comments",
                 f"/repos/{ORG}/{repo}/pulls/{pr}/comments",
                 f"/repos/{ORG}/{repo}/pulls/{pr}/reviews",
                 f"/repos/{ORG}/{repo}/pulls/{pr}/commits"):
        # PAGED, because `per_page=100` is a ceiling and not pagination: these
        # return OLDEST-first (measured on infra#134, whose /commits page starts
        # at 16:17 and ends at 00:30 the next day), so the rebuttal this guard
        # exists to find is on the LAST page. `_paged` owns the mechanics; what
        # stays here is the per-item filtering, which differs by endpoint.
        try:
            items = _paged(base)
        except Exception as e:  # noqa: BLE001 — unanswerable means "no reply"
            print(f"[pr-review] could not read {base.rsplit('/', 1)[-1]}: "
                  f"{type(e).__name__}")
            continue
        # TRUNCATED MEANS THE NEWEST ARE MISSING, and the newest is where a
        # rebuttal lands — these endpoints are oldest-first. Computing `newest`
        # from what survived would answer "nobody replied" about a thread whose
        # reply was simply not fetched, and the caller SKIPS the review on that
        # answer. A review that never happens is the worst outcome this module
        # has, so the unanswerable case says "something was said" and pays for
        # a review instead (SCRUM-1265).
        # BEFORE THE PER-ITEM FILTER, DELIBERATELY. The filter below answers
        # about items we HAVE; truncation is about the ones we do NOT. "Every
        # surviving non-ours item is old" says nothing at all about the newest
        # items that were never fetched, and those are the likeliest to be the
        # reply. Asked and answered on the PR that added this.
        if getattr(items, "truncated", False):
            print(f"[pr-review] {base.rsplit('/', 1)[-1]} was truncated — "
                  "assuming a reply rather than skipping the review")
            return True
        for c in items:
            if base.endswith("/commits"):
                # A MERGE COMMIT IS NOT A REPLY. update-branch is a
                # `synchronize` whose merge commit has two parents and a
                # prose body, so counting it would make every update-branch
                # look like an argument and defeat the same-diff skip this
                # guard was built around. Only a single-parent commit — the
                # answer-only commit — counts.
                if len(c.get("parents") or []) > 1:
                    continue
                d = c.get("commit") or {}
                who = ((c.get("author") or {}).get("login")
                       or (d.get("author") or {}).get("name") or "")
                if who == _me() or not (d.get("message") or "").strip():
                    continue
                newest = max(newest, (d.get("author") or {}).get("date") or "")
                continue
            # OUR OWN posts do not count. The last review is by definition
            # newer than the one before it, so counting ours would make
            # every re-request look like a fresh argument and defeat the
            # guard entirely.
            if (c.get("user") or {}).get("login") == _me():
                continue
            newest = max(newest, c.get("submitted_at") or c.get("created_at") or "")
    return bool(newest and newest > when)


#: The titles of the deterministic findings whose INPUT is not the diff. A
#: fix to one of these changes nothing the skip logic fingerprints — the PR
#: title is not in the diff, and a commit-message trailer changes the SHA but
#: not the diff — so without this the finding could never be cleared by
#: anything the author does. browser-extension#362: title fixed one minute
#: after the review, three later runs, all skipped as "this exact commit
#: already has a review", stale 🟡 forever.
#: The board status is in the same position: moving the ticket changes neither
#: the commit nor the diff.
_METADATA_FINDINGS = ("PR title does not name a ticket",
                      "agent-written commit with no session link",
                      "ticket not moved to In Progress")


def _fetch_or_unchanged(key):
    """`tracker.fetch`, except an unreadable ticket is presumed UNMOVED.

    Here the question is "has the finding been fixed?", not "should it be
    raised?" — and `fetch` returns None for a tracker outage exactly as it does
    for a ticket it cannot see. Read as "no finding", a Jira blip on a
    re-request counted as the fix, re-ran the review and posted it clean for a
    ticket nobody moved. No evidence of a fix is not a fix.

    A tracker that is NOT CONFIGURED is different: it will never answer, so the
    finding could never clear by moving the ticket — only by a push, the dead
    end browser-extension#362 removed. That case returns the real None.
    """
    t = tracker.fetch(key)
    if t is None and tracker.available():
        return {"status": "unreadable", "status_category": "new"}
    return t


SECRETS_CLEARED = ("The secret scan no longer finds a secret in this pull "
                   "request's commits.")


def _secret_findings(repo, pr, meta):
    """`(findings, note)` for secrets added by any commit (see `secret_scan`).

    Findings are None when nothing was scanned, which is not the same as clean.
    The note is for the posted review: a scan that was tried and fell short must
    not read as one that passed.
    """
    if not secret_scan.enabled():
        print("  secret scan: off (gitleaks is not installed, or disabled)")
        return None, ""
    note = ""
    try:
        shas = [c["sha"] for c in _paged(f"/repos/{ORG}/{repo}/pulls/{pr}/commits")]
        # GitHub lists at most 250 commits of a pull request.
        if len(shas) < (meta.get("commits") or 0):
            note = (f"Only {len(shas)} of {meta['commits']} commits were scanned "
                    "for secrets: GitHub lists no more.")
            print(f"  secret scan: {note}", flush=True)
        try:
            config = gh(f"/repos/{ORG}/{repo}/contents/.gitleaks.toml"
                        f"?ref={meta['base']['sha']}",
                        accept="application/vnd.github.raw+json")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            config = secret_scan.shared_config()
        with secret_scan.fetch(f"https://github.com/{ORG}/{repo}.git",
                               meta["head"]["sha"],
                               max(len(shas), meta.get("commits") or 0) + 1,
                               _git_env()) as git_dir:
            found = secret_scan.scan(git_dir, shas, config)
    except Exception as e:  # noqa: BLE001 — optional unless the operator says not
        if SECRET_SCAN == "required":
            if isinstance(e, ReviewError):
                raise
            raise ReviewError(f"secret scan: {type(e).__name__}: {e}") from e
        print(f"  secret scan did not run: {type(e).__name__}: {e}", flush=True)
        return None, ("The commits were NOT scanned for secrets: the scan failed "
                      f"({type(e).__name__}).")
    print(f"  secret scan: {len(shas)} commit(s), {len(found)} finding(s)", flush=True)
    return found, note


def _secret_blocks_to_clear(revs, scanned):
    """Our own live secret blocks, which a clean scan has just answered.

    `_dismiss_stale_block` leaves them while the head is where it was, because a
    model that changes its mind is not a fix. This is not a model: the same
    commit scans clean when the value has been allowed on the base.

    RAISES when nothing was scanned, whether the scan failed or gitleaks is no
    longer installed. Going on could end in an approval, which clears the block
    on GitHub's side with nobody having looked for the secret. The message names
    the ways out, so this is a stop and not a trap.
    """
    me = _me()
    blocks = [r["id"] for r in revs
              if me and (r.get("user") or {}).get("login") == me
              and r.get("state") == "CHANGES_REQUESTED"
              and f"**{secret_scan.TITLE}**" in (r.get("body") or "")]
    if blocks and not scanned and SECRET_SCAN != "0":
        raise ReviewError(
            "a secret was reported on this PR and its commits could not be scanned "
            "again, so the block stays. Install or fix gitleaks and re-run, dismiss "
            "that review by hand, or turn the scan off with REVIEW_SECRET_SCAN=0")
    return blocks


def _dismiss_secret_blocks(repo, pr, blocks):
    """AFTER the new review is posted, for the reason `post_review` gives: a run
    that dies in between must leave the block standing."""
    for rid in blocks:
        if os.environ.get("DRY"):
            print(f"  DRY: would dismiss our own secret block ({rid})")
            continue
        try:
            gh(f"/repos/{ORG}/{repo}/pulls/{pr}/reviews/{rid}/dismissals",
               method="PUT", body={"message": SECRETS_CLEARED, "event": "DISMISS"})
            print(f"  dismissed our own secret block ({rid})")
        except Exception as e:  # noqa: BLE001 — best effort: the block just stays
            print(f"[pr-review] could not dismiss review {rid}: "
                  f"{type(e).__name__}")


def _last_review_was_a_secret_block(revs):
    me = _me()
    mine = [r for r in revs if (r.get("user") or {}).get("login") == me] if me else []
    return bool(mine) and f"**{secret_scan.TITLE}**" in (mine[-1].get("body") or "")


def _block_on_secrets(repo, pr, meta, leaks, revs, scan_note=""):
    """Post the secrets and stop: the diff must not reach a model.

    NO DIFF FINGERPRINT in the body. Rewriting the branch to drop a key that was
    added and later deleted leaves the final diff identical, and the
    diff-unchanged skip would then never look again.
    """
    head = meta["head"]["sha"]
    me = _me()
    mine = [r for r in revs if (r.get("user") or {}).get("login") == me] if me else []
    if mine and _last_review_was_a_secret_block(revs) and _reviewed_this_head(mine[-1], head):
        print("secrets already reported at this commit")
        return
    body = (render(leaks, False, 0, head_sha=head, repo=repo)
            + "\n\n_The rest of this change was not reviewed: it contains a "
            "secret, so it was not sent to the model._" + scan_note)
    if os.environ.get("DRY"):
        print(f"--- would post REQUEST_CHANGES ---\n{body}")
        return
    event = post_review(repo, pr, "REQUEST_CHANGES", body, head_sha=head)
    _write_step_summary(repo, pr, event, body)
    status.done(repo, head, event, f"{len(leaks)} secret(s) committed")
    print(f"{event}: {len(leaks)} secret(s) committed; the model was not asked")


def _metadata_findings_now(title, commits, body):
    return {f["title"].split(" (")[0] for f in
            checks.ticket_in_title(title)
            + checks.ticket_not_started(title, _fetch_or_unchanged)
            + checks.agent_session_url(commits, body)}


def _already_reviewed(repo, pr, head_sha, diff, title="", commits=(), body="",
                     revs=None):
    """Has this exact state already been reviewed? Returns a reason, or None.

    TWO WAYS NOTHING IS NEW, and both were costing a full agent run:

      1. SAME COMMIT. A re-request while a review already exists for this head
         re-runs minutes of work to produce the same answer — and because the
         group cancels in progress, a push plus a re-request seconds apart also
         leaves a CANCELLED check that reads as a failing one.
      2. SAME DIFF. Update-branch is a `synchronize`, so merging main into an
         approved PR triggered a full re-review of a diff that did not change.
         `merge-base(base, head)..head` is identical afterwards; only the SHA
         moved.
    
    A FAILED review posts nothing, so it leaves no review at that SHA and this
    correctly declines to skip — the re-request arrow still works, which is the
    property `_release_review_request` exists to protect.
    """
    revs = _reviews(repo, pr) if revs is None else revs
    # THE SAME RULE ONE LEVEL UP. Every skip below reasons from "our reviews",
    # and a truncated list is missing the NEWEST of them — so `last_at`, `last`
    # and the approved-at-this-commit test are all answering about a review
    # that may not be the last one. Reviewing again costs minutes; skipping
    # wrongly costs the review entirely (SCRUM-1265).
    if getattr(revs, "truncated", False):
        print("[pr-review] the review list was truncated — reviewing rather "
              "than skipping on a stale newest review")
        return None
    me = _me()
    mine = [r for r in revs if (r.get("user") or {}).get("login") == me] if me else []
    if not mine:
        return None
    # APPROVED AT THIS COMMIT: ONLY A NEW COMMIT RE-REVIEWS. Tingyi's rule,
    # 2026-09-02, after infra#156 was approved and then re-reviewed because a
    # comment landed. A reply is "something new" when there is a finding to
    # argue with; after an approval there is nothing to argue with, and a
    # re-look can only add noise to a verdict already given. An edit, a
    # comment, a re-request — none of them change the code the approval was
    # for. A new commit does, and `synchronize` brings it here as a new head.
    if any(r.get("state") == "APPROVED" and _reviewed_this_head(r, head_sha)
           for r in mine):
        return (f"approved at this commit ({head_sha[:7]}) — only a new "
                "commit is reviewed again")
    last_at = max((r.get("submitted_at") or "") for r in mine)
    if _someone_replied_since(repo, pr, last_at):
        print("[pr-review] someone has replied since the last review — "
              "reviewing again rather than skipping")
        return None
    last = mine[-1]
    # A METADATA FINDING THAT NO LONGER FIRES IS SOMETHING NEW. The two skips
    # below key on the commit and the diff, and neither moves when an author
    # fixes the PR title or adds a session trailer — so the finding that asked
    # for the fix could never be cleared by making it. Re-evaluate those checks
    # on the current metadata: if the last review raised one and it is now
    # satisfied, that is exactly the re-review the author was told to expect.
    posted = [m for m in _METADATA_FINDINGS if m in (last.get("body") or "")]
    if posted:
        now = _metadata_findings_now(title, commits, body)
        cleared = [m for m in posted if not any(m in n for n in now)]
        if cleared:
            print(f"[pr-review] metadata finding(s) since fixed: "
                  f"{'; '.join(cleared)} — reviewing again rather than skipping")
            return None
    # THE SHA IN THE BODY, NOT `commit_id`. A review posted while a push landed
    # is stamped with the NEW head although it read the old one; keying the skip
    # on the stamp meant that new commit was never reviewed by anything — it
    # arrived already marked as done.
    if any(_reviewed_this_head(r, head_sha) for r in mine):
        return f"this exact commit ({head_sha[:7]}) already has a review"
    want = _DIFF_MARK.format(fp=_diff_fp(diff))
    if want in (last.get("body") or ""):
        return (f"the diff is unchanged since {(last.get('commit_id') or '')[:7]} "
                "— the base moved, this PR's own changes did not")
    return None


def main():
    repo, pr = sys.argv[1], sys.argv[2]
    # BEFORE the first gh call. `_release_review_request` reads these on the way
    # out of ANY failure, and the earliest failures are the likeliest: the meta
    # fetch below is the first network call in the process, so a 5xx, an expired
    # token or a flaky DNS lookup lands here. Setting them later left exactly
    # that class releasing nothing and staying deadlocked — the state this
    # release exists to clear. Found by the AI review on the PR that added it.
    _CURRENT["repo"], _CURRENT["pr"] = repo, pr
    if not ORG:
        raise ReviewError("REVIEW_ORG is not set (and GITHUB_REPOSITORY is absent) "
                          "— the reviewer does not guess whose repository this is")
    llm.reset_usage()
    _CURRENT["wire_fields"] = []
    _CURRENT["stats"] = {}
    _CURRENT["answer_shortened"] = False
    _CURRENT["opened"] = set()
    _CURRENT["read_ranges"] = {}
    meta = json.loads(gh(f"/repos/{ORG}/{repo}/pulls/{pr}"))
    if meta.get("draft"):
        print("draft — not reviewing")
        return
    # Cheapest possible check, and it costs nothing: the meta is already here.
    # Catches a run that starts AFTER the merge — queued behind another review
    # on the single runner, or a `synchronize` that lands as the branch merges.
    if meta.get("merged") or meta.get("state") != "open":
        print(f"PR is {'merged' if meta.get('merged') else meta.get('state')} "
              "— nothing to review")
        return
    print(f"{repo}#{pr}: {meta.get('title', '')!r} by {meta['user']['login']} "
          f"@ {meta['head']['sha'][:12]}", flush=True)
    # Known from here, so a failure anywhere below can still mark the head —
    # the pending status itself waits until the nothing-new guard has passed.
    _CURRENT["head"] = meta["head"]["sha"]
    diff, excluded, skipped = pr_diff(repo, pr)
    # Files the PR touches: what the diff shows, what the budget cut, and what
    # was skipped as generated. Anything reasoning about "does the change touch
    # this file" needs all three or it will call a changed file untouched.
    # `skipped` is a count to everything that formats it and a path list to
    # this; a stub or an older caller may hand over a bare int, so ask.
    pr_paths = list(excluded or []) + (list(skipped)
                                       if isinstance(skipped, list) else [])
    # `getattr`, because a stub or an older caller hands over a plain string.
    overflow = list(getattr(diff, "overflow", ()) or ())
    # EVERY FILE for the questions about the pull request itself — which paths
    # it touches, and the fingerprint that decides whether anything changed.
    whole = getattr(diff, "full", "") or diff
    # THE FINGERPRINT COVERS THE LOCKFILE; THE CONTEXT DOES NOT. `whole` feeds
    # `_diff_paths` and the cross-reference names, and 40,000 lines of JSON
    # there would drown both — but the mark in the review body is what decides
    # "has anything changed since the last review", and a lockfile-only push on
    # top of an already-reviewed change is a change. Hashing only `whole` meant
    # that push was skipped and its lockfile findings thrown away
    # (SCRUM-1269, found by this reviewer).
    fingerprinted = whole + "".join(
        (getattr(diff, "lockfiles", None) or {}).values())
    truncated = bool(excluded)
    # BEFORE EVERY EXIT THAT POSTS, not just the model one. This used to sit
    # below the empty-diff return, so a lockfile-only pull request — the case
    # this whole check exists for — never consulted it and re-posted the same
    # finding on every re-request and every comment. A guard that runs after
    # one of the doors is not a guard (found by this reviewer).
    #
    # ONE fetch, two readers: the nothing-new guard and the since-list ask the
    # same endpoint the same question minutes apart.
    revs = _reviews(repo, pr)
    # BEFORE the nothing-new guard, which compares the final diff and the head:
    # neither moves when a secret is only in the history, or when the base's
    # allowlist changes.
    leaks, scan_note = _secret_findings(repo, pr, meta)
    scan_note = f"\n\n_{scan_note}_" if scan_note else ""
    if leaks:
        _block_on_secrets(repo, pr, meta, leaks, revs, scan_note)
        return
    cleared = _secret_blocks_to_clear(revs, scanned=leaks is not None)
    # A secret block read no code, so clearing one always owes a full review.
    nothing_new = None if _last_review_was_a_secret_block(revs) else _already_reviewed(
        repo, pr, meta["head"]["sha"], fingerprinted,
        title=meta.get("title") or "", commits=commit_messages(repo, pr),
        body=meta.get("body") or "", revs=revs)
    if nothing_new:
        print(f"nothing new to review: {nothing_new}")
        # A newer review of ours already stands, so this only retries a
        # dismissal that failed when that one was posted.
        _dismiss_secret_blocks(repo, pr, cleared)
        return

    # BEFORE THE EARLY RETURN, because the motivating case IS an empty diff.
    # caeli-marketing#243 changed an image and a `package-lock.json`: every
    # file skipped, nothing reviewable, and the lockfile check added for
    # exactly that pull request would never have run on it. Found by this
    # reviewer on the PR that added it (SCRUM-1269).
    lock_findings = checks.lockfile_changes(getattr(diff, "lockfiles", None))
    if not diff.strip():
        # "NOTHING TO REVIEW" AND "I DID NOT READ IT" ARE DIFFERENT SENTENCES,
        # and the size ceiling made the second one wear the first's clothes: a
        # PR whose every file is over `MAX_FILE_DIFF` leaves an empty diff, and
        # saying "no reviewable text in this change" about a 2 MB file somebody
        # deliberately committed is simply untrue. Found by this reviewer on the
        # PR that added the ceiling.
        if excluded or lock_findings:
            # ONE EXIT, BOTH FACTS. These were two branches and `excluded`
            # came first, so a PR with an over-ceiling file AND a lockfile
            # finding posted only the "too large" note and dropped the
            # dependency warning — the third placement bug on this change, and
            # the same shape as the other two: correct code behind a return
            # that fires first. `render` already prepends the unreviewed-files
            # note when given `excluded`, so one body carries both.
            if lock_findings:
                print(f"nothing reviewable, but {len(lock_findings)} lockfile "
                      f"finding(s)", flush=True)
            if excluded:
                print(f"nothing reviewed: {len(excluded)} file(s) over "
                      f"{MAX_FILE_DIFF:,} chars", flush=True)
            body = (render(lock_findings, False, skipped,
                           head_sha=meta["head"]["sha"], repo=repo,
                           diff=fingerprinted, excluded=list(excluded),
                           oversized=getattr(diff, "oversized", ()))
                    if lock_findings
                    else _unreviewed_files_note(list(excluded),
                                                getattr(diff, "oversized", ())))
            body += scan_note
            event = review_event(lock_findings) if lock_findings else "COMMENT"
            if os.environ.get("DRY"):
                # DRY's whole contract is that it prints what it WOULD do.
                # This path posted anyway — a second exit that reached GitHub
                # without passing the one guard (found by this reviewer).
                print(f"--- would post {event} ---\n{body}")
                return
            # `unread` IS EVERY EXCLUDED FILE HERE. This run read none of them,
            # so a block about any is one it cannot speak for — and without
            # this the dismissal saw an EMPTY unread set and cleared exactly
            # those blocks, which is the false-clean the guard exists to
            # prevent. Found by this reviewer on the PR that narrowed it.
            event = post_review(repo, pr, event, body,
                                head_sha=meta["head"]["sha"],
                                truncated=bool(excluded),
                                unread=list(excluded), pr_files=list(excluded))
            _dismiss_secret_blocks(repo, pr, cleared)
            status.done(repo, meta["head"]["sha"], event, ", ".join(filter(None, [
                f"{len(excluded)} file(s) too large to review" if excluded else "",
                f"{len(lock_findings)} lockfile finding(s)" if lock_findings else "",
            ])))
            return
        why = (f"{skipped} generated/binary file(s), nothing else changed"
               if skipped else "no reviewable text in this change")
        print(f"nothing reviewable ({why})")
        _dismiss_secret_blocks(repo, pr, cleared)
        # ON THE PR PAGE, not only in the log. This is the one exit that used to
        # leave no status at all, which reads as a reviewer that never ran.
        status.nothing_to_review(repo, meta["head"]["sha"], why)
        return
    print(f"  diff: {len(diff)} chars"
          + (f" (+{len(overflow)} more pass(es), {len(whole)} total)"
             if overflow else "")
          + (f", TRUNCATED at {MAX_PASSES} passes" if truncated else "")
          + (f", {skipped} generated file(s) skipped" if skipped else ""), flush=True)

    # ON THE PR PAGE from here on. The merge box shows only the newest run of
    # a workflow, and Copilot's automatic request starts a no-op one a second
    # after ours — so the page said "all checks have passed" five minutes into
    # a real review (2026-09-03). A status context is shown regardless; a dry
    # run sets nothing (`status.set_status` enforces that for every path).
    status.pending(repo, meta["head"]["sha"])

    # So `_run_agent` can ask whether anything is superseding it without every
    # caller threading the pair through.

    with tempfile.TemporaryDirectory() as work:
        checkout(repo, meta["head"]["sha"], work)
        print(f"  agent exploring the checkout (timeout {AGENT_TIMEOUT}s)…", flush=True)
        caveats = ""
        if excluded:
            # BY SHAPE, not just by name. A list of paths was something the
            # model could open and mostly did not; how long each file is and
            # what it declares is something it can DECIDE on.
            caveats += ctx.skeletons(work, excluded)
        if skipped:
            caveats += f"[{skipped} generated/binary files omitted]\n"
        changed = _diff_paths(whole)
        # THE PROMPT GETS THE EXPANDED DIFF; everything else keeps the canonical
        # one. `_diff_paths` and the `<!-- caeli-review diff:… -->` fingerprint
        # both read `diff`, and the fingerprint is what decides whether anything
        # has changed since the last review — expanding it would make every open
        # PR look freshly changed the first time this shipped.
        # BUILT ONCE, SHARED BY EVERY PASS. The tickets, linked PRs, CI results
        # and cross-references are properties of the change, not of one prompt —
        # and an identical prefix is what makes the extra passes nearly free in
        # prompt cache.
        context = build_context(repo, pr, meta, work, changed, whole, pr_paths)
        prior = conversation(repo, pr) + changed_since_last_review(
            repo, pr, meta["head"]["sha"],
            list(_diff_paths_with_deletions(whole)) + pr_paths, revs=revs)
        started = time.time()
        findings, withdrawn, unreached = [], [], []
        for n, part in enumerate([str(diff)] + overflow):
            if n and time.time() - started > PASS_DEADLINE:
                # THE JOB DIES AT 25 MINUTES AND POSTS NOTHING. A partial review
                # that names what it did not reach is worth more than a killed
                # one, so the remaining passes become the caveat instead.
                unreached += sorted(_diff_paths_with_deletions("\n".join(overflow[n - 1:])))
                print(f"  {len(unreached)} file(s) left unreviewed: "
                      f"{int(time.time() - started)}s spent, deadline "
                      f"{PASS_DEADLINE}s", flush=True)
                break
            if n:
                print(f"  pass {n + 1} of {len(overflow) + 1}: "
                      f"{len(part)} chars the first pass had no room for",
                      flush=True)
            prompt, shown = build_prompt(
                repo, work, part,
                caveats=caveats + _other_passes_note(n, [str(diff)] + overflow),
                context=context, prior=prior)
            found = review_findings(prompt, work, repo)
            # BEFORE the revision, so the revision judges the whole set — a
            # finding the second look adds deserves the same scrutiny as one
            # the pass made, and revising first would leave it unjudged.
            found = found + _look_again(found, work, repo, shown)
            # ONE pass that drops, corrects and adds — against the conversation
            # that already read the code, so it costs a single call and no
            # traversal. PER PASS, because it resumes that pass's conversation:
            # revising pass one's findings inside pass three's would ask a model
            # about code it never saw.
            found, dropped = _revise(found, work, repo)
            findings += found
            withdrawn += dropped
        findings = _dedupe_findings(findings)
        excluded = list(excluded or []) + [p for p in unreached
                                           if p not in (excluded or [])]
        pr_paths = list(pr_paths or []) + [p for p in unreached
                                          if p not in (pr_paths or [])]
        truncated = bool(excluded)
        # After the agent's, so the model never sees them and cannot be
        # influenced into repeating or contradicting one.
        findings += checks.run_all(work, changed, title=meta.get("title") or "",
                                   commits=commit_messages(repo, pr),
                                   pr_body=meta.get("body") or "", diff=whole,
                                   fetch_ticket=tracker.fetch,
                                   # Skipped for the model, read here: nobody
                                   # else looks at a lockfile at all.
                                   # Already computed before the early
                                   # return; `run_all` re-deriving them would
                                   # double every lockfile finding.
                                   lockfiles=None) + lock_findings

    # UNREVIEWED MEANS UNOPENED. The agent can read anything in the checkout,
    # so a file the diff had no room for is not unreviewed if the agent went
    # and read it — only the ones it never touched deserve the caveat.
    # Every pass, normalised the same way the loop records them.
    opened = _CURRENT.get("opened") or set()
    unopened = [p for p in (excluded or [])
                if os.path.normpath(p) not in opened]
    if excluded and len(unopened) < len(excluded):
        print(f"  the agent opened {len(excluded) - len(unopened)} of "
              f"{len(excluded)} file(s) the diff could not show", flush=True)
    # THREE DIFFERENT QUESTIONS, AND THEY WERE RIDING ON ONE FLAG.
    #
    #   · the caveat asks "which files did nobody look at" — `unopened`;
    #   · the stale-block dismissal asks "is the old finding still in the
    #     code" — answerable from the file AT HEAD, so `unopened` again;
    #   · the approval cap asks "did this review see every CHANGE" — and
    #     `read_file` shows the head version, not the diff. An agent that
    #     read an excluded file knows what the code says and not what the
    #     change did to it, so this one stays keyed on `excluded`.
    #
    # Collapsing the third into the first would let a review approve changes
    # it never saw, which is the exact overclaim the cap exists to prevent.
    # Found by this reviewer, on this PR.
    truncated = bool(unopened)
    saw_every_change = not excluded

    head_sha = meta["head"]["sha"]
    wire_fields = _CURRENT.get("wire_fields") or []
    # `whole`, NOT the first pass. The mark written into the body is what
    # `_already_reviewed` recomputes and compares on the next run, and it hashes
    # `whole` — so writing a first-pass fingerprint here made the two disagree
    # on every multi-pass PR, and the "the base moved, this PR's own changes did
    # not" skip could never fire: every update-branch paid for a full multi-pass
    # review. Found by this reviewer on its own PR.
    # DEMOTED HERE TOO, so the log line and the commit status report the
    # severities that were POSTED. `_finalize_review` does this as well — it
    # has to, so no caller can post a blocking claim about an unread file — but
    # it rebinds only its own local, so a run that posted a 🔵 still printed
    # "1 high" and set a status to match. The status is what a reader sees
    # without opening the PR. Idempotent: the second pass sees `low` and
    # changes nothing.
    findings, _ = _demote_unread_claims(findings, unopened)
    body, event = _finalize_review(findings, withdrawn, truncated, skipped,
                                   head_sha=head_sha, repo=repo,
                                   wire_fields=wire_fields, diff=fingerprinted,
                                   excluded=unopened,
                                   saw_every_change=saw_every_change,
                                   # `whole` is a plain string by the time it
                                   # gets here, so the attribute has to travel
                                   # separately — losing it is what made the
                                   # MIXED case keep the wrong advice while a
                                   # helper-level test said otherwise.
                                   oversized=getattr(diff, "oversized", ()))
    body += scan_note

    # LAST CHECK BEFORE POSTING. The agent poll aborts a review whose PR merges
    # mid-run, but the window between the agent finishing and the POST is not
    # covered by it — and a review landing on a merged PR is noise nobody reads.
    gone = _pr_is_gone(repo, pr)
    if gone:
        raise PRClosed(f"the PR was {gone} before the review could be posted")

    # BEFORE the DRY return, so a dry run reports exactly what a real one does.
    # Putting these after it meant the two modes disagreed about their own
    # output, which is the sort of thing that makes a rehearsal worthless.
    print(f"  {len(findings)} finding(s): {severity_breakdown(findings)}", flush=True)
    print(f"  usage: {llm.usage_line()}", flush=True)

    # The findings, rendered, on the RUN page — so a run is readable without
    # opening the PR, and a review that was posted and then dismissed still has
    # a record. Best-effort: there is no summary file outside Actions, and
    # failing to write a nicety must never cost the review.
    if os.environ.get("DRY"):
        _write_step_summary(repo, pr, event, body)
        print(f"--- would post {event} ---\n{body}")
        return

    # AFTER the POST, because the POST can change both. A refused approval
    # becomes a comment carrying different text, and writing the summary first
    # left the run page reporting a clean approval GitHub had declined — the
    # very claim the fallback exists to retract.
    posted = post_review(repo, pr, event, body,
                         head_sha=head_sha, truncated=truncated,
                         # What THIS run did not read, so a block about a file
                         # it did read can still clear.
                         unread=unopened,
                         # What the PR touches, so a cited token is a FILE by
                         # membership rather than by looking like one.
                         pr_files=list(_diff_paths_with_deletions(whole))
                         + list(pr_paths))
    _dismiss_secret_blocks(repo, pr, cleared)
    _write_step_summary(repo, pr, posted,
                        _verdict_withheld(body, event)
                        if posted.startswith("COMMENT (") else body)
    event = posted
    print(f"{event}: {len(findings)} finding(s)")
    status.done(repo, head_sha, event,
                f"{len(findings)} finding(s): {severity_breakdown(findings)}")


def _release_review_request(repo, pr):
    """Stop a FAILED review from deadlocking the PR.

    A run that fails posts nothing, so GitHub never drops us from
    `requested_reviewers` — and it emits no `review_requested` event when the
    reviewer is ALREADY requested. So `gh pr edit --add-reviewer` is a silent
    no-op. Pushing a commit DOES now trigger a run — the caller listens to
    `synchronize` — so that recovery path is open again on a non-draft PR, and
    on a draft it resolves to a no-op by design. This function is still what
    makes the re-request arrow work, and it is still the only recovery when the
    head is not going to move.

    MEASURED ON portal-api#150. A run failed at 21:22 and left the request in
    place; commits at 21:21 and 21:53 triggered nothing; the last review had
    read 64687d6 while the head moved to c3bfb52. The PR sat with a red check,
    two unreviewed commits and no way to ask again short of a DELETE-then-POST
    by hand. Nothing in the failure said so.

    Releasing the request makes the state HONEST — nobody is reviewing this —
    and makes the ordinary gesture work again, because the re-request arrow only
    fires while we are absent from the list.

    NOT called when superseded: that run posts the review, and dropping the
    request would cancel a review that is about to happen.

    Best-effort and quiet. It runs while the real error is on its way out and
    must never replace it.
    """
    if not repo or not pr:
        return False
    me = _me()
    if not me:
        return False
    try:
        gh(f"/repos/{ORG}/{repo}/pulls/{pr}/requested_reviewers",
           method="DELETE", body={"reviewers": [me]})
        print(f"[pr-review] released our review request on {repo}#{pr} so it can "
              "be asked again — this run posted nothing", flush=True)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[pr-review] could not release the review request: "
              f"{type(e).__name__}", flush=True)
        return False


def _main_unless_superseded():
    """`main`, with cancellation demoted from an alert to a log line.

    Caught HERE rather than inside `main` so every path that can be interrupted
    is covered — the agent call, the confirmation pass, the POST — without
    threading the case through each of them.

    Exits 1 so the Actions job stays red, which is honest: this run produced no
    review. What it does not do is page anyone, because the superseding run is
    already doing the work and a human has nothing to act on.
    """
    try:
        main()
    except PRClosed as e:
        # Exit 0: there is no PR left to be red about, and a spurious red check
        # is a complaint about nothing. No release either — `requested_reviewers`
        # on a merged PR is not a deadlock anyone can hit.
        print(f"[pr-review] {e} — nothing to post, not alerting")
        raise SystemExit(0)
    except Superseded as e:
        print(f"[pr-review] superseded: {e} — the run that replaced this one "
              f"posts the review; not alerting")
        raise SystemExit(1)
    except BaseException:
        # No review was posted, so leaving ourselves in `requested_reviewers`
        # closes every way of asking again. Release it before the error goes out.
        #
        # NOT UNDER `DRY`. That mode's whole contract is that it prints what it
        # would do instead of doing it, and `CRON_DRY_RUN` is side-effect-free
        # everywhere else. A rehearsal that happened to fail would
        # otherwise DELETE a real review request on a real PR.
        if not os.environ.get("DRY"):
            _release_review_request(_CURRENT.get("repo"), _CURRENT.get("pr"))
        else:
            print("[pr-review] DRY: would release our review request", flush=True)
        raise
