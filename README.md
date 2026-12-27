# agentic-review

[![Tests](https://github.com/tingyiy/agentic-review/actions/workflows/tests.yml/badge.svg)](https://github.com/tingyiy/agentic-review/actions/workflows/tests.yml)

A code reviewer that **runs inside a checkout of your pull request** and reads
whatever it needs, instead of being handed a diff and asked to imagine the rest.

```
review (bot)  ✓  3 findings: 1 high, 2 low
```

## Why this exists

The questions actually worth asking of a diff are all questions about code the
diff does not contain:

- does this duplicate something the repository already has?
- does it re-implement what the module beside it owns?
- does it break a pattern this codebase keeps?
- is the helper it calls shaped the way this caller assumes?
- does it do what the ticket asked for?

A single model call can only answer those from context somebody pre-selected,
which means it answers them from a guess. Measured on two real pull requests:
three one-shot runs produced nothing but hypotheticals about unseen code ("if
the parser normalizes severity differently…"), while an agent with `read_file`,
`grep` and `list_files` found four real defects — one of them in the one-shot
reviewer itself.

We evaluated [PR-Agent](https://github.com/qodo-ai/pr-agent) first and it is a
good tool. Its free tier extends diff *hunks* with surrounding lines — up to
eight, to reach the enclosing function — and does not follow definitions or
callers into untouched files; repository-wide retrieval is the paid tier. That
is the architecture we already had, so it would not have bought the one thing we
needed.

## What is different

| | pr-agent | Copilot | this |
|---|---|---|---|
| reads beyond the diff | same-file expansion only | no | **runs in the checkout** |
| refuses to approve without evidence | no | no | **a confirmation pass must return what it checked** |
| reads prior replies before re-raising a point | no | no | **four endpoints, including commit messages** |
| deterministic checks beside the model's | no | no | **yes** |
| withdraws its own stale approval | no | no | **yes** |

Two of those need explaining.

**Evidence-gated approval.** On our own prompt, **7 of 12 replies were the
literal 15-character `{"findings":[]}`** — a shrug that is indistinguishable
from a clean review, and that posts a formal APPROVE. So a first pass with no
findings does not approve: it is asked a second time to name what it actually
checked, and only a reply that lists specifics is allowed to become an approval.

**Reading the conversation first.** A reviewer that re-raises a point the author
already answered is a reviewer people stop reading. This one reads the PR's
reviews, its inline replies, its issue comments, and — the one everybody
forgets — **its commit messages**, which is where an agent working on somebody's
behalf answers a finding when it cannot comment as the repository owner.

Reading them is not the same as showing them. Each item was cut to a per-kind
character cap that predated the character budget beside it, and nothing
measured the gap. Over 24 closed pull requests in four repositories:

```
kind        n   median    p90     max   truncated   of text SHOWN
review     60    4,167  7,137  10,706         83%             27%   (pooled; see below)
comment    63    1,100  1,817   2,317         70%             64%
commit     77      507  1,643   3,992         10%             89%
inline     87      340    460     614          0%            100%
```

**The review figure above is pooled across repositories, and that was a
mistake.** Re-measured per repository over 92 reviews, one repository's reviews
are nearly twice another's, and the cap only ever binds on the longer ones:

```
repo          n   median    p90     max   shown@8k   shown@13k
A            60    4,293  9,765  14,277        91%         99%
B            32    2,665  5,075   6,800       100%        100%
```

On a 16-round pull request with 121 findings the median review was 12,609 and
fifteen of sixteen were over 8,000 — 69% of its own prior text. The review cap
is 13,000. The budget guard's actual ceiling is 13,157 (`250,000 / 19`); 13,000
is the round number under it, and the budget cannot rise to allow more because
the transcript floor caps it at 254,600.

Inline replies are the exception and are reported for honesty: 87 of them
across 185 pull requests, the longest 614 characters, all of which the old cap
already showed. Theirs is raised with the rest as headroom, not because
anything was being lost.

**The reviewer was shown 27% of what it had itself said.** That is the mechanism
behind "it re-raises a point I already answered" — not that it ignores the
reply, but that it reads four endpoints and then throws most of them away. On a
19-round pull request every one of the author's 21 rebuttals was over the cap,
and the cut on the one disputing a finding landed mid-sentence, just before the
paragraph naming the mechanism; the point came back three more times.

The caps are now a guard against a pathological reply rather than a budget, set
past the measured p90, and one that fires says where it cut. On that same pull
request the conversation goes from **24% shown to 97%**. A three-to-five-round
review carries about 27,000 characters of history and never approaches either
limit, so the cost lands only on the long contested ones — which is where the
failure was.

## What it does, in order

1. Fetches the diff; drops lockfiles, images and build output.
2. Scans every commit on the PR for secrets (below). If it finds one, it blocks
   the PR and stops: the diff is not sent to the model.
3. Skips entirely if nothing has changed since its last review **and** nobody
   has replied — a reply is something new.
4. Checks out the PR head into a temp directory.
5. Builds the context block: the repository's own `CLAUDE.md`/`AGENTS.md`
   (root and beside every changed file), the ticket the title names, any ticket
   or pull request the description mentions, and a map of the tree.
6. Runs the agent loop, logging **every turn**: number, tool, arguments,
   latency, finish reason.
7. If it found nothing, asks it to show its work before approving.
8. Scores its own findings and drops the ones it cannot stand behind.
9. Adds the deterministic checks — ticket id in the title, that ticket moved
   out of *To Do* on the tracker, a session link on agent-written commits,
   oversized convention docs.
10. Posts one review, with each finding linked to the exact blob it read.

## Install

```bash
pip install -e .
```

```bash
export FIREWORKS_API_KEY=...          # the model
export OPENROUTER_API_KEY=...         # optional, failover for the same model
export REVIEW_GITHUB_TOKEN=...        # a BOT account — see below
python -m agentic_review <repo> <pr-number>
```

`DRY=1` prints the review instead of posting it.

### The token is not a detail

A review has to be attributable to a reviewer. Posted with the workflow's own
`GITHUB_TOKEN` it appears as `github-actions`; posted with your personal token
it appears as *you reviewing your own pull request*, and afterwards it cannot be
told apart from a real review in the PR timeline. `REVIEW_GITHUB_TOKEN` should
be a bot account, and the tool refuses to post without one.

The token also needs **Commit statuses: read and write** for the
`agentic-review` status the reviewer sets on the PR head (pending while it
runs, the verdict when it posts). Without it the status is skipped with one
log line and the review still posts.

### Secrets in commits

With [gitleaks](https://github.com/gitleaks/gitleaks) installed, every commit on
the PR is scanned, not just the final diff, so a key that was added and then
deleted still counts. Committing an environment file (`.env`, `.env.prod`; not
`.env.example`) is a finding by its name alone. The finding names the file, line
and commit, never the value.

To allow a value that is not a secret, add it to `.gitleaks.toml` on the default
branch. A pull request cannot excuse itself: its own `.gitleaks.toml`,
`.gitleaksignore` and `gitleaks:allow` comments are not read.

By the time a PR is reviewed the secret has been pushed, so a finding always
means replacing it. A commit hook is what stops it earlier.

### Configuration

Everything lives in `agentic_review/config.py` and every value has a working
default:

| variable | default | what it does |
|---|---|---|
| `REVIEW_ORG` | from `GITHUB_REPOSITORY` | repository owner |
| `REVIEW_MODEL` | `deepseek-v4p1-flash` | a Fireworks model id, or `openai/<model>` to run on OpenAI (needs `OPENAI_API_KEY`). Can also be set in `REVIEW_ENV_FILES` |
| `REVIEW_REASONING_EFFORT` | `medium` for `openai/…`, else `none` | how much the model reasons before each turn |
| `REVIEW_TICKET_PATTERN` | `[A-Z][A-Z0-9]+-\d+` | empty disables the title check |
| `REVIEW_JIRA_SITE` | *(unset)* | empty disables ticket context |
| `REVIEW_REQUIRE_TICKET_STARTED` | `1` | `0` disables the 🟡 for a title ticket still in Jira's *To Do* status category; needs the tracker configured |
| `REVIEW_SECRET_SCAN` | `auto` | `auto` scans when `gitleaks` is installed; `required` fails the review when it cannot scan; `0` is off |
| `REVIEW_GITLEAKS_CONFIG` | *(unset)* | a gitleaks config for repositories that have no `.gitleaks.toml` on the default branch |
| `REVIEW_CONVENTION_DOCS` | `CLAUDE.md,AGENTS.md,CONTRIBUTING.md,README.md` | what counts as the rules |
| `REVIEW_AGENT_TIMEOUT` | `900` | wall clock for one pass |
| `REVIEW_ALERT_COMMAND` | *(unset)* | shell command that receives failures on stdin |
| `REVIEW_STATUS_CONTEXT` | `agentic-review` | the commit status the reviewer sets on the PR head (pending → verdict) |
| `REVIEW_CONVERSATION_BUDGET` | `250000` | characters of prior conversation the reviewer is shown, newest first. It shares the agent's transcript budget with the diff, so raising it spends the agent's room to read |
| `REVIEW_ITEM_CAP_REVIEW` | `13000` | most of one past review it is shown; a guard against a pathological reply, not a budget |
| `REVIEW_ITEM_CAP_COMMENT` | `3000` | the same, for an issue comment |
| `REVIEW_ITEM_CAP_INLINE` | `3000` | the same, for an inline reply |
| `REVIEW_ITEM_CAP_COMMIT` | `4000` | the same, for a commit message |

### As a GitHub Action

`.github/workflows/pr-review.yml` is a reusable workflow: it fetches this
reviewer at a ref you pin and runs it on a self-hosted runner that holds the
model key and the bot token — no secrets in any reviewed repository.
`examples/pr-review-caller.yml` is the entire per-repository cost: copy it into
each repo that should get reviews and fill in the three inputs.

**GitHub-hosted instead of self-hosted.** Set `runner: '["ubuntu-latest"]'`,
hand the model key in as a repository secret, and set `post_as_actions_bot:
true` so the workflow's own token posts the review as `github-actions[bot]` —
no personal access token anywhere. GitHub withholds secrets from a fork's pull
request, so a stranger's PR runs without a key and the review step skips with
a log line. This repository reviews itself that way
(`.github/workflows/pr-review-caller.yml`).

## Reasoning is off, and that is measured

`deepseek-v4p1-flash` (like the `-0731` generation it replaced, on which the numbers
below were measured) is a reasoning model whose thinking shares the `max_tokens`
budget, so the budget is a **cliff, not a cap**. On a real 30k-char diff:

```
none / 6k     6.8s     771 out  ->  6 findings
low  / 6k    41.4s    6000 out  ->  NOTHING (finish=length, billed in full)
low  / 20k   31.1s    3985 out  ->  1 finding
high / 32k  235.3s   32000 out  ->  NOTHING
max  / 32k  192.5s   32000 out  ->  NOTHING
```

Higher effort cost up to 15× and returned less, or nothing at all. In an agent
the deliberation belongs in the **loop**, where every tool result is grounded
evidence — which is worth more than unbounded thinking about a diff the model
has not looked past.

### Reasoning off has a failure mode of its own, and it is cut at the wire

With its thinking disabled the model thinks in the message body instead —
"Now let me look at…", "Let me now check…" — and on a long transcript that
narration falls into a cycle it never leaves. Captured on a 23-file PR: 62,451
characters of content, no tool call, no JSON, 433 lines of which 12 were
distinct, one sentence pair 136 times. 83 seconds and the whole 16k-token
budget, for a retry that then answered in four. Across 28 runs in seven repos,
**half had at least one** — 24 truncations at 80-100s each, plus five replies of
17k-62k characters that stopped just under the cap, two of which lost the
revision as malformed JSON.

So replies are **streamed**, and one is closed the moment it is no longer
worth reading: the last 200 characters already seen four times, or 8k
characters of prose on an agent turn with no tool call and no JSON. Nothing in
a cycle is worth keeping, so the retry never asks for "shorter" — which is a
licence to drop findings. What the retry does instead was chosen by replaying
captured looping requests, four samples each:

```
exploration turn (tools on)         cycled again   tool call   narration
  as reviewed (temp 0.2)                 5/8           3           0
  repetition_penalty 1.1                 0/8           8           0
  temperature 0.7                        0/8           8           0
  frequency_penalty 0.5                  0/8           6           2

forced answer turn (tools off)      usable JSON   prose 8k-60k   cycled/ran out
  no schema, any of six samplers          1/24         16             7
  findings JSON schema, three samplers   12/12          0             0
```

The retry samples with `repetition_penalty` 1.1, once with the tools on and
then for the answer — and a forced turn always carries the answer schema, which
is the one change that made the forced turn answer at all. The same PR, end to
end, before and after:

```
                       old code       this
wall                   17.4 min       7.6 min
replies cut            5 × 77-95s     11 × 4-16s
completion tokens      130,832        42,361
outcome                2 findings,    2 findings
                       1 revision lost
```

A cut call is still billed — the tokens were generated — and the usage line
says how many were estimated from their length.

Temperature is not the lever. The model card recommends 1.0 and the reviewer
runs at 0.2, which is the textbook cause of repetition, and on replayed
looping turns 0.7 did go 8 for 8 without a cycle. On the six-PR eval set at
n=3 it changed nothing: 40 model findings against 40, 3.0 cuts per run against
3.7, a median 190s against 173s. The narration is what this model does with
its reasoning off, at any temperature; `REVIEW_TEMPERATURE` stays a knob for
the harness.

## What it produces, measured

789 findings across 117 pull requests over nine days, in twelve repositories,
scored on **what the author did next** rather than on how many were posted.

**697 of the 789 are scored below.** The other 92 say nothing either way: 82 had
no commit at all after the review, and 10 cite no file for a file-based proxy to
watch — every "PR title does not name a ticket". Counting either as ignored
would be the flattering mistake in reverse.

The proxy is *did a commit after the review touch the file the finding cites*.
It suits a workflow where a finding is answered by a push, and it is wrong in
both directions — a fix can land in another file, and a file can change for its
own reasons — so it is reported beside a control:

**Per finding** — of the findings a later commit could speak to, how many had
their cited file touched:

| | n | cited file touched afterwards |
|---|---|---|
| **model findings** (of 732 posted) | 659 | **91.0%** |
| high | 38 | 100.0% |
| medium | 243 | 93.4% |
| low | 378 | 88.6% |
| deterministic checks (of 57 posted) | 38 | 42.1% |

**Per file** — the control, and a DIFFERENT population: one row per file per
review, not per finding, which is why its with-finding figure is not the 91.0%
above:

| | n | touched after that review |
|---|---|---|
| files a review cited | 523 | **86.8%** |
| files the same PRs changed that no review mentioned | 1031 | **47.2%** |

A **39.6-point gap**, about nineteen standard errors. The control is measured
from the same review's timestamp and restricted to files that existed when it
ran, so it is not "the author kept pushing".

**The deterministic checks are counted separately, and should be.** They repeat
on every review until the author fixes them, so folding them in credits or
damns the model for work it did not do — and they behave differently: 42.1%,
and 22 of the 81 findings nobody acted on are them.

**What this does not say.** Nothing about RECALL: it measures what happened to
findings that were posted, never the defects that were missed. And nothing
about correctness — "acted on" is not "accepted". Sampled findings carry author
replies of the form *"half of this is right, and I've fixed that half;
disagreeing with the other half, with evidence"*.

**How it was wrong first.** The pull request publishing these numbers was
reviewed by this tool, which found six defects in the METHOD across eight
rounds — three of them biasing the result in its author's favour. The control
read 28.3 → 35.7 → 53.5 → 39.8 → 42.7 → 39.6 points as each was fixed. One
suggested fix named a real mechanism and predicted the wrong direction, which
only running it revealed: **a suggested fix is a hypothesis.** That history is
kept with the numbers rather than tidied away, because a figure that moved six
times should be audited, not trusted.

## Evaluating a change to it

`eval/` runs the reviewer against pull requests that already have a human or
Copilot review, and reports what each side found that the other did not.
Reviewer changes are judged on that, not on how the prompt reads.

```bash
python -m eval.compare --repo slack-app --prs 378 377 376
```

## Development

```bash
pip install -e '.[dev]'
pytest -q
```

The test suite is the specification. Nearly every test is named after a wrong
answer that was actually produced in production, and the docstring says what it
was — so before changing a behaviour, read why it is that way.

MIT.
