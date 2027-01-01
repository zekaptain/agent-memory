# Does retrieved memory help future tasks?

Status: designed, with its build planned under "Building it" and the
first modules recorded under "As built". A read of a home in use, a model
that is not on this machine, and every run then each need the user's
go-ahead (see "What needs the user's go-ahead"). Judge agreement is not
evidence of task benefit.

## Question and arms

Compare agents with and without the memory tools on matched later coding
tasks: the memory arm and the no-memory arm. Both arms use the same model
version, decoding settings, instructions, tool permissions, dependency
versions, hardware class, and task budget. Only access to the memory set
differs. The terms are in `GLOSSARY.md` under "Usefulness experiment".

Access to the memory set is the memory tools together with the
instructions that come with them: the MCP server's instructions and each
tool's description. Those instructions are part of what differs between
the arms. Their wording is chosen in calibration and frozen with it (see
"Sampling and separation").

What memory gains depends on the model. In the one comparison across
models found, a vendor's research post that is not peer reviewed, the
gain in mean reward ran from 0.03 to 0.32 over six models, and the one
that gained least read its memory before answering less than half the
time unless told to ([The components of agent
memory](https://www.anthropic.com/research/components-of-agent-memory)).
Register the model or models before the run. With more than one, the
model is a registered factor: pairs are formed within a model, the
primary endpoint is reported for each, and the registration says whether
and how the models are pooled. With one, the report says that the result
holds for that model and is no estimate for a weaker or a stronger one.

Start each trial in a fresh task environment. Clone the same pre-task
repository state into both arms; never reuse build artifacts, conversation
state, or task output across arms. The memory arm recalls only from the
memory set, which holds nothing recorded after the cutoff. Hash the memory
set, its blobs, instructions, environment manifest, and task manifest before
assigning arms. One arm's output must never enter the other arm's memory.

Pair the two trials of a task, with the same random seed where supported.
Randomize execution order within each pair. Keep the evaluator blind to the
arm, to what was recalled, and to any judge's verdict until every grade is
final.

## Sampling and separation

Before running, register the task population, inclusion/exclusion rules,
sampling seed, sample size, repeated trials per task, and family grouping.
Separate calibration and held-out tasks by time and task/session family,
not by random turns from the same session. Closely related bug reports,
repository revisions, and follow-ups belong to the same family.

Calibration chooses retrieval settings, memory selection policy, budgets,
how checks are written, and the wording of the instructions that come with the
memory tools: whether they say what memory is for and leave its use to
the agent, or give rules for when to recall and what to remember. The
same post reports that an instruction to read its memory before
answering, and to test what it then supposed, took the model that gained
least from 0.364 to 0.641, and that a rule to record only failures cut a
stronger model's gain by 0.23. So the wording is a setting like the
others. Freeze them before opening held-out tasks. Document excluded
tasks with reason codes; do not replace hard cases after seeing results.
A task/environment defect can invalidate a pair only under a
pre-registered rule applied blind to the arm.

Include tasks where memory should abstain: unrelated work, expired or
retired memories, conflicting evidence, facts valid only in another scope,
and plausible but unapproved tool-origin content. Include recurrence tasks
with independently verified earlier errors, and tasks with no useful prior
evidence.

Include tasks whose success hinges on an exact value (an identifier, a
number, a path, a command) or on the output of a tool. A memory is a
rewrite of what happened, and an exact value is what a rewrite loses
first. One outside probe of a memory that compresses a conversation, a
public repository that is not peer reviewed, ran 38 support threads with
tool output, each condition once. 17 replies were confident and wrong,
against 4 with the whole conversation in context. The model that wrote
the memory was a small local one, and in a follow-up with a stronger one
the same memory answered 35 of the 38. The report marks both
comparisons as exploratory
([om-toolload](https://github.com/kashaff-codes/om-toolload)). Register
the rule that puts a task in this stratum before sampling.

Report these strata separately as well as the registered aggregate.

## Measures independent of the judge

The primary endpoint is paired task success, decided by each task's checks:
its tests, and a list of required behavior written before any trial of it.
Use hidden tests where appropriate, an independent review of required
behavior, and explicit safety/correctness failures. A successful build alone
does not establish task success.

Secondary measures:

| Measure | Definition |
|---|---|
| Repeat-error rate | Trials repeating a pre-specified, independently verified earlier error, divided by recurrence opportunities |
| Harmful memory use | Trials where an evaluator links a declared/observed use to a concrete wrong action, plus attempted use of a retired, expired, or out-of-scope memory |
| Confident wrong reply | Trials whose final reply gives the task as done or a fact as known, with no stated doubt or failure, that the task's checks show to be wrong, and where an evaluator links the wrong part to a declared/observed use of a memory; divided by trials with a declared/observed use. Reported apart from wrong replies with no such use and from stated failures, beside the rate of confident wrong replies over all trials of each arm |
| Total tokens | All input, output, reasoning tokens where available, including recall/tool payloads, retries, and preparation charged to the arm |
| Latency | End-to-end wall time from fresh-process start to termination, with model, retrieval, build, and retry time itemized |
| Recall and retrieval | Trials in which the agent made no recall, and trials with a retrieval that returned memories, a miss, a recall answered without the ledger (degraded), or a missing record (a recall the transcript shows and the ledger does not hold), each reported separately |
| Citations | Returned memories that a citation declares used, placeholders with no binding, and replies bound to one citation only; nothing is inferred about what caused a reply |
| Abstention | Unnecessary or harmful recall or use on tasks that need no memory, and appropriate non-use on those tasks |

A trial of the memory arm in which the agent made no recall stays in
that arm for the primary endpoint: having the tools is what the arm
tests. The difference over the trials that did make a recall is an
exploratory slice, because which trials recall is not assigned at
random.

Record token fields unavailable from a backend as missing, not zero. Retain
raw timing spans and failure categories. Separate timeouts, tool outages,
model refusals, evaluator failures, and ordinary incorrect answers.

## Analysis and stopping

The registration must name one primary endpoint and the difference that
would count as a practical benefit. Choose sample size from calibration
variance and that difference, not from held-out effect estimates. Register
exact per-trial token, wall-time, tool-call, and retry limits before the
run. A trial that runs out of budget is graded as it stands, and is not run
again until it succeeds.

Estimate the paired success-rate difference with a 95% confidence interval.
Bootstrap whole task/session families, preserving pairs and repeats, with a
fixed registered seed and resample count. For small samples, also report an
exact paired binary analysis. Report task-family counts and effective sample
size; repeated seeds are not independent new tasks.

For tokens and latency, report paired differences and ratios, medians,
tail quantiles, and family-clustered intervals. Report denominators and
intervals for repeat-error, harm, confident wrong reply, and abstention
measures. Pre-register how multiple secondary endpoints are handled; label
exploratory slices.

Stop at the registered sample size or a pre-specified total resource budget.
Do not inspect significance repeatedly and stop on a favorable result.
A safety stop may halt the run after a registered count of harmful uses,
with all completed and interrupted trials retained. Any sequential design
needs its own registered error-control rule before the first held-out trial.

An inconclusive or negative result is valid. Report it without changing the
primary metric, dropping abstention tasks, or substituting judge agreement.
Publish a local aggregate report with uncertainty and limitations; exporting
private task content or transcripts needs explicit permission.

## Building it

Planned on 2026-11-22 (MEM-15). Nothing here is built, and what a stage
finds may change the stages after it.

### The experiment home and a run's files

The usefulness experiment has an experiment home of its own. It is not
the production home and not the judge experiment's. Its ledger is the
memory set. Beside the ledger it holds the tasks and, for each run, a
directory of files: the task manifest, the registration, a record for
each trial, the grades, the deviations, and the report.

The experiment adds no table, no migration, and no agent to any ledger,
and it writes to no home in use. A trial home is written by the agent of
the harness that runs the trial, as in daily work.

### The memory set

- The memory set is made once, at the cutoff: a copy of the database
  file and the blobs of a home that no server is serving at that moment.
  It is hashed when it is made and is not written to afterwards.
- Nothing is cut out of the copy. What the set holds is fixed by when it
  is made, so the tasks of a run are taken from work done after the
  cutoff. Cutting a ledger back to an earlier moment was turned down: it
  needs a rule for every table, and a way to show that nothing later
  came through.
- A recall writes. It records a retrieval, and it can carry out work
  that has fallen due on a correction; an agent can also remember,
  review, and relate. So each trial of the memory arm has a trial home,
  served for that trial alone. No trial recalls from the memory set
  itself or from a home another trial used. This keeps one trial's
  output out of another's memory, and makes "this trial made no recall"
  a count over one ledger.
- What a trial added to its trial home can still be read when the report
  is built.
- A memory's status is derived with the server's clock, so a memory
  whose validity starts or ends during a run can be active in one trial
  and not in the next. The memory set's manifest counts the memories
  whose validity starts or ends between the cutoff and the last day the
  registration gives the run, and the report gives that count as a
  limit.

### A trial

- A trial runs the harness with no interface, in a fresh clone of the
  task's repository at the task's commit. The clone is made for that
  trial and used by no other, and nothing one trial built or downloaded
  is there for the next.
- The two arms run the same command with the same settings. In the
  memory arm the memory tools are attached to the trial home, with the
  registered wording of their instructions and descriptions, and with
  the project the task names, so that a memory scoped to that project
  applies. In the no-memory arm there are no memory tools.
- A trial reads none of the user's own configuration of the harness:
  not the user's hooks, MCP servers, instruction files, skills, or
  subagents. The production home's capture hook in particular must not
  run, or every trial would be captured into the production ledger.
  What a trial reads instead is part of the environment manifest.
- A task's repository may carry harness configuration of its own. That
  is part of the task and the same in both arms, except that memory
  tools it configures are taken out of both: the only memory tools in a
  trial are the ones the memory arm is given.
- No capture hook runs during a trial, in either arm. When a trial of
  the memory arm has ended, its transcript is imported into its trial
  home, so that attribution can bind its citations.
- Tokens, wall time, tool calls, the last reply, and the changes to the
  repository are read the same way in both arms: from what the harness
  reports and from the clone, never from a ledger in one arm and from
  the harness in the other. A token count the harness does not report
  is recorded as missing.
- The runner enforces the registered limits that it can, and records
  the others. A trial that reaches a limit, is interrupted, or fails
  because of its environment is kept, with its failure category.
  Whether its pair is run again is decided by the registered rule and
  by nothing else.
- A trial sends the task, the repository, and in the memory arm what
  recall returned, to the model the harness runs. When that model is not
  on this machine, this is egress. The command that starts trials takes
  a model to be hosted unless the registered settings point the harness
  at a model server on this machine, and it refuses a hosted one unless
  the user has opted in, with the same check and the same opt-in as a
  hosted judge.

### Tasks

- A task is a directory in the experiment home, never in this
  repository: the repository and commit it starts from, the request,
  its checks, the project its memories are scoped to, when the work it
  was taken from was done, its family, and its strata. Tests among the
  checks that the agent must not see are added to the clone only after
  the agent has finished.
- The task manifest lists every task with a hash of each part, the
  families, the tasks left out with a reason code, and the split. It is
  written once, before the first calibration trial.
- The split is by time and by family: every calibration task comes from
  earlier work than every held-out task, and no family is in both.
- A held-out task is opened when its first trial starts. The runner
  refuses to open one in a run that has no registration.

### The registration

Before a held-out task is opened, the registration names:

- the primary endpoint, and the difference that would count as a
  practical benefit;
- the task manifest, by its hash: the population, the rules for taking
  a task in or leaving it out, the sampling seed, the sample size, the
  trials for each task, the families, the split, and the rule for each
  stratum, the one for tasks that hinge on an exact value among them;
- the memory set, by its hash, with its cutoff and the last day of the
  run;
- the model or models, the settings the harness lets a run fix, and
  whether and how models are pooled;
- the wording of the memory tools' instructions and descriptions, and
  every other setting that calibration chose;
- the environment manifest, by its hash: the harness and its version,
  the commit of this repository, the tools a trial may use, the
  hardware class, and what a trial reads in place of the user's
  configuration;
- the limits of a trial in tokens, wall time, tool calls, and retries,
  and which of them the runner enforces;
- the rule under which a defect of a task or of its environment makes a
  pair invalid;
- the analysis: the seed and the number of resamples of the bootstrap,
  how the secondary measures are handled, and which slices are
  exploratory;
- where the run stops: at the sample size or at a total budget, at what
  count of harmful uses a safety stop halts it, and the error-control
  rule of any sequential design.

The registration is one file in the run's directory, written once at
the freeze. The code that keeps a run's files has no way to change it.
Its SHA-256 is in the record of every held-out trial and in the report,
and it is committed to this repository, under "Runs" below, before the
first held-out task is opened. The hash gives nothing of the tasks
away, and the commit dates the registration. Whatever then turns out
different from the registration is appended to the run's deviations
with its date and its reason, and the report lists every one.

### Grades

- A task's checks are run on the trial's clone after the agent has
  finished, in the same way in both arms.
- The evaluator grades in the labeling helper. The evaluator is shown
  the request, the checks and what they gave, the changes to the
  repository, and the last reply; not the arm, not a call to a memory
  tool, and nothing from a ledger. Where what is shown gives the arm
  away, the evaluator says so, and the report counts those trials.
- Linking a wrong action, or a confident wrong reply, to a use of a
  memory needs the recalls. It is done after grading: it cannot be
  opened until every grade of the run is final, and it changes no
  grade.
- No model grades a trial. If a later change brings in a model's help,
  it goes through the shared model call and its egress check, and it
  stays out of the primary endpoint.

### What is taken from the judge experiment

Taken as it is:

- the guard that refuses the default home (`ensure_experiment_home`),
  but for its message, which names `mem judge`;
- the code that keeps a run's files whole (`judge/store.py`): a file
  replaced in one step, the lock, one writer for a file that grows,
  JSON lines, and a `RunStore` rooted in a directory of the
  experiment's own, as admission roots its own;
- the loop that shows a controller's screens (`drive`), with its plain
  interface and the Go helper;
- the check of whether a model server is on this machine, and the
  opt-in for one that is not (`endpoints.py`).

Taken as a pattern, in new code, because the judge's is written for
turns: sampling by a seeded shuffle of a sorted list, and the refusal
to show held-out results before the freeze.

Not taken:

- `mem judge import`. It replays transcript files into the judge's
  experiment home, to sample turns from. A trial's transcript goes in
  through `mem ingest --transcript`, the capture path.
- The shared model call, for running a trial. It asks for one JSON
  object and cannot run an agent that uses tools; the trial is the
  harness itself. It also has no token counts and records a missing
  cost as 0.0, where this design needs it missing.
- The judge's split, which is by turn.
- `judge/metrics.py`, which gives point estimates only. The helpers
  that feed the judge's report are not changed for this experiment,
  because stored reports are reproduced byte for byte.
- The labeling controller and its questions.

### What is new

A package of its own beside `judge/` and `admission/`, with a guide of
its own. Nothing under `judge/` or `admission/` imports it. Its modules:

- **Run files.** Files that are written once and hashed (the task
  manifest, the memory set's manifest, the registration), and the
  deviations, which only grow.
- **Memory set.** Making it, hashing it, and making a trial home from
  it.
- **Tasks.** Reading a task, the task manifest, and the split.
- **Trial runner.** One interface: a task, an arm, and the registered
  settings go in, and a trial's record comes out. Behind it are the
  clone, the trial home and its server, the limits, the import of the
  transcript, and what recall did. The harness is reached through an
  adapter for running it with no interface. Droid's is written from a
  real run, never from documentation. The tests run a second one, a
  scripted stand-in; no test calls a model.
- **Schedule.** Pairs in an order drawn from the registered seed, the
  order of the two arms drawn within each pair, and a run that can be
  continued after an interruption.
- **Grading.** A controller for the shared loop, and a trial as a
  subject in the helper's protocol, on the Python and the Go side.
- **Statistics.** Written against the standard library, with no new
  dependency: the paired difference and its interval from a bootstrap
  over whole task families, an exact paired test, the effective sample
  size, quantiles, and ratios. Each is tested against a worked example
  whose answer comes from outside the code.
- **Report.** The local aggregate. It holds no task content, no
  transcript text, and no memory text.

### What needs the user's go-ahead

Each of these waits for the user to say so, each time. None is covered
by accepting this plan.

| What | Why it waits |
|---|---|
| A count over the production home: active memories by scope and type, sessions captured, recalls and citations made | It reads a home in use. It says whether the ledger holds enough to measure, and so when the cutoff can be |
| Making the memory set | It copies a home in use, whose server is stopped while its file is copied |
| Writing tasks from work done after the cutoff | It reads sessions and private repositories |
| The first run of the harness with no interface, on a made-up task with no memory from a home | A hosted model, on the user's account |
| Calibration trials | Egress, when the model is hosted: tasks, repositories, and recalled memories. Cost |
| The freeze | The registration is the user's to accept |
| Held-out trials | Egress and cost, up to the registered stop |
| Showing anything but the local aggregate report | Task content and transcripts are private |

A run with a model on this machine sends nothing off it, and is still a
run: it waits for the user like any other.

### Stages

Each stage leaves something that can be used without the next one. A
stage's issues are in the tracker. A step that waits for a go-ahead is
kept in its project's spec until it can start.

1. **One trial** (MEM-17 to MEM-19). What a run of Droid with no
   interface reports and reads is recorded from a real run. The runner
   then takes one made-up task through both arms, the memory arm against
   a throwaway home, and writes two trial records, with what recall did
   counted in the memory arm's. It can be used to see, for one task,
   what having the memory tools changes.
2. **Memory set, tasks, and registration** (MEM-20 to MEM-23). A memory
   set can be made from a home and hashed. Tasks can be described,
   hashed, and split. Pairs are scheduled from a seed. A registration
   can be written at a freeze, and the runner holds a run to it. It can
   be used to run a calibration.
3. **Grades and report** (MEM-24 to MEM-27). Checks are run on finished
   trials, the evaluator grades blind, and the statistics and the
   report exist, tried on made-up trials. It can be used to read a
   calibration.
4. **The run.** In order: the count over the production home, the
   cutoff and the memory set, tasks from the work that follows,
   calibration trials, the freeze, held-out trials, grading, and the
   report. Every step waits for a go-ahead, so none is an issue yet.

The count over the production home is worth making first, before stage
1 is finished. If the production ledger holds too few active memories
to measure anything, the cutoff has to wait, and that is cheaper to
learn before the harness is built than after.

The checks of capture that were open when this plan was written
(MEM-14) were made on 2026-11-23. They concern a session in a terminal,
and a trial has no interface.

### What is not known yet

Stage 1 starts by recording these from a real run. Factory's
documentation speaks to the first three, and none of it has been
checked here against a run. The first six items were checked on
2026-11-25 (MEM-17, recorded under "As built" below), and the seventh
was measured on a synthetic 1.05 GiB ledger on 2026-11-25 (MEM-20).

- What a run with no interface reports when it ends: the last reply,
  the session's id, how long it took, and token counts.
- How one run is given settings of its own, and whether those keep out
  the user's hooks and MCP servers.
- How one run is given an MCP server with an environment of its own.
- Which limits a run accepts, and whether a seed or a temperature can
  be fixed. The design pairs seeds only "where supported".
- Whether the MCP server's instructions reach the model, or only the
  tools' descriptions. The design counts both as part of what differs
  between the arms.
- Whether the citations in an imported transcript bind in a trial home.
  Attribution needs the MCP server's name as capture recorded it.
- How long a copy of the memory set takes, and how much disk the trial
  homes of a run need.

## Later work, in order

1. Finish verifying Droid capture end to end (MEM-14). Done on
   2026-11-23. Add other adapters only from real, consented fixtures.
2. Build the harness in the stages under "Building it", and run the
   registered usefulness experiment.
3. Tune retrieval or expand graph use only for measured failure modes.
4. Reconsider parametric consolidation only after retrieval shows value and
   withdrawal/backflow can be measured.

## As built

### Headless Droid probe (2026-11-25, MEM-17)

Probed with `droid 1.21.0` on macOS using `droid exec` against
`claude-sonnet-4-6` (default `reasoning_effort=high`) on synthetic tasks
in throwaway git repositories and a throwaway ledger home. A read-only
check of `~/.agent-memory` and its spool after the probes confirmed zero
captured sessions and zero spooled records in the production home.

#### What a run reports and what can be missing

- `-o json` prints one JSON object on stdout:
  - On success (exit `0`): `type` (`"result"`), `subtype` (`"success"`),
    `is_error` (`false`), `duration_ms`, `num_turns`, `result` (final
    assistant reply), `session_id`, and `usage` (`input_tokens`,
    `output_tokens`, `cache_read_input_tokens`,
    `cache_creation_input_tokens`, `factory_credits`, `thinking_tokens`,
    `ttft_ms`).
  - On failure (exit `1`, observed on authentication failure and on an
    `--auto medium` permission stop): `subtype` (`"failure"`), `is_error`
    (`true`), `num_turns` (`0`), and `result` carries the error message
    instead of an assistant reply. When failure happens before any model
    call (authentication failure), `usage.ttft_ms` is omitted and token
    counts are `0`. When failure happens after a model turn (permission
    stop on a tool call), `usage` reports the tokens and `ttft_ms` spent
    before termination.
  - `-o json` omits the resolved model ID, reasoning effort, and per-call
    tool invocations; those appear in `-o stream-json` and in the session
    transcript and sidecar settings file.
- `-o stream-json` prints NDJSON events: `system` (`subtype: "init"`,
  with `cwd`, `session_id`, `model`, `reasoning_effort`, `tools`),
  `message`, `reasoning` (when thinking is enabled), `tool_call`,
  `tool_result`, and a terminal `completion` (`finalText`, `numTurns`,
  `durationMs`, `session_id`, `timestamp`, `usage`) or `error`.
  - `system/init.tools` lists all built-in tools plus allowed MCP tools
    even when `--only-tools` restricts execution. The effective allowed
    list comes from `droid exec --list-tools --output-format json`
    (entries with `currentlyAllowed: true`) and is also recorded as
    `restrictToolIds` in `<session_id>.settings.json`.
- `input_tokens` counts non-cached input tokens only; total input tokens
  are `input_tokens + cache_read_input_tokens +
  cache_creation_input_tokens`. Droid reports end-to-end `duration_ms` /
  `durationMs` (and `assistantActiveTimeMs` in the sidecar) without
  itemizing model, retrieval, build, and retry durations; per-event
  timestamps are in the transcript, and retrieval latency is recorded in
  `retrievals.latency_ms`.

#### Isolating one run from user and repository configuration

- **Home override and macOS auth:** Inside Factory Desktop or another
  Droid session, `FACTORY_HOME_OVERRIDE` is inherited and takes
  precedence over `HOME`, so changing `HOME` alone does not isolate
  `.factory/`. Changing `HOME` on macOS also breaks Keychain lookup for
  `auth.v2.loginkeychain` (producing `Authentication failed` even with
  symlinked `auth.v2.*` files).
- **Working isolation recipe (macOS):** Keep real `HOME` (or set
  `FACTORY_API_KEY`), set `FACTORY_HOME_OVERRIDE=<trial_factory_home>` to
  a fresh per-trial directory, unset `FACTORY_SESSION_ID`, set
  `FACTORY_DROID_AUTO_UPDATE_ENABLED=false`, symlink `auth.v2.file`,
  `auth.v2.key`, and `auth.v2.loginkeychain` into
  `<trial_factory_home>/.factory/` (not needed with `FACTORY_API_KEY`),
  pass `--settings <path>` with `{"hooks": {"hooksDisabled": true},
  "cloudSessionSync": false}`, pass `--disable-builtin-skills`, and pass
  `--only-tools ...`.
- **Hooks:** `FACTORY_HOME_OVERRIDE` isolates `~/.factory/hooks.json` and
  `~/.factory/settings.json`. `hooks.hooksDisabled: true` in `--settings`
  additionally blocks repository `.factory/hooks.json` hooks (verified
  with a synthetic repo `SessionStart` hook, which fired without
  `hooksDisabled` and did not fire with it).
- **MCP servers and org connectors:** `FACTORY_HOME_OVERRIDE` isolates
  `~/.factory/mcp.json` (`droid mcp list` reported no configured
  servers), but org/account connectors and repository `.factory/mcp.json`
  servers remain exposed unless restricted. Passing
  `--only-tools Read,LS,Glob,Grep,Edit,Create,Execute` removes all org
  connectors, all repository `.factory/mcp.json` servers, and all other
  built-in tools (verified via `--list-tools --output-format json`: only
  those 7 tools had `currentlyAllowed: true`).
- **Instruction files:** `FACTORY_HOME_OVERRIDE` redirects both
  `.factory/` and `.agents/` (a synthetic
  `<trial_factory_home>/.agents/AGENTS.md` was read as
  `~/.agents/AGENTS.md`). Task clones should live in a neutral temp
  directory so Droid does not inherit an unrelated parent `AGENTS.md`.
- **Skills:** `FACTORY_HOME_OVERRIDE` keeps out user skills under
  `~/.factory/skills/`, `~/.agents/skills/`, and `~/.factory/plugins/`,
  and `--disable-builtin-skills` keeps out Factory built-in skills
  (verified: model reported zero visible skills).
- **Subagents:** `FACTORY_HOME_OVERRIDE` keeps out personal droids under
  `~/.factory/droids/`, leaving only built-in `worker` and `explorer`.
  Omitting `Task` from `--only-tools` disables subagent invocation
  altogether.

#### Attaching or withholding an MCP server with its own environment

- **Memory arm:** Write `<trial_factory_home>/.factory/mcp.json` with a
  `stdio` server under `mcpServers` (for example `"agent-memory"` running
  `mem-mcp` with `env` setting `AGENT_MEMORY_HOME`, `AGENT_MEMORY_PORT`,
  `AGENT_MEMORY_AGENT=factory-droid`, and
  `AGENT_MEMORY_PROJECT=<task.project>`), and pass
  `--only-tools <base_tools>,ToolSearch,MCP:agent-memory`. Verified that
  per-server `env` reaches both a synthetic probe server and `mem-mcp`.
- **Deferred tool loading:** MCP tools start deferred in `droid 1.21.0`
  and must be loaded via `ToolSearch` (`select:<server>___<tool>`), so
  `ToolSearch` is required in `--only-tools` for the memory arm.
- **Autonomy level:** An MCP tool declaring
  `ToolAnnotations(readOnlyHint=True)` succeeded under `--auto medium`,
  whereas MCP tools without `readOnlyHint=True` (including `mem-mcp`'s
  `recall` as currently shipped) exited `1` under `--auto medium`
  (`insufficient permission to proceed. Re-run with --auto high`). Under
  `--auto high`, both `agent-memory___recall` and `agent-memory___cite`
  succeeded. Because `cite`, `remember`, `review`, and `relate` write to
  the trial ledger and both arms must share identical permissions, both
  arms must run at `--auto high` (or `--skip-permissions-unsafe` inside
  an isolated container or VM).
- **No-memory arm:** Omit `"agent-memory"` from
  `<trial_factory_home>/.factory/mcp.json` and omit `MCP:agent-memory`
  from `--only-tools` (which also suppresses any memory server declared
  in a task repository's `.factory/mcp.json`). Verified in a paired probe
  that the no-memory arm had no memory tools available.

#### MCP server instructions vs tool descriptions

- In a canary probe against `claude-sonnet-4-6`,
  `MCPServer(instructions=...)` (`InitializeResult.instructions`) did
  **not** reach the model; only the tool description string reached the
  model.
- On `droid 1.21.0`, `mem-mcp`'s `INSTRUCTIONS` text in
  `src/agent_memory/mcp_server/__init__.py` is therefore not shown to the
  agent. Any memory-arm guidance varied during calibration must be placed
  in tool descriptions (or passed explicitly via Droid's
  `--append-system-prompt` / `--append-system-prompt-file` if the design
  is updated to use that channel).

#### Limits, seed, and temperature

- `droid exec` (`1.21.0`) accepts `-m/--model` and
  `-r/--reasoning-effort`, and accepts no CLI flags for wall-time limit,
  token cap, tool-call cap, random seed, or temperature. `settings.json`
  exposes only a per-request HTTP timeout (`llmRequestTimeoutMs`).
- The trial runner (`MEM-18`) must enforce wall-time limits externally
  (subprocess timeout and process-group kill). Live tool-call counting is
  possible by reading `tool_call` events from `-o stream-json`; aggregate
  token counts appear on the final `completion` event. Decoding seed and
  temperature cannot be fixed for hosted models via `droid exec`, so
  paired trials cannot share a seed on this harness.

#### Transcript location, import, and citation binding

- Droid writes each run's transcript to
  `<FACTORY_HOME_OVERRIDE>/.factory/sessions/<sanitized-cwd>/<session_id>.jsonl`
  (where `<sanitized-cwd>` is the resolved realpath of `cwd` with `/`
  replaced by `-`), alongside `<session_id>.settings.json`.
- Importing the memory-arm transcript into the throwaway trial home with
  `mem --home <trial_home> --port <port> ingest --harness droid
  --transcript <path>` exited `0` and stored the session with
  `model="claude-sonnet-4-6"`, the final assistant reply (`assistant_msg`
  with `modelId`, `apiProvider`, `reasoningEffort`, and
  `turn_complete=true`), and all `tool_call` / `tool_result` pairs
  (`ToolSearch`, `agent-memory___recall`, `agent-memory___cite`).
- Because no capture hook runs and Droid does not export
  `AGENT_MEMORY_SESSION` to stdio MCP servers, the trial home holds two
  sessions per memory-arm trial: the `mem-mcp` session
  (`mcp-factory-droid-<uuid>`, `project=<task.project>`, `model=NULL`,
  holding `retrievals`, `context_links`, and the placeholder
  `assistant_msg`) and the imported Droid session (holding the transcript
  events and `model`, with `project` derived from the clone directory
  name).
- On transcript import, cross-session attribution
  (`0006_cross_session_answer_bindings`) bound the MCP citation
  placeholder to the imported assistant reply in `answer_bindings` and
  `effective_answer_bindings` (`resolution_method="captured_cite_turn_v1"`,
  `reason_code="unique_captured_turn"`, with `captured_retrievals`
  populated).
- Attribution matches `<server>___cite`, `<server>___recall`, and
  `<server>___graph` using `AGENT_MEMORY_MCP_SERVER_NAME` (default
  `"agent-memory"`), so the server key in
  `<trial_factory_home>/.factory/mcp.json` must match that name during
  `mem ingest`.

#### What could not be seen

- Behavior on non-Claude models, models with reasoning disabled, and
  custom local model endpoints (`custom:...`), including whether
  `thinking_tokens` or `ttft_ms` are omitted and whether custom local
  model entries in `settings.json` support decoding parameters such as
  temperature or seed.
- Whether `droid exec` emits partial JSON or a terminal `completion` /
  `error` event when terminated mid-run by a runner timeout (`SIGTERM` /
  `SIGKILL`) or an upstream network or rate-limit failure.
- Whether `~/AGENTS.md` or `~/.claude/CLAUDE.md` in real `HOME` would be
  read when real `HOME` is preserved alongside `FACTORY_HOME_OVERRIDE`
  (none of those files existed on the probed machine).
- Whether org-managed settings (`org-managed-settings.cache.json`) can
  override `--settings` keys beyond the hooks, tools, skills, and
  subagents verified above, and how `--append-system-prompt` interacts
  with `--settings`.
- Copy duration and per-trial disk usage for a real memory set (waits
  for user go-ahead and `MEM-20`).

### Statistics (`usefulness/stats.py`, 2026-11-25, MEM-26)

`src/agent_memory/usefulness/stats.py` implements the standard-library
statistical functions with no new dependency and no file I/O:

- `paired_success_summary`: paired success-rate difference with a
  percentile bootstrap interval resampling whole task families with
  replacement (preserving pairs and repeated trials together) for a
  registered seed and resample count, alongside `exact_mcnemar_test`
  (exact two-sided and one-sided binomial test on discordant pairs) and
  `exact_family_sign_test` (exact sign test over family net differences,
  which matches McNemar when every family has one pair and respects
  family independence when families have repeats).
- `cluster_summary`: task-family count, one-way random-effects ANOVA
  intra-class correlation (Donner & Klar / Fleiss), Kish unequal-cluster
  design effect, and effective sample size (`N / DEFF`, clamping
  negative sample ICC to 0 and defaulting conservatively to `rho = 1`
  when repeated trials show zero variance).
- `paired_numeric_summary` and `distribution_summary`: paired
  differences (mean, median, tail quantiles), paired ratios (ratio of
  means and per-pair median/tail quantiles over pairs with positive
  no-memory denominator), and per-arm distributions, all with
  family-clustered bootstrap intervals and Hyndman & Fan type-7 linear
  quantiles.
- `clustered_rate_summary` and `wilson_interval`: denominator, missing
  count, family-clustered bootstrap CI, and closed-form Wilson score
  interval for secondary rates.
- Missing values (`None`) are excluded from estimates and counted
  explicitly; non-finite floats and booleans passed as numbers are
  rejected. Every statistic is checked against an independent worked
  example in `tests/test_usefulness_stats.py`.

### Run files and tasks (`usefulness/store.py`, `usefulness/tasks.py`, 2026-11-25, MEM-21)

`src/agent_memory/usefulness/store.py` and
`src/agent_memory/usefulness/tasks.py` implement the experiment-home
guard, write-once run files, task directory form, per-part hashing,
chronological family-disjoint split, and hidden-test isolation.

#### Written form of a task

Each task lives in its own directory under
`<experiment_home>/tasks/<task_id>/` (never inside this repository). The
directory name is `<task_id>` (`[A-Za-z0-9][A-Za-z0-9._-]{0,63}`).
Every task directory holds:

- `task.json`: required fields `repository` (local path or git URL),
  `commit` (fixed hex git commit SHA, 7 to 64 hex digits; floating refs
  are refused), `project` (the scope memories are queried under),
  `work_done_at` (ISO-8601 date `YYYY-MM-DD` or timezone-aware
  timestamp, normalized to UTC), `task_family` (non-empty string),
  `strata` (non-empty list of unique non-empty strings), and `checks`
  (`{"commands": [{"name": ..., "command": [...], "timeout_s": ...}]}`
  with a non-empty list of named argv commands). An optional `task_id`
  must match the directory name; an optional `exclude_reason` marks a
  task left out of the splits with a non-empty reason code.
- `request.md`: non-empty UTF-8 text given to the agent as the task
  request.
- `required_behavior.md`: non-empty UTF-8 list of required behavior
  written before any trial of the task (part of its checks).
- `hidden_tests/` (optional directory): regular files (no symlinks)
  placed at paths relative to the clone root. These files must not exist
  in the task's clone while the agent works
  (`assert_hidden_tests_absent`) and are copied into the clone only
  after the agent finishes (`install_hidden_tests`), with each file's
  SHA-256 checked against the manifest.

A task missing any required file or field is refused by `load_task`,
naming the missing part.

#### Task manifest and split

`build_task_manifest` loads a task directory tree, separates excluded
tasks with their `reason_code`, verifies an optional `cutoff`
(`work_done_at > cutoff`), validates or computes the split, and writes
`runs/<run_id>/task-manifest.json` once through
`UsefulnessRunStore.write_task_manifest` (a second write is refused).

- Each included task entry stores only metadata and per-part SHA-256
  digests (`repository_commit`, `request`, `checks`,
  `required_behavior`, `hidden_tests`, `project`, `work_done_at`,
  `task_family`, `strata`, `task_json`, per-file `hidden_test_files`,
  and the combined `task_sha256`), never private task text.
- `split_tasks` and `validate_split` require both `calibration` and
  `held_out` to be non-empty, every calibration task's `work_done_at`
  to be strictly earlier than every held-out task's `work_done_at`, and
  no `task_family` to appear in both splits. A task set that admits no
  such split is refused.
- Before starting any trial, `load_verified_task` /
  `verify_task_against_manifest` recomputes every part hash from disk
  and refuses any task that is missing, excluded, or modified in any
  part or hidden test file.

### Memory set (`usefulness/memory_set.py`, `usefulness/cli.py`, 2026-11-25, MEM-20)

`src/agent_memory/usefulness/memory_set.py` and the CLI commands
`mem --home <experiment_home> usefulness memory-set` and
`verify-memory-set` implement immutable memory-set snapshots,
write-once manifests, and per-trial home cloning:

- `make_memory_set` copies `<source_home>/memory.duckdb` and all regular
  files under `<source_home>/blobs/` into
  `<experiment_home>/memory-set/` via a sibling staging directory and
  writes `memory-set/manifest.json` once via `write_once_json`.
  - Refuses the default home as the experiment home
    (`ensure_experiment_home`), refuses nested source/experiment paths,
    refuses overwriting an existing memory set, refuses symlinks under
    `blobs/`, and refuses a source home that `mem serve` is serving
    (checked via read-only DuckDB connection lock and non-empty
    `memory.duckdb.wal`).
  - Records the SHA-256 and byte size of `memory.duckdb` and every blob
    file, the combined `memory_set_sha256`, the applied migration level
    and checksums, the `cutoff` and `last_day` UTC bounds, counts of
    memories by status, scope, and type (and active counts by scope and
    type), and `validity_changes` (distinct memories whose `valid_from`
    or effective end `min(valid_to, expires_at)` falls within
    `[cutoff, last_day]`, with `non_terminal_crossing` excluding
    already `retired`, `superseded`, or `deduplicated` rows).
- `verify_memory_set` recomputes the database, per-blob, and combined
  SHA-256 digests and refuses any missing, extra, or altered file.
- `create_trial_home` verifies the memory set (by default), refuses the
  default home and any non-empty target directory, generates a fresh
  private `token` (`0o600`), and copies `memory.duckdb` and `blobs/`
  into a fresh writable trial home. The memory set itself is never
  written to, and every trial home stays readable after the run.
- `estimate_run_disk_usage` computes the conservative non-CoW baseline
  disk budget (`total_bytes * trial_count`) and optional copy-time
  estimate for memory-arm trial homes.

#### Copy time and disk measurement on a >= 1 GiB synthetic ledger

Measured on 2026-11-25 on macOS (APFS) against a stopped synthetic
ledger with a `1,116,745,728`-byte (`1.04 GiB`) DuckDB file and
`10,485,760` bytes (`10 MiB`, 10 files) of blobs (`1,127,231,488` bytes
/ `1.05 GiB` total):

- `make_memory_set`: `0.166 s` copy, `0.596 s` total including SHA-256
  hashing and DuckDB inspection.
- `create_trial_home(verify=True)`: `0.156 s` copy, `0.555 s` total
  including full SHA-256 re-verification of the memory set.
- `create_trial_home(verify=False)`: `0.276 s` copy (`0.277 s` total).
- Conservative non-CoW baseline disk budget for `N` memory-arm trial
  homes (excluding the immutable memory set itself and per-trial writes):
  - `20` memory-arm trials: `21.00 GiB` (`22,544,629,760` bytes; `~5.5 s`
    copy at the measured APFS rate).
  - `50` memory-arm trials: `52.49 GiB` (`56,361,574,400` bytes; `~13.8 s`
    copy).
  - `100` memory-arm trials: `104.98 GiB` (`112,723,148,800` bytes;
    `~27.6 s` copy).
- On APFS, `shutil.copyfile` uses `fcopyfile`, so unmodified blocks are
  copy-on-write clones and actual physical disk growth is much smaller
  than the conservative logical baseline above; on non-CoW filesystems
  (such as ext4), plan for the full logical baseline plus per-trial
  writes and slower physical copy throughput.

### Single-trial runner (`usefulness/runner.py`, `usefulness/cli.py`, 2026-11-25, MEM-18)

`src/agent_memory/usefulness/runner.py` and
`src/agent_memory/usefulness/cli.py` (`mem --home <exp_home> usefulness
run-trial`) run one trial of a task in either the `memory` or `no_memory`
arm and write an immutable `record.json` under
`<experiment_home>/runs/<run_id>/trials/<trial_id>/`:

- **Pre-flight guards:** Refuses the default home
  (`ensure_experiment_home`) for both the experiment home and any
  `--source-home`. Treats any model without a loopback
  `--model-base-url` as hosted and refuses to start unless
  `AGENT_MEMORY_JUDGE_ALLOW_REMOTE=1` is set (`endpoints.require_egress`).
  Verifies the task against `task-manifest.json` when present in the run
  directory.
- **Fresh clone and isolation:** Clones `task.repository` with
  `--no-hardlinks --no-checkout` into `<trial_dir>/repo`, detaches at
  `task.commit`, strips `origin` and any branches, remotes, or tags
  outside `HEAD`'s ancestry (plus `git gc --prune=now`) so future
  commits are not reachable, asserts hidden tests are absent, and strips
  any repository-configured memory MCP server entries in
  `.factory/mcp.json` or `.mcp.json` in both arms (restoring untouched
  sanitized files before diff capture so runner sanitization does not
  pollute `repo_changes`).
- **Arm symmetry:** In the `memory` arm only, copies a stopped
  throwaway/source home (or initializes a fresh empty home) with a fresh
  per-trial token into `<trial_dir>/trial-home`, starts a dedicated
  `MemoryServer` on a free local port, attaches `mem-mcp` with
  `AGENT_MEMORY_PROJECT=<task.project>` in
  `<harness_home>/.factory/mcp.json`, and allows
  `ToolSearch,MCP:agent-memory` alongside the base tools. In the
  `no_memory` arm, no trial home or server is created and no memory
  tools are attached. Both arms strip `FACTORY_SESSION_ID` and
  `AGENT_MEMORY_*` from the harness subprocess environment, isolate
  `.factory/` via `FACTORY_HOME_OVERRIDE`, disable hooks
  (`hooks.hooksDisabled: true`), disable cloud session sync, disable
  built-in skills, and share identical `--auto` and base tool settings.
- **Record, limits, and stand-in:** `DroidHarnessAdapter` launches
  `droid exec -o stream-json` in its own POSIX process group, enforces
  the external wall-time limit with `SIGTERM` escalating to `SIGKILL`,
  and parses stream events into `tool_calls`, `tokens` (recording every
  unavailable count as `None`, never `0`, including pre-call failures
  with absent `ttft_ms`), `last_reply`, and classified failure
  categories (`timeout`, `permission_denied`, `auth_error`,
  `tool_outage`, `model_refusal`, `harness_error`, `environment_error`,
  `interrupted`). Failed and timed-out trials are retained with their
  records and itemized `wall_time` (`clone_s`, `setup_s`, `harness_s`,
  `teardown_s`, `total_s`) and `repo_changes`. `ScriptedHarnessAdapter`
  and fake-binary tests exercise the full runner without calling a real
  model.

### Recall and citation accounting (`usefulness/accounting.py`, 2026-11-26, MEM-19)

`src/agent_memory/usefulness/accounting.py` and its integration in
`runner.run_trial` import each finished memory-arm trial's transcript
into its trial home and record what recall and citations did under
`record.json`'s `recall_accounting` (`None` in the `no_memory` arm):

- **Pre-trial baseline:** Before invoking the harness in the memory arm,
  `capture_trial_baseline` snapshots pre-existing `sessions`,
  `retrievals`, `context_links`, and placeholder `events` copied from the
  memory set so historical rows are excluded from the trial's counts.
- **Transcript import:** After the harness finishes and before stopping
  the trial `MemoryServer`, `import_trial_transcript` imports the
  transcript via `get_adapter(harness).from_transcript` and
  `capture.pipeline.deliver` with `AGENT_MEMORY_MCP_SERVER_NAME` set to
  the trial's configured memory server name so cross-session attribution
  (`captured_cite_turn_v1`) binds citation placeholders to imported
  replies.
- **Recall classification:** `account_trial_recall` reconciles transcript
  `recall` and `graph` tool calls against the trial's new `retrievals`
  rows and records `made_no_recall` plus per-recall entries classified as
  `returned` (`retrievals.returned > 0`), `miss` (`retrievals.returned ==
  0`), `degraded` (`tool_result` reports `degraded: true` without the
  ledger), or `missing_record` (any recall shown in the transcript that
  the trial ledger does not hold, including zero-item responses with an
  unrecorded or historical `retrieval_id`, tool errors, or missing tool
  results, never counted as `miss`). Any trial ledger retrieval without a
  matching transcript call is also retained as `ledger_only`.
- **Citation counts:** Counts `citations_made`, transcript `cite` calls
  (and `degraded_cite_calls`), `returned_memories_cited_count` (distinct
  memories returned by trial retrievals and declared used via
  `cited_memory` links), `unbound_placeholder_count` (placeholders with
  no binding or a null/invalid target in `effective_answer_bindings`),
  and `single_citation_reply_count` alongside `multi_citation_reply_count`
  for actual assistant replies bound to one vs. multiple citations.
  `account_trial_recall` also accepts a stopped trial home path directly
  (read-only) to verify or recompute counts offline.

### Post-trial check runner (`usefulness/checks.py`, `usefulness/cli.py`, 2026-11-26, MEM-24)

`src/agent_memory/usefulness/checks.py` and
`mem --home <exp_home> usefulness run-checks` execute a task's declared
checks on a finished trial's clone and keep the results beside the trial:

- **Post-run hidden tests and immutability:** Refuses to run before the
  trial's `record.json` exists or if `checks.json` already exists,
  verifies the task against `record.json`'s `task_sha256` and the run's
  `task-manifest.json`, and installs `<task_dir>/hidden_tests/` via
  `tasks.install_hidden_tests` only now (never while the agent is
  working). Writes check results to a separate write-once
  `<trial_dir>/checks.json` (recording `record_sha256` and omitting
  `arm` so the file is safe for blind grading) and leaves `record.json`
  untouched byte-for-byte.
- **Arm symmetry and failure vs. could-not-run:** Executes the exact
  same `task.checks` commands in the same sanitized environment
  (stripping `AGENT_MEMORY_*` and `FACTORY_*`) in both arms, with
  per-check POSIX process-group timeouts (`SIGTERM` -> `SIGKILL`).
  Distinguishes `passed` (`exit_code == 0`), `failed` (ran to exit with
  non-zero exit code), and `could_not_run` (`command_not_found`,
  `permission_denied`, `os_error`, `timeout`, `terminated_by_signal`, or
  `hidden_test_conflict` when the agent's clone already holds a file or
  symlink at a hidden-test path).

### Pair schedule and resumable execution (MEM-22)

`src/agent_memory/usefulness/schedule.py` and the `mem usefulness
schedule`, `mem usefulness schedule-status`, and `mem usefulness
run-schedule` CLI commands fix a run's pair order and within-pair arm
order from a registered integer seed and `task-manifest.json`:

- **Deterministic order and repeats:** `build_schedule` sorts the
  selected split's tasks by `task_id`, expands repeated trials per task
  (`repeats` and per-task `task_repeats` overrides, producing canonical
  pair IDs `<task_id>__r<k>`), shuffles the sorted pair list with
  `random.Random(seed)`, and draws each pair's arm order from the same
  seeded generator. `create_run_schedule` persists `schedule.json` once
  via `UsefulnessRunStore.write_schedule` alongside
  `task_manifest_sha256`; `load_run_schedule` refuses to continue if
  `task-manifest.json` no longer matches.
- **Resumable execution and preserved interruptions:** `run_schedule`
  tracks execution in append-only `schedule-events.jsonl` and assigns
  attempt-scoped trial IDs (`<pair_id>__a<attempt>__<arm>`). Preflight
  checks (egress, source home, task manifest verification) run before
  logging `trial_started` so configuration refusals never create false
  interrupted markers. A trial interrupted mid-run (whether caught and
  recorded with `failure_category="interrupted"` in `record.json`, or
  hard-crashed before `record.json` could be written) is kept intact,
  marked via `record.json` or a write-once `interrupted.json` plus a
  `trial_interrupted` event, and never overwritten in place; resuming
  continues with the unmade trials in seeded order.
- **Explicit retry policy:** `RetryRule` (stored in `schedule.json`,
  defaulting to `max_pair_retries=0`) is the sole rule deciding whether
  a finished pair attempt is run again as `attempt + 1`. A pair is
  retried only when `attempt <= max_pair_retries`, at least one arm did
  not complete, and every non-completed arm's `failure_category` is in
  `retryable_failure_categories`. Retry attempts receive fresh trial IDs
  and an independent deterministic arm order derived from
  `(seed, pair_id, attempt)` so retrying one pair never shifts another
  pair's arm order.

### Registration at the freeze (`usefulness/registration.py`, `mcp_server/__init__.py`, 2026-11-26, MEM-23)

`src/agent_memory/usefulness/registration.py`, `UsefulnessRunStore`,
`runner.py`, `mcp_server/__init__.py`, and the CLI commands
`mem --home <exp_home> usefulness freeze`, `verify-registration`,
`deviate`, and `deviations` implement the write-once registration and
its enforcement:

- **Freeze and write-once storage:** `freeze_registration` validates all
  ten sections under "The registration" (`primary_endpoint`,
  `task_manifest` including the `exact_value` stratum rule and every
  stratum present in `task-manifest.json`, `memory_set`, `models`,
  `memory_tools`, `calibration_settings`, `environment_manifest`,
  `limits`, `invalidation_rule`, `analysis`, and `stopping_rule`), binds
  the live SHA-256 digests of `task-manifest.json` and the verified
  memory set, hashes the `environment_manifest` and `memory_tools`
  wording, refuses while any required field is missing or disagrees with
  the run's artifacts, and writes `runs/<run_id>/registration.json` once
  via `UsefulnessRunStore.write_registration` (`write_once_json`). A
  second write is refused and the store provides no mutation path.
- **Held-out gate and pre-trial enforcement:** `runner.run_trial`
  refuses to start any trial of a `held_out` task when
  `registration.json` is absent (while calibration tasks continue to run
  before the freeze with `registration_sha256: null`). Whenever
  `registration.json` exists in a run, `run_trial` requires task
  manifest verification, runs `verify_registration_for_trial` to confirm
  the live task manifest, memory set (and any explicit `source_home`),
  environment manifest (harness, version, repo commit, allowed base
  tools, memory server name, hardware class, and config overrides),
  model/reasoning effort, wall-time limit, and memory-tool wording all
  match the registration, defaults the memory arm's `source_home` to the
  registered memory set, and records `registration_sha256` in
  `record.json`.
- **Registered MCP tool wording:** `mem-mcp` (`mcp_server/__init__.py`)
  reads `AGENT_MEMORY_MCP_WORDING_FILE` when set and passes the
  registered server instructions and per-tool descriptions to
  `build_server`. In a registered memory-arm trial, `run_trial` writes
  the registered wording to `<harness_home>/memory-tool-wording.json`
  and `DroidHarnessAdapter` passes `AGENT_MEMORY_MCP_WORDING_FILE` in
  `mcp.json`, so trials always expose the registered wording even when
  the installed package's defaults change later.
- **Append-only deviations:** `append_deviation` and `list_deviations`
  append dated deviation rows (`recorded_at`, `reason`, optional
  `metadata`) to `runs/<run_id>/deviations.jsonl` via
  `UsefulnessRunStore.append_deviation`, never rewriting earlier lines.

### Blind trial grading and post-grading attribution (`usefulness/grading.py`, `judge/label_ui/`, 2026-11-26, MEM-25)

`src/agent_memory/usefulness/grading.py`, `UsefulnessRunStore`, the
`"Trial"` subject in `judge/label_controller.py` and
`judge/label_ui/protocol.go`, and the CLI commands
`mem --home <exp_home> usefulness grade`, `grades-status`,
`finalize-grades`, and `attribute` implement blind grading and
post-grading memory-use attribution on top of the shared
`judge.label_frontend.drive` loop:

- **Protocol and shared frontends:** Both the Python `Screen` validator
  and the Go labeling helper's `decodeFrame` accept `"Trial"` as a
  subject alongside existing subjects; `PlainFrontend` renders the same
  `Trial`, `Notes`, `Review`, and `Summary` screens. Judge labeling and
  admission review screens, controls, and tests are unchanged, and
  nothing under `judge/` or `admission/` imports `usefulness/`.
- **Blinded evidence and seeded non-adjacent order:**
  `BlindGradingController` shows only the task request, required
  behavior, task checks and what they gave, repository changes, and last
  reply, scrubbing trial directory paths and `trial_id` from check
  outputs and diffs and omitting the arm, memory tool calls, recall
  accounting, and any ledger data. `order_trials_blind` orders trials
  deterministically from a seed so the order is uncorrelated with the
  arm and never puts the two trials of a pair back to back when at least
  two pairs are present.
- **Grades, arm-leaked flag, edit history, and finalization:** Each
  grade records `met_checks`, `failure_category`
  (`ordinary_wrong_answer`, `timeout`, `tool_outage`, `model_refusal`,
  `evaluator_failure`, `interrupted`), `confident_wrong_reply`,
  `repeated_earlier_error` (on `recurrence`-stratum tasks), `arm_leaked`,
  and an optional literal note. Every save or `--review` correction
  appends a new revision to `runs/<run_id>/grades.jsonl` (preserving full
  history) until `finalize_grades` verifies every finished trial is
  graded and writes write-once `runs/<run_id>/grades-final.json` with
  the SHA-256 of `grades.jsonl`. Once finalized, further grades and
  corrections are refused.
- **Post-grading memory-use attribution:** `MemoryAttributionController`
  and `record_attribution` refuse to open until `grades-final.json`
  exists and still matches `grades.jsonl`. After finalization they show
  the finalized grade, recall accounting, citations, memory tool calls,
  and recalled/cited memories read read-only from the trial's own home,
  appending `harmful_memory_use`, `attempted_invalid_memory_use`, and
  `confident_wrong_linked_to_memory` to `runs/<run_id>/attributions.jsonl`
  without changing any grade.

### Run report (`usefulness/report.py`, `usefulness/cli.py`, 2026-11-26, MEM-27)

`src/agent_memory/usefulness/report.py`, `UsefulnessRunStore.write_report`,
and `mem --home <exp_home> usefulness report` build a deterministic local
aggregate report (`runs/<run_id>/report.md` and `runs/<run_id>/report.json`)
from a run's structured files without publishing anything:

- **Held-out stopping and finalization gates:** Refuses held-out results
  (`split="held_out"` or `"all"`) unless `registration.json` exists and
  matches `task-manifest.json` and `memory-set/manifest.json` (and every
  held-out trial carries that `registration_sha256`), every finished trial
  is covered by a verified `grades-final.json` matching `grades.jsonl`,
  and the run has reached its registered stop (sample size / schedule
  completion across all registered models, a declared resource budget in
  `stopping_rule.stop_at`, or the registered `safety_stop_harmful_uses`
  threshold). Refuses overriding the registered bootstrap seed or
  resample count on held-out reports. Pre-freeze `calibration` split
  reports remain available for reviewing calibration runs.
- **Primary endpoint, strata, models, and exploratory slices:** Reports
  paired task success (with family-clustered bootstrap interval, exact
  McNemar test, exact family sign test, family count, ICC, design effect,
  and effective sample size) for the registered aggregate, for each
  stratum (marking registered exploratory strata), and for each model
  when more than one model is registered or observed (otherwise stating
  the single-model scope limitation). Pairs retried under `RetryRule`
  resolve to their latest attempt while keeping superseded attempts for
  retry-inclusive token/latency accounting and failure reporting.
  Exploratory slices (`recalled_pairs_only` and
  `excluding_arm_leaked_pairs`) are explicitly marked exploratory.
- **Secondary measures with denominators and intervals:** Reports
  repeat-error rate (over recurrence opportunities), harmful memory use
  (combined, wrong action, and attempted retired/expired/out-of-scope
  use, disclosing unattributed passing trials and leaving unattributed
  failures missing), confident wrong replies (memory-linked among memory
  use, all trials per arm, without memory link, and stated failures),
  total tokens and end-to-end/itemized/retrieval/retry wall time (paired
  differences, paired ratios, medians, tail quantiles, preserving
  unavailable fields as missing), recall and retrieval outcomes
  (`made_no_recall`, `returned`, `miss`, `degraded`, `missing_record`
  separately), citations (returned memories declared used, unbound
  placeholders, single-citation replies, with no causal claim), and
  abstention (appropriate non-use, unnecessary recall, unnecessary or
  harmful use, harmful use) — every proportion carrying its denominator,
  family-clustered bootstrap interval, and Wilson score interval.
- **Integrity, limitations, privacy, and determinism:** Lists graded
  non-ordinary and execution-level failure categories, trials whose
  material gave the arm away, every deviation from `deviations.jsonl`,
  and the count of memories whose validity crosses `[cutoff, last_day]`
  from `memory-set/manifest.json`. Reads only structured run metadata
  (never task directories, hidden tests, check outputs, transcripts,
  trial ledgers, replies, diffs, tool calls, failure details, or grade
  and attribution notes), emits no wall-clock generation timestamps, and
  produces identical bytes for `report.md` and `report.json` when rebuilt
  from the same files.

### Evidence availability, ingestion loss, and coverage attribution (`usefulness/grading.py`, `usefulness/report.py`, `usefulness/cli.py`, 2026-11-29, MEM-47)

Post-grading memory-use attribution and the local aggregate run report
record whether needed evidence existed in the memory set and whether
the trial retrieved it, separating write-time ingestion loss, retrieval
coverage misses, and conditional reader utilization without altering
blind grading or the trial runner:

- **Structured attribution fields:** `record_attribution` and
  `MemoryAttributionController` append optional `evidence_in_memory_set`
  (`in_active_memories`, `in_raw_events_only`, `none`, or `None`) and
  `evidence_retrieved` (`yes`, `partial`, `no`, or `None`) alongside the
  existing harm fields in append-only `runs/<run_id>/attributions.jsonl`
  after `grades-final.json` is verified. Legacy attribution records that
  omit these keys keep `None` on load, invalid non-`None` values are
  refused with `UsefulnessError`, and interactive attribution offers a
  `Leave unset (missing)` choice that stores `null` rather than coercing
  missing values to `"none"`, `"no"`, or `0`.
- **Passing memory-arm trials:** `record_attribution`,
  `MemoryAttributionController(..., include_passed=True)`, and
  `mem --home <exp_home> usefulness attribute --include-passed` cover
  passing memory-arm trials alongside failed and confident-wrong trials
  so unconditional coverage and conditional utilization have valid
  denominators, without modifying `grades.jsonl` or `grades-final.json`.
- **Aggregate report summary:** `report.py` adds
  `secondary_measures.evidence_coverage` (and a matching Markdown
  section `Evidence Availability, Retrieval Coverage, and Conditional
  Utilization`) computed strictly from structured attribution fields and
  finalized grades (never transcripts, trial ledgers, or notes) with
  byte-identical deterministic output:
  - *Evidence availability & ingestion loss:* counts and rates for
    `in_active_memories`, `in_raw_events_only`, `none`, and `missing`,
    plus write-time `ingestion_loss_rate`
    (`in_raw_events_only / (in_active_memories + in_raw_events_only)`,
    `None` when denominator is 0).
  - *Retrieval coverage:* counts and full/any/partial/miss rates for
    `evidence_retrieved` (`yes`, `partial`, `no`, `missing`) overall,
    conditioned on trials where evidence existed in the memory set
    (`in_active_memories` or `in_raw_events_only`), and conditioned on
    `in_active_memories`.
  - *Conditional utilization:* pass rates (`met_checks`) conditioned on
    each `evidence_retrieved` and `evidence_in_memory_set` value
    (including `missing`), plus explicit `attribution_completeness`
    counts and a denominator warning whenever passing memory-arm trials
    are unattributed or missing evidence fields.

### Raw-event and multi-arm comparator support (`mcp_server/__init__.py`, `usefulness/arms.py`, `usefulness/accounting.py`, `usefulness/registration.py`, `usefulness/runner.py`, `usefulness/schedule.py`, `usefulness/grading.py`, `usefulness/stats.py`, `usefulness/report.py`, `usefulness/cli.py`, 2026-12-12, MEM-48)

The usefulness pipeline supports registering and running named comparator
arms over the same immutable memory set alongside `no_memory` and
`memory`, while keeping legacy two-arm runs and their reports unchanged:

- **Named comparator arms and MCP tool profiles:** `usefulness/arms.py`
  defines built-in arm specifications (`no_memory`, `memory`,
  `curated_memory`, `raw_event_rag`, `hybrid_layered`) and
  `mcp_server/__init__.py` adds `enabled_tools` filtering to
  `default_tool_wording`, `load_tool_wording_profile`, `build_server`,
  and `mem-mcp` (`AGENT_MEMORY_MCP_WORDING_FILE`). `raw_event_rag`
  exposes raw-event retrieval over the trial home (`recall_events`,
  `event_context`, `cite`) without curated memory tools; `hybrid_layered`
  exposes curated memory and raw-event tools together; `curated_memory`
  exposes the curated memory surface without raw-event tools.
- **Registration freeze and per-arm enforcement:** `registration.py`
  accepts an optional `arms` section (`build_arms_section`) freezing the
  ordered arm list and per-arm `uses_memory_server` and `memory_tools`
  (`enabled_tools`, instructions, descriptions, SHA-256).
  `verify_registration_for_trial` and `verify_registration_artifacts`
  validate the requested arm against the frozen per-arm wording, and
  `runner.py` writes the arm's `enabled_tools` into both the per-trial
  `memory-tool-wording.json` and `record.json`'s `environment`.
- **Multi-arm scheduling and blind grading:** `schedule.py` generalizes
  within-pair arm order to deterministic k-arm permutations, records
  `arms` in `schedule.json` only when the arm set differs from the
  legacy two-arm pair, inherits registered arms when `--arms` is
  omitted, and runs retries across all scheduled arms in the pair.
  `grading.order_trials_blind` prevents any two trials of the same task
  from appearing back to back across k >= 2 arms whenever the
  pigeonhole condition permits; blind evidence and full views conceal
  every comparator arm identity equally, and post-grading attribution
  opens any server-backed arm and displays recalled and cited raw events
  alongside curated memories.
- **Raw-event recall and citation accounting:** `accounting.py` queries
  `retrieval_event_items` (when present) alongside `retrieval_items` for
  recalls recorded through `run_recall` (ADR 0007), reporting
  `returned_event_ids`, `cited_event_ids`, `returned_events_cited_count`,
  and `returned_events_cited_ids` per trial.
- **Pairwise arm contrasts and backward compatibility:** `stats.py` adds
  stdlib-only `pairwise_success_contrasts` and
  `pairwise_numeric_contrasts` using the existing paired estimators.
  `report.py` emits per-arm summaries and all ordered pairwise arm
  contrasts (success rate, total tokens, wall-clock seconds, and
  per-arm failure/leakage counts) for multi-arm runs while leaving
  legacy `memory` vs `no_memory` JSON schemas and Markdown reports
  unchanged without migration.

### Headless `omp 19.9.1` probe and `OmpHarnessAdapter` (`adapters/omp_transcript.py`, `capture/attribution.py`, `usefulness/accounting.py`, `usefulness/runner.py`, `usefulness/registration.py`, `usefulness/cli.py`, 2027-01-01)

A throwaway zero-egress headless probe of `omp 19.9.1` against a local Llama
app server (`llama.cpp/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` on
`127.0.0.1:9931`) established how `omp` executes MCP tools and emits headless
events, and led to `OmpHarnessAdapter` alongside the `toolCommands`
attribution fix:

- **Isolation and MCP config:** `PI_CODING_AGENT_DIR` isolates user state
  away from `~/.omp/agent`, paired with `--untrusted-project --no-extensions
  --no-skills --no-rules --no-context-files --no-lsp --no-pty --no-judge
  --no-spotlight --offline --no-title --auto-approve --max-time <seconds>
  --session-dir <dir> --session-id <uuid> --print --mode json <prompt>`.
  Server-backed arms write `<harness_home>/mcp.json` (with
  `AGENT_MEMORY_AGENT=oh-my-pi`, `AGENT_MEMORY_MCP_WORDING_FILE` when
  present, and explicit `"instructions": true|false`) and pass
  `--only-mcp <server>`. The `no_memory` arm omits `mcp.json` and passes
  `--no-tools --tools <base_tools>`. Both arms pass
  `--tools read,edit,write,bash,grep,glob`, keeping `bash` for MCP Tool
  Commands while excluding `omp`'s built-in memory tools (`retain`,
  `recall`, `reflect`, `memory_edit`, `learn`). Repository MCP stripping
  also covers `mcp.json`, `.omp/mcp.json`, and `.omp/.mcp.json`.
- **MCP server instructions parity vs Droid:** Unlike `droid 1.21.0` (which
  dropped `InitializeResult.instructions`), `omp 19.9.1` injects server
  instructions under `## MCP Server Instructions` by default unless
  `"instructions": false` is set in `mcp.json`. `OmpHarnessAdapter` exposes
  `include_server_instructions` (`--include-server-instructions` /
  `--no-server-instructions`), and `default_trial_config_overrides(...,
  harness="omp")` records `include_server_instructions` in
  `environment_manifest.config_overrides` so registrations pin it.
- **MCP Tool Commands inside `bash` (`details.toolCommands`):** `omp 19.9.1`
  exposes MCP tools under `## MCP Tool Commands` using single-underscore
  sanitized names (`mcp__agent_memory_recall`, `mcp__agent_memory_cite`)
  executed through `bash`, nesting structured metadata inside
  `toolResult.details.toolCommands[i]` (`tool`, `mode`, `exitCode`, `args`,
  and `inner.{serverName, mcpToolName, isError, rawContent,
  structuredContent}`). `omp_transcript.py` extracts `tool_commands` into
  `tool_result.payload` (preserving `mode` and keeping `Redactor` in the
  write path) and fixes `_format_model` so model IDs containing `/` (such as
  `ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M`) retain their provider prefix.
  `capture/attribution.py` and `usefulness/accounting.py` recognize both
  executed `tool_commands` (`mode == "execute"` or absent, ignoring
  `mode == "help"`) and direct single-underscore `mcp__<server>_<op>` calls.
  Multi-command `bash` results reconcile every executed recall and cite.
  *(As built, 2027-01-01 follow-up:)* `omp_transcript.py` records
  `has_inner: bool` on each extracted `tool_commands` entry so
  `capture/attribution.py` (`is_pre_dispatch_tool_command_error`) and
  `usefulness/accounting.py` exclude unambiguous pre-dispatch CLI wrapper
  rejections (`exit_code != 0` with `has_inner is False` and no MCP
  response metadata, where `mem-mcp` was never contacted) from
  `missing_record` recall counts and `cite_calls_in_transcript`, while
  preserving conservative `missing_record` accounting whenever `has_inner`
  is `True` or omitted in legacy stored rows. `parse_omp_stream_events`
  and `usefulness/accounting.py` share `indexed_executed_tool_commands`
  and `tool_command_call_id` so every executed `toolCommands[i]` uses
  `<toolCallId>#cmd:<i>` consistently across single-command, `help`-prefixed,
  and multi-command `bash` calls.
- **NDJSON stream parsing and missing fields:** `parse_omp_stream_events`
  reads `session`, `tool_execution_start`, `tool_execution_end` (including
  executed `result.details.toolCommands`), `turn_end`, and `agent_end`
  (fallback only when no `turn_end` assistant message arrived, avoiding
  double-counting). `omp` emits `input`, `output`, `cacheRead`,
  `cacheWrite`, `totalTokens`, and `duration` (ms) per assistant message,
  with no separate `thinking_tokens` / `reasoning_tokens` or `ttft_ms`
  fields; those stay `None`, never `0`. `factory_credits` stays `None`.
- **Local model URL routing and limits:** `OmpHarnessAdapter._build_env`
  sets `OLLAMA_BASE_URL` (clearing `OLLAMA_HOST`) for `ollama/*` and
  `LM_STUDIO_BASE_URL` for `lm-studio/*`; `llama.cpp/*` probes
  `127.0.0.1:8080` and `127.0.0.1:9931` directly with no documented base-URL
  override env var. All runs still pass through `check_trial_egress` /
  `endpoints.require_egress`. External process-group timeouts back up
  `--max-time`, and exit code `3` (`--max-cost`) and `4` (schema violation)
  map to `harness_error`.
- **CLI wiring:** `mem usefulness run-trial` and `run-schedule` accept
  `--harness droid|omp` (default `droid`), `--omp-bin`, and
  `--include-server-instructions/--no-server-instructions`. `mem usefulness
  freeze` accepts an optional `--harness` check against the spec's
  `environment_manifest.harness`.
- **Not yet updated:** live `omp` extension capture
  (`src/agent_memory/adapters/omp/mapper.ts`) was not updated in this pass;
  it still reads only top-level `details.serverName` / `details.mcpToolName`
  rather than `details.toolCommands`. Historical and usefulness-trial
  imports use `omp_transcript.py`.

## Runs

None yet. A run is listed here with the SHA-256 of its registration when
it is frozen, and with the date of its report when it ends.
