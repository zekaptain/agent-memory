# Working on the documents

This guide applies to changes under `docs/`, and to acting on what a
document there says, on top of the root `AGENTS.md`.

## Layout

`docs/` has two subfolders: `docs/humans/` for user-facing guides and
`docs/agents/` for specs, architecture, decision records, research, archives,
and agent-skill configuration.

## What each document is

- `docs/humans/`: human-facing guides (`index.md`, `getting-started.md`,
  `usage.md`, `faq.md`, `contributing.md`).
- `docs/agents/phase-1-spec.md`: capture, spool, adapters, and MCP tools.
- `docs/agents/judge-experiment-spec.md`: the judge design for new runs and its
  dated "As built" notes. The logs of exp1 to exp4 are in
  `docs/agents/archive/judge-experiments.md`, and the definitions only stored
  runs still use are in `docs/agents/archive/judge-earlier-versions.md`. Check
  the later amendments and current code before implementing.
- `docs/agents/admission-spec.md`: production admission, fitted approver,
  admission review, and calibration/held-out safeguards.
- `docs/agents/logic-hardening-spec.md`: lifecycle, coverage, attribution,
  `mem audit check` preflight, and rollout policy.
- `docs/agents/judge-how-to.md`: step-by-step experiment commands.
- `docs/agents/memory-utility-evaluation-spec.md`: the design of the usefulness
  experiment, the plan of its build, and dated "As built" notes for the
  pieces implemented so far.
- `docs/agents/parametric-consolidation-spec.md`: a draft research proposal, not
  implemented functionality or authorization to add its proposed migration.
- `docs/agents/agent-memory-literature-review.md` and `docs/agents/paper/`:
  research grounding, separate from the runtime's feature contract.
- `docs/agents/adr/`: decisions that are hard to reverse and would surprise a
  reader.
- `docs/agents/archive/`: superseded design text and experiment logs, kept for
  the record. Nothing there is a contract.
- `docs/agents/issue-tracker.md`, `docs/agents/triage-labels.md`,
  `docs/agents/domain.md`, and `docs/agents/issue-writing.md`: what the agent
  skills read to find this repo's issue tracker, triage labels, and domain
  docs. Written by `/setup-matt-pocock-skills`; edit the files directly to
  change them. `issue-writing.md` is this repo's own: how issues and projects
  are worded, which overrides a skill's template.

## Research edits

For research edits, verify claims and bibliography metadata against primary
sources. Separate peer-reviewed results, preprints, and vendor claims;
state what remains unverified rather than inheriting an earlier session's
confidence. If editing the paper, rebuild `docs/agents/paper/paper.pdf` from the
LaTeX/BibTeX sources and check citations and layout warnings.
