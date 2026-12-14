# 01_research - why Anvil is shaped this way

One job: record the failure modes of existing coding harnesses that Anvil is designed against.

## Inputs
- Reference (every run): public write-ups listed under Sources in `weaknesses.md`

## Process
1. For each weakness, name the failure, the design answer, and the module that implements it.
2. A weakness with no module is a gap: add it to the next steps in `../../CONTEXT.md`.

## Outputs
- `weaknesses.md`

## Check
Every row in `weaknesses.md` names a module that exists under `src/anvil/`.
