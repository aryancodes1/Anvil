"""update_plan and verify: the tools that make the agent show its steps and prove its work."""
from __future__ import annotations

from typing import Any

from ..verify import Check, all_passed, run_checks, summarize
from .base import Tool, ToolContext, ToolError, ToolResult

STATUSES = ("pending", "in_progress", "done", "failed")
STATUS_ALIASES = {"todo": "pending", "not_started": "pending", "not started": "pending", "open": "pending",
                  "in progress": "in_progress", "in-progress": "in_progress", "active": "in_progress", "doing": "in_progress",
                  "completed": "done", "complete": "done", "finished": "done", "error": "failed"}
TITLE_KEYS = ("title", "step", "name", "description", "task", "text")
EXAMPLE = '{"steps": [{"title": "Fix add() in calc.py", "status": "in_progress"}, {"title": "Verify", "status": "pending"}]}'


class UpdatePlan(Tool):
    name = "update_plan"
    description = (
        "Show the user your step-by-step plan and keep it current. Call it before changing code "
        "(2-7 concrete steps, the last one being verification), and again whenever a step starts, "
        "finishes or fails. Send the whole list each time."
    )
    parameters = {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "status": {"type": "string", "enum": list(STATUSES)},
                    },
                    "required": ["title", "status"],
                },
            },
        },
        "required": ["steps"],
    }

    def summary(self, args: dict[str, Any]) -> str:
        steps = args.get("steps") or []
        done = sum(1 for s in steps if isinstance(s, dict) and s.get("status") == "done")
        return f"{done}/{len(steps)} steps done"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        steps = []
        raw = args["steps"]
        if not isinstance(raw, list):
            raise ToolError(f"steps must be a list, e.g. {EXAMPLE}")
        for i, s in enumerate(raw, 1):
            # small models name the fields freely ("step", "description", plain strings): accept the obvious ones
            if isinstance(s, str):
                s = {"title": s}
            title = next((s.get(k) for k in TITLE_KEYS if isinstance(s, dict) and isinstance(s.get(k), str)), None)
            if not title or not title.strip():
                raise ToolError(f"step {i} needs a title, e.g. {EXAMPLE}")
            status = str(s.get("status") or "pending").strip().lower()
            status = STATUS_ALIASES.get(status, status)
            if status not in STATUSES:
                raise ToolError(f"step {i} status must be one of {', '.join(STATUSES)}")
            steps.append({"title": title.strip(), "status": status})
        if not steps:
            raise ToolError("the plan needs at least one step")
        if sum(1 for s in steps if s["status"] == "in_progress") > 1:
            raise ToolError("only one step can be in_progress at a time")
        ctx.plan = steps
        done = sum(1 for s in steps if s["status"] == "done")
        return ToolResult(f"plan updated: {done}/{len(steps)} done")


class Verify(Tool):
    name = "verify"
    description = (
        "Run the project's deterministic checks (tests, type check, lint, build) and report pass/fail per "
        "check with the failing output. With no arguments it runs the checks detected for this project. "
        "Pass commands (e.g. ['python3 -m pytest -q tests/test_x.py']) to run them as well; the project's own "
        "checks always run too. Commands that pass are remembered and re-run before the task can finish."
    )
    parameters = {
        "type": "object",
        "properties": {
            "commands": {"type": "array", "items": {"type": "string"},
                         "description": "Optional extra commands to run in addition to the detected checks."},
        },
    }
    read_only = False  # runs project code: goes through the permission layer

    def summary(self, args: dict[str, Any]) -> str:
        cmds = args.get("commands")
        return "; ".join(map(str, cmds)) if cmds else "project checks"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        cmds = [c for c in (args.get("commands") or []) if isinstance(c, str) and c.strip()]
        extra = [Check(c.split()[0], c) for c in cmds]
        # the model's commands run alongside the project's checks, never instead of them
        checks = ctx.checks()
        known = {c.command for c in checks}
        checks += [c for c in extra if c.command not in known]
        if not checks:
            raise ToolError("no checks detected for this project. Write a deterministic test for the change, "
                            "then call verify with commands=[...] that runs it (e.g. 'python3 -m pytest -q').")
        results = run_checks(checks, ctx.root, should_stop=ctx.should_stop)
        ctx.record_verification(results)
        if cmds and all_passed(results):
            ctx.remember_checks(extra)
        verdict = "ALL CHECKS PASSED" if all_passed(results) else "CHECKS FAILED"
        return ToolResult(f"{verdict}\n{summarize(results)}", is_error=not all_passed(results))
