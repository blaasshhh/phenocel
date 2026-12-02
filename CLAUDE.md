# CLAUDE.md — PhenoCel

@AGENTS.md

## Claude Code Notes (Multi-Provider Repo)
- **Canonical rules live in `AGENTS.md`** (imported above). Never duplicate rules here; update `AGENTS.md` instead so all harnesses in T3 Code (Claude Code, Antigravity, Codex) stay synchronized.
- **Skills:** Project skills are discovered via `.claude/skills/` (thin bridges pointing to the canonical runbooks in `.agents/skills/`).
- **Subagents:** Specialist subagents are available via `.claude/agents/` (`phenocel-inference-gpu`, `phenocel-bio-math`, `phenocel-mcp-platform`, `phenocel-viz-docs`, `phenocel-scientific-reviewer`), matching `.agents/plugins/phenocel-team/agents/`.
- **Dual-thread T3 Code workflow:** Use skill `phenocel-architect` when operating as the **Architect/Reviewer** thread, and `phenocel-executor` when operating as the **Executor** thread.
