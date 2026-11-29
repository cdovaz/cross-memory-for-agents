# Contributing & Commit Guidelines

## Commit Best Practices
- Use **Conventional Commits** (`feat:`, `fix:`, `docs:`, `chore:`, `test:`, `refactor:`).
- Keep commits atomic and focused on a single logical change.
- **No AI attribution trailers** (do not add `Co-authored-by` or tool signatures).
- Run `uv run python tests/test_core.py` before committing and ensure all tests pass.
- **Always update `README.md`** whenever adding, changing, or removing MCP tools, CLI commands, or configuration options.
