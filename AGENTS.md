# Development Rules

- Keep this project focused on TCP inference. Training, datasets, annotation/review UIs and historical experiments belong in the external offline backup documented in README.md.
- Write simple, readable code with meaningful English identifiers. Remove unused imports and duplication; avoid unnecessary dependencies and abstractions.
- Begin every source file with a short Uzbek purpose comment. Add concise Uzbek comments above important functions and complex logic.
- Preserve the current TCP protocol. V3 is the default experimental model; keep V1/V2 rollback usable. Do not change the active model or train unless explicitly requested.
- Preserve V3 and V1/V2 rollback checkpoints, original samples and company client files. Never delete original datasets, annotations, models or company files without permission.
- Before moving offline resources, inspect running processes. Do not move resources used by running training/evaluation jobs. Stop other active workflows only with authorization.
- Verify external backups against original hashes before removing working copies. Preserve uncommitted changes and uncertain assets in that backup.
- Keep generated annotations and runtime cache under ignored `output/`. Tests must clean up their temporary outputs. Do not add cleanup scripts or historical audit reports to this runtime project.
- Run all runtime regression tests with `RUN_MODEL_TESTS=1` using the existing inference environment and local loopback access. Report failures and skips honestly.
- Source `~/.local/share/codex-skills/activate` in each invocation using isolated skill tooling. Keep that tooling separate from project runtimes; reuse installed dependencies and existing authentication. Never expose secrets or bypass sandbox restrictions.
- Do not modify unrelated files, install packages or deploy without authorization. Never commit or push automatically.
- On completion, briefly summarize changes, list created/modified files, report tests and remaining issues, and suggest one short English Conventional Commit message.
