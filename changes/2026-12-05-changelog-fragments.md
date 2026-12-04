## 2026-12-05 — The changelog is one file per change

- **A pull request's changelog entry is now its own file**, `changes/YYYY-MM-DD-<slug>.md`, headed `## YYYY-MM-DD — <what changed>`, not an edit at the top of `CHANGELOG.md`. Every pull request added its entry at the top of `CHANGELOG.md`, so whichever of two open pull requests merged second conflicted there. samcloud made the same move on 3 Dec (samcloud #66). Five of its open pull requests still needed their entries moved on 5 Dec (samcloud ticket 1216).
- **`scripts/changelog.py`**, the same script as samcloud's, checks the entries (`check`), prints the changelog with them folded in, newest first (`show`), and moves them into `CHANGELOG.md` (`fold`). The maintainer folds in a pull request of its own. `tests/test_changelog_fragments.py` tests it and checks this repository's entries.
- `CLAUDE.md`, `README.md` and `changes/README.md` say where an entry goes.
