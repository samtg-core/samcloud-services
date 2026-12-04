# changes — one file per change

A pull request records what it changed in its own file here, not at the top of
`CHANGELOG.md`. Two open pull requests never edit the same file, so the one that
merges second still merges clean.

- **Name:** `YYYY-MM-DD-<slug>.md`, for example `2026-12-03-hermes-client-follow-profile.md`.
  Use the date you write it, and a slug in lower case with hyphens. The branch name usually serves.
- **Content:** one entry, as it will read in `CHANGELOG.md`: a first line
  `## YYYY-MM-DD — <what changed>` with the same date, then its bullets. No version:
  the deploy host assigns that.

`python3 scripts/changelog.py check` checks every entry here, and
`tests/test_changelog_fragments.py` runs it. `python3 scripts/changelog.py show` prints `CHANGELOG.md` with the waiting
entries folded in, newest first. The maintainer runs `python3 scripts/changelog.py fold`
in a pull request of its own, which moves them into `CHANGELOG.md` and deletes these
files. Until then, `CHANGELOG.md` plus this folder is the full record.
