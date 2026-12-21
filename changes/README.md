# Writing News Fragments for the Changelog

This `changes/` directory contains "news fragments": small Markdown (`.md`) files describing a change in a few sentences.
When making a release, run `towncrier build --version <VERSION>` to consume existing fragments in `changes/`
and insert them as a full changelog entry at the top of `CHANGES.md` for the released version.

News fragment filenames consist of the pull request number and the changelog category (see below).
A single change can have more than one news fragment, if it spans multiple categories.

## Change Log Categories

Make a news fragment for every relevant category affected by your change.

- `<PR#>.breaking.md`: Add this fragment if your change **breaks public API**, describing what the user needs to change
- `<PR#>.feature.md`
- `<PR#>.fix.md`
- `<PR#>.docs.md`
- `<PR#>.other.md`

