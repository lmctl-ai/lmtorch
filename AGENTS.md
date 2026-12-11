# AGENTS.md

lmtorch is a CPU-only native tensor/autograd host for lmscript (`_lmcode_` blocks), built from static libtorch.

- Start at [durable-memory/index.md](durable-memory/index.md); read `durable-memory/status.md` first.
- Build: `scripts/build-libtorch.sh`, then `scripts/build-native.sh`. Test: `./test.sh` (CI runs it on every platform).
- Code and `./test.sh` take precedence over notes. Example expectations in `test.sh` must match `examples/*.lms` output.
- CI is slow (cold libtorch builds take hours); use `workflow_dispatch` with `only=<platform>` to iterate.
- Never commit secrets (`scripts/no-secrets.py` runs in CI). Notes are Markdown only, no emoji, no transcripts.
- The memory index is maintained by hand here (no npm tooling); update `durable-memory/index.md` when adding a chapter.
