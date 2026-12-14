# PhysAI-Zen: the blog

The source of the blog at <https://zukskywalker.github.io/PhysAI-Zen/>.

- [`docs/_posts/`](docs/_posts/) has the chapters: three on modern AI seen through statistical physics (IsingGPT, the Decision Transformer, maximum-entropy reinforcement learning), one on cooling GPUs in space, and one on Langton's ant.
- [`docs/downloads/langtons-ant-2026-12-14.zip`](docs/downloads/langtons-ant-2026-12-14.zip) is the archive of the chapter on Langton's ant: the Lean 4 development and the programs behind the claim for three black cells. Its file `proofs/langtons_ant/README.md` says how to check them.
- [`docs/physics_primer.md`](docs/physics_primer.md) has the physics that the first three chapters use.

Jekyll builds the site ([`.github/workflows/jekyll.yml`](.github/workflows/jekyll.yml)). The text and the figures are licensed under [CC BY-SA 4.0](LICENSE).
