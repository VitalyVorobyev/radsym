# Contributing to radsym

Thanks for your interest in radsym. The rules the code follows, the checks CI runs and the release steps are in
[`CLAUDE.md`](CLAUDE.md); they apply to people and coding agents alike. Why things are the way they are is in the
[design notes](docs/design.md), and open work is in the [roadmap](docs/ROADMAP.md).

- Test a new algorithm on synthetic scenes with known geometry (`crates/radsym/tests/support`) and assert numbers: centre
  error, convergence, overlap.
- Benchmark a hot path before and after changing it; see [performance](docs/performance.md).
- Add a line to the Unreleased section of `CHANGELOG.md` for anything a user can notice.
