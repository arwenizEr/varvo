# Contributing

Contributions are licensed under the [Apache License 2.0](LICENSE), the same licence as the project.

Sign off every commit with `git commit -s`. The sign-off certifies the [Developer Certificate of Origin 1.1](https://developercertificate.org): you wrote the change, or have the right to submit it under this licence.

Before you open a pull request, read [`CLAUDE.md`](CLAUDE.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the project's rules, and run `cargo test`. Every pull request also runs the Linux tests on GitHub (`.github/workflows/ci.yml`: the unit tests, the crash tests and the encrypted suite); macOS isn't run there, so run the tests on a Mac yourself. If you changed an example in `README.md` or `docs/guide`, also run `bench/.venv/bin/python bench/tests/test_docs.py`, which runs every whole example and checks what it prints. Add a line to `CHANGELOG.md` under "Unreleased" for a change users would notice, and list a change to the format under "Format" with its spec finding number.
