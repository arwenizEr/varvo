# Releasing

This is the release checklist. A step that fails stops the release.

## Accounts and tokens

Each registry needs an account and a token, kept on your machine and never in the repository: `cargo login` for crates.io (token from crates.io/settings/tokens), a PyPI API token for `twine` or `maturin upload` (pypi.org/manage/account/token), and `npm login` for npm. A version, once published, can never be uploaded again on any of the three, so check `cargo publish --dry-run -p varvo-core` and `npm pack --dry-run` first.

## Before

1. `main` is clean (`git status`) and every merged change a user would notice has a line in `CHANGELOG.md` under "Unreleased".
2. Tests pass on macOS:
   ```bash
   cargo test --release
   cargo test --release --test crash -- --ignored
   (cd crates/varvo-core && cargo test --release --features test-encrypt)
   (cd crates/varvo-node && npm run build && npm test && npm run typecheck)
   for t in bench/tests/test_*.py; do HF_HUB_OFFLINE=1 bench/.venv/bin/python "$t" || exit 1; done
   ```
3. Tests pass on Linux, through Docker (the command in `CLAUDE.md`, "Commands").
4. The docs' examples run: `bench/.venv/bin/python bench/tests/test_docs.py`.
5. The conformance kit passes (`conformance/README.md`).

## Version

6. Pick the version. While the format is a draft (0.x), any change listed under "Format" in the changelog raises the minor version, and its changelog line says whether stores written before it open as they are (caches rebuilt once, `docs/guide/operations.md`, "Upgrading Varvo") or must be copied.
7. Set it in one commit: `Cargo.toml` (`[workspace.package] version`, which every crate takes), `crates/varvo-node/package.json`, the `varvo-core = { version = ... }` lines of the crates that depend on it (`grep -rn 'varvo-core = ' crates`), and the adapters' `pyproject.toml` files. The Python wheel takes the crate's version.
8. In `CHANGELOG.md`, rename "Unreleased" to the version and date, and start a new empty "Unreleased".
9. Open a pull request with that commit, merge it, and tag the merge: `git tag -a vX.Y.Z -m "Varvo X.Y.Z" && git push origin vX.Y.Z`.

## Build and publish

10. Wheels: `crates/varvo-py/build-wheels.sh` (macOS universal2, Linux x86_64 and aarch64, abi3). Install one in a fresh virtual environment and run the quickstart's Python example before uploading with `twine upload target/wheels/*`.
11. Rust: `cargo publish -p varvo-core` (the other crates have `publish = false`).
12. Node: `crates/varvo-node/build-binaries.sh` builds the four native files (macOS arm64 and x64, Linux x64 and arm64 for glibc 2.17 and newer) next to `index.js`, which loads the one for its platform. Then `npm publish --access public --otp=<code>` from `crates/varvo-node`: npm asks for the two-factor code on every publish.
13. Adapters: `python -m build` and `twine upload` in each `adapters/*` folder, after the wheel they depend on is live.
14. Write the GitHub release from the version's changelog section.

## After

15. Install each package from its registry on a clean machine (or container) and run the quickstart.
16. Note anything that went wrong in this file.

## Notes from past releases

- **0.1.0.** Installing the wheel in a fresh virtual environment found that `varvo[mcp]` failed on Python 3.9: the `mcp` package needs 3.10. The extra now brings `mcp` only on 3.10 and later, and fastembed everywhere, since `varvo.Memory` needs it. Test step 10 on the oldest Python the package supports, and with each extra. The packages also had no README, so their registry pages would have been empty: each has its own now (`crates/varvo-core`, `crates/varvo-py`, `crates/varvo-node`). On macOS, Docker (colima) shares only the home folder with its containers: pass other files on stdin.
