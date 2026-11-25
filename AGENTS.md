# AGENTS.md

Guide for AI coding agents working on `taflow`: a pure-Rust technical-indicator
library with PyO3/NumPy Python bindings. Every indicator works in two modes: **streaming**
(one value or bar at a time) and **batch** (whole arrays).

## Workflow (IMPORTANT)

- **Edit locally, build and test on the server.** Source lives in
  `C:\claude-tg\indicators\taflow` (Windows). The Rust and Python toolchain is
  only on `ssh ubuntu-cp`, at `/home/ubuntu/indicators/taflow`.
- **Never edit files on the server.** Change them locally, then sync. The sync replaces
  `src/`, `tests/`, `examples/` and `tools/` on the server wholesale:

  ```bash
  cd /c/claude-tg/indicators/taflow && \
  tar --mode='a-x,a+X' -czf - Cargo.toml Cargo.lock pyproject.toml README.md AGENTS.md CLAUDE.md LICENSE-MIT LICENSE-APACHE NOTICE src tests examples tools | \
  ssh ubuntu-cp 'cd /home/ubuntu/indicators/taflow && rm -rf src tests examples tools && tar xzf -'
  ```

  `--mode='a-x,a+X'` stops Git Bash from marking files that start with `#![` as executable,
  which git would otherwise report as changes on the server.

- **`Cargo.lock` comes back from the server.** If a build on the server changes
  `Cargo.lock` (for example after a rename or a dependency change), copy it back before
  committing, so the committed file is the one cargo generated:
  `ssh ubuntu-cp 'cat /home/ubuntu/indicators/taflow/Cargo.lock' > Cargo.lock`.

- **Fix everything, then push, then run the full check.** Repeat until everything is green.
  No shortcuts: never weaken, skip or delete a test to get a pass, and never fake results.
- **Report exact numbers** (warnings, tests passed and failed), and say what was not verified.
- **Git:** the repo is `github.com/manojvermamv/taflow` (private), branch `main`. Commit and
  push only when asked. The server copy is a git checkout of the same repo. After a push,
  bring the server to the same commit with
  `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' pull --ff-only`
  (HTTPS through the server's `gh` login; no global git config changes).
- **Audits:** when asked for one, run independent read-only auditors in parallel. They
  report; the main agent checks their claims against the code and applies the fixes.
- **Scratch work** (experiments, generated patches, planted-error checks) goes in a `/tmp`
  copy on the server with its **own** build folder, for example
  `CARGO_TARGET_DIR=/tmp/scratch-target`. Never point it at the project's `target/`: tests
  embed their source path (`env!("CARGO_MANIFEST_DIR")`), and cargo can reuse a scratch
  build in the real project, which then reads files from the deleted copy. Delete the copy
  and its target folder afterwards.

## Commands (run on the server)

**Rust is not kept installed** on the server (removed on 2026-11-25 to free space; Windows has
none either). Before the first build, check with `command -v cargo` and install it if missing
(about 2 minutes, user-local, no sudo):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -c clippy,rustfmt
```

`tools/build_wheels.sh` adds the cross-compile targets, maturin and zig by itself. When the work
is done and nothing more needs building, remove it again with `rustup self uninstall -y`, and
delete `target/` and the `/tmp` build folders.

```bash
ssh ubuntu-cp
cd /home/ubuntu/indicators/taflow && . ~/.cargo/env

cargo check --all-targets && cargo check --all-targets --features python
cargo check --all-targets --features python,parallel   # what the Python wheel is built with
cargo clippy --all-targets && cargo clippy --all-targets --features python
cargo doc --no-deps
cargo test && cargo test --features python
cargo test --test test_streaming_parity          # one test file

# Python (create the venv once if it is missing)
python3 -m venv /tmp/ind-venv && . /tmp/ind-venv/bin/activate && pip install -q numpy
pip install -q --force-reinstall --no-deps .
cd /tmp && for t in quick_test input_types_test constructors_test batch_and_classes_test streaming_parity_test readme_test extra_test reference_test gil_test streams_test catalog_test; do
  python /home/ubuntu/indicators/taflow/examples/$t.py; done
```

Run the Python scripts from `/tmp`, not from the crate directory, so the installed package
is imported rather than local files.

## Definition of done

All of these must hold, with and without `--features python`:

- `cargo check`, `cargo clippy --all-targets` and `cargo doc`: **0 warnings**.
- `cargo test`: all pass.
- All eleven scripts in `examples/` (`*_test.py`) print their final `OK` line.
- The local copy and the server copy are identical, and after a commit `git status` is
  clean in both (compare with `md5sum` or `git status`).

## Layout

- `src/core/`: `traits.rs` (`Indicator`, `ValueIndicator`, `BarIndicator`, `MovingAverage`),
  `types.rs` (`Bar`, `IndicatorError`), `ring_buffer.rs`, `validate.rs` (parameter checks),
  `rolling.rs` (internal `RollingSum`, `min_max`, `median`).
- `src/{average,momentum,oscillators,trend,volatility,volume,statistics,cycles,filters,metrics,ict,reversals,numerics,channels,helpers}/`:
  indicators by domain. Batch-only helper functions are named `*_slice`.
- `src/batch.rs`: the `Batch` namespace (slice in, vector out).
- `src/sweep.rs`: `sweep_periods` (many periods, parallel with the `parallel` feature).
- `src/python/mod.rs`: Python classes, core `py_*` functions and the `gil_free` helpers;
  `src/python/ta_batch.rs`: other `py_*` functions; `src/python/streams/`: generated streaming
  classes; `src/python/catalog.rs`: `catalog()` and `py_sweep`; `src/python/robust.rs` and
  friends: the reference-matching additions.
- `tools/`: wheel build and check (`build_wheels.sh`, `verify_wheels.sh`), install scripts for
  other projects (`install_taflow.ps1`, `install_taflow.sh`, `make_wheelhouse.py`), and
  `reference_fixtures.py`.
- `tests/`: `test_parity.rs` (against the `ta-lib` crate), `test_streaming_parity.rs`
  (streaming vs batch, bar by bar), `test_constructors.rs`, `test_readme_counts.rs`
  (README indicator count vs code), plus older suites. README Rust blocks run as doc tests.
  `tests/extra_*.rs` test the ported indicators, with shared helpers in `tests/common/mod.rs`.
- `src/<domain>/extra/` and `src/average/{iir_extra,fir_extra}/`: ported indicators (see below);
  `src/python/extra/`: their Python functions; `src/core/compensated.rs`: bias-corrected EMA.
- `examples/*_test.py`: Python check scripts, not demos; `examples/extra/` holds the per-group
  checks run by `extra_test.py`.

## Rules

- **Pure Rust, vendor-neutral.** No C code, no JS runtime, no framework lock-in. Never add
  third-party product names (for example openalgo, nautilus, TA-Lib) to file, module, type
  or function names, docs or comments. The `ta-lib` crate is a **dev-dependency only**, used
  as a reference in tests. One exception: `tools/reference_fixtures.py` is a dev tool that
  must import and name the reference Python SDK it runs; it is not part of the library.
- **Reference fixtures.** `tests/fixtures/reference/*.txt` hold inputs and expected outputs
  made by running reference implementations (`tools/reference_fixtures.py`; its docstring says
  how to regenerate). Never hand-edit them or copy numbers into them; `tests/test_reference.rs`
  and `examples/reference_test.py` read them.
- **Never downgrade the public API.** Changes are additive. Keep existing signatures and
  behaviour. Something that used to succeed must not start to panic. If something must go
  (for example an empty placeholder type), say so explicitly first.
- **Avoid over-engineering.** No builder crates, proc-macros or new traits for small gains.
  Prefer the smallest change that is correct, documented and tested.
- **Streaming and batch must agree.** A batch function either runs the streaming struct, or
  has its own code plus a bar-by-bar test in `tests/test_streaming_parity.rs`.
- **Streaming cost:** fixed memory (ring buffers), and O(1) per update where possible.
  Running sums are recomputed exactly every 10,000 updates (see `RollingSum`) so they cannot
  drift. Window min/max, median and mode may scan the window; document it.

### Constructors

- Every type with parameters has `new_checked(..) -> IndicatorResult<Self>`. It is strict:
  it returns `InvalidPeriod` / `InvalidParameter` (via `core::validate`), rejects NaN, and
  never substitutes a value.
- Older types also have `new(..)`. Keep its historical behaviour. Document `# Panics`, or
  `# Fallbacks` when it quietly replaces bad input.
- Add `pub const DEFAULT_*` and `impl Default` only where a textbook setting exists. Plain
  moving averages have none.
- Doc sections: `# Errors`, `# Panics`, `# Fallbacks` where they apply.

### Numerics conventions

- EMA (and everything built on it) seeds with the SMA of the first `period` values.
- ATR and ADX use Wilder smoothing starting from the second bar (bar 0 has no previous close).
- OBV starts at the first bar's volume; NVI starts at 1000 (`NVI_BASE`); flat-series RSI is 50.
- Skip non-finite inputs (`if !val.is_finite() { return self.value }`, `bar.is_valid()`).
- Output is NaN (or `initialized() == false`) until warm-up ends.

### Ported indicators (mihakralj/pinescript, MIT)

The `extra` modules (`src/<domain>/extra/`, `src/average/{iir_extra,fir_extra}/`) hold
indicators ported from mihakralj/pinescript (MIT; see `NOTICE`). Their docs say
`Ported from mihakralj/pinescript (MIT), indicator \`<id>\`.` They follow the original
formulas exactly, so some conventions above differ for them:

- **Warm-up as in the original.** Many use a bias-corrected EMA (`core::compensated`), which
  divides by `1 - (1 - alpha)^n` and gives a value from the first bar. Output is NaN exactly
  where the original has no value. taflow's older types (EMA, ATR, ...) are unchanged.
  Exception: where the original draws a value on an earlier bar than the one that completes
  it (MLP, TTMSCALPER), the value is given on the completing bar instead, with no look-ahead;
  the type's docs say so.
- **Non-finite input** is skipped as above; in batch it gives NaN at that position.
- **Strict parameters:** where the original clamps or falls back, `new_checked` rejects the value.
  These types have no `new(..)`.
- **Reference values** in `tests/extra_*.rs` were taken from the original implementation on the
  shared 800-bar market in `tests/common/mod.rs`; do not change them to make a test pass.
- **Duplicates are not ported.** An original whose formula matches an existing type (only the
  warm-up differs) is left out. When a name is taken, the new type gets a suffix
  (for example `VIDYA_SD`, `KVO_COMP`).
- **Python:** each has a `py_*` function in `src/python/extra/<group>.rs` (no class), checked by
  `examples/extra/<group>.py`, which `examples/extra_test.py` runs. Default guard asserts sit
  at the top of each group file.

### Python bindings

- `#[pyclass(module = "taflow", name = "...")]`, a docstring with Args and Raises, and
  `update(...)`, getters, `initialized` and `reset()` on every class.
- Construct with `new_checked(..)?`. `IndicatorError` converts to `ValueError` automatically.
- Array inputs: `ArrayIn<'py>` plus `as_f64(&x)`, which accepts lists, int, float32 and
  strided arrays. Multi-input functions call `check_same_len(&[..])?`.
- Defaults in `#[pyo3(signature = ...)]` are **literal numbers**, because PyO3 shows a
  constant path as `...` in `help()`. Every literal needs a matching
  `assert!(Type::DEFAULT_X == literal)` in the `const _: () = { ... }` block at the top of
  `src/python/mod.rs`, so the build fails if they drift apart.
- Python class parameter names and defaults match the corresponding `py_*` function.
- **GIL:** every `py_*` function computes through `gil_free(py, &[slices], |s| ...)` (inputs
  copied, GIL released at `GIL_RELEASE_MIN_LEN` values or more) or `gil_free_owned(py, len, || ...)`
  for data it built itself (for example `Vec<Bar>`). Validate and parse before, convert to NumPy
  after; never let a closure read a NumPy-backed slice. `examples/gil_test.py` checks it.
- **Streaming classes for single-input indicators** are generated with `stream_class!` in
  `src/python/streams/`; add one there for a new single-input indicator (checked by
  `examples/streams_test.py`). `py_sweep` (in `src/python/catalog.rs`) lists the indicators
  it supports; `catalog()` needs no upkeep (it inspects the module).

### Private wheels and releases

taflow is not published to PyPI or crates.io. Projects install a prebuilt wheel from a release
of the private GitHub repository (see README "Install").

**Build, bump and release only when the shipped code changes.** Wheels are slow to build and
check, and a new version makes every project re-pin. Decide from what the commit touches:

| The commit changes | Do |
|---|---|
| Only docs (`*.md`, `NOTICE`), `tests/`, `examples/`, or the dev scripts in `tools/` | Commit and push. No version bump, no wheels, no release. The latest release stays valid. Run only the checks the change can affect (for README edits: `cargo test --doc`, `cargo test --test test_readme_counts`, `examples/readme_test.py`, `cargo doc`). |
| `src/`, `Cargo.toml` / `Cargo.lock` dependencies or features, `pyproject.toml` build settings | Full definition of done. A release only when asked, with the steps below. |

A new release always gets a new version: never replace the wheels of an existing release, and
never make a release without wheels (the install scripts take the latest release's wheels).

Release steps:

1. Bump `version` in `Cargo.toml` and `pyproject.toml` (they must match; `taflow.__version__`
   comes from Cargo).
2. On the server, run `bash tools/build_wheels.sh`: `dist/` gets seven abi3 wheels (Python 3.10+):
   Linux x86-64 and ARM64 for glibc (manylinux2014) and musl (musllinux_1_2), Windows x86-64,
   macOS Intel and Apple Silicon. Zig is the cross linker; nothing is installed system-wide.
   Never publish a source distribution: without one, pip can never fall back to compiling.
3. Run `bash tools/verify_wheels.sh` (Docker): every wheel must be self-contained, and all eleven
   scripts must pass in clean Python 3.10, 3.14 and Alpine containers that have no Rust.
4. Test the Windows wheel on a Windows Python (fresh venv, `--no-index --only-binary=:all:
   --find-links`, all eleven scripts).
5. Commit and push, then create the release with the wheels and a checksum file as assets:
   `cd dist && sha256sum *.whl > SHA256SUMS && gh release create vX.Y.Z *.whl SHA256SUMS -R manojvermamv/taflow --title vX.Y.Z --notes "..."`.
   Releases of the private repository stay private. Do this only when asked.

## Adding an indicator (checklist)

1. A struct with a `RingBuffer` state; implement `Indicator` plus `ValueIndicator` or `BarIndicator`.
2. `new_checked` with `core::validate` checks; `DEFAULT_*` and `Default` if textbook values exist.
3. A batch path (`compute_slice` / `compute_bars` running the struct, or a tested `*_slice`).
4. Re-export from the domain `mod.rs` and from `src/lib.rs`; add a short alias if the area uses them.
5. Tests: streaming vs batch in `tests/test_streaming_parity.rs`, a reference check if one
   exists, and invalid-input checks.
6. A Python class, the default guard asserts, and a check in an `examples/*.py` script.
7. Update the README lists and counts; `test_readme_counts.rs` and `readme_test.py` will
   fail until they match the code.

## Gotchas

- In tests, `NaN != NaN`: compare with `to_bits()` or check `is_nan()` positions first.
- `RingBuffer` indexing: `buf[0]` is the newest item; reading past `len()` panics.
- `update_raw` on bar-only indicators (ADX, OBV, MFI, ...) builds a close-only fake bar.
  That is documented as a shortcut, not a real result.
- FIR window averages give early estimates during warm-up where batch gives NaN.
- Bash heredocs on Windows mangle backslashes inside embedded Python. Write helper scripts
  to files with an editor tool instead.
- Clippy's `is_multiple_of` suggestion needs Rust 1.87 or newer (last tested with 1.100).

## README

Plain language and short sentences. The order is: centered header (headline, static badges, links),
"Why taflow" (example, cards, one tip box),
At a glance, Install, Quick starts, Cheatsheet, All indicators, Python reference, Good to know,
tests, license, credits. Keep the "Why taflow" claims true and checked; no vendor names there.
New sub-headings must not end in `: <number>` (those are the category counts), and no table
row outside "At a glance" may start with a counted label (for example "Streaming classes").

Every count must come from a scan of the code, and the Python counts from the installed package:

```bash
python -c "import taflow as i; print(len([n for n in dir(i) if isinstance(getattr(i,n),type) and n!='Bar']), 'classes', len([n for n in dir(i) if n.startswith('py_')]), 'functions')"
```

The README is checked automatically:

- Every ```rust block in the README is a doc test (the `ReadmeDoctests` hook in `src/lib.rs`),
  so `cargo test` compiles and runs it. Write snippets with `unwrap()`, not `?`.
- `examples/readme_test.py` executes every ```python block in the README, and **reads the
  counts from the README**: Python counts are checked against the installed package, and the
  category headings and totals against each other, and the
  headline and the `indicators` badge against the indicator count.
- `tests/test_readme_counts.rs` counts streaming types in `src/` (direct `impl Indicator for`
  plus macro-generated ones) and adds `EXTRA_OUTPUTS` (types that give several indicators). The
  total must equal the README's indicator count. When one type gains extra outputs, update
  `EXTRA_OUTPUTS`. The same test requires the README's helper lists (price transform and
  signal helper functions, pivot point types) to name exactly what the code defines, and the
  table rows and library total to match.
- Never hard-code counts or copy snippets into a check; they go stale.
