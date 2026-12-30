# crewster

A CLI that makes a remote HPC cluster feel local — sync your working tree, run a quick job (Slurm/PJM), pull results.

## Why not Snakemake?

crewster is **not** a job orchestrator, and does not try to be one.

Its responsibility is the inner development loop against a remote environment: you are actively editing code — often *before it is committed* — and you want to push the current working tree to a remote HPC environment and run a quick test there, repeatedly and quickly. [Snakemake](https://github.com/snakemake/snakemake), [Nextflow](https://github.com/nextflow-io/nextflow), and similar tools assume a defined, committed pipeline and manage its execution graph; they serve the *other* end of the lifecycle.

They are complementary, not competing:

- **crewster** — frequent pre-commit source sync, single test / verification runs, a tight edit → run → observe loop. Built for a coding agent iterating against a remote environment.
- **A workflow runner** — dependency graphs, multi-step pipelines, retries, production runs.

If you need to orchestrate a complex production run, use a real orchestrator — and you can still launch it *through* crewster (`crewster submit "snakemake ..."`): crewster handles the transport (sync up, run, pull results) and treats the workflow as opaque user code. crewster owns the transport and the dev loop, never the run graph.

## Installation

One-shot execution (no install):

```bash
uvx --from git+https://github.com/ultimatile/crewster crewster
```

Permanent install:

```bash
uv tool install git+https://github.com/ultimatile/crewster
```

## Quick Start

```bash
# 1. Initialize project
crewster init

# 2. Edit configuration
vim crewster.toml

# 3. Sync files to cluster
crewster sync
crewster sync --dry-run  # preview only

# 4. Submit job
crewster submit "python train.py"

# 5. Check status
crewster status 12345678

# 6. View job output
crewster job-output 12345678
```

## Commands

### `crewster init`

Creates `crewster.toml` configuration file in the current directory.

```bash
crewster init                      # Slurm template (default)
crewster init --scheduler pjm      # PJM-oriented template
```

`--scheduler` selects which scheduler-specific section is written. The default is `slurm`.

When `$XDG_CONFIG_HOME/crewster/config.toml` exists, it is used as the source instead of the built-in template. See [User-level XDG config](#user-level-xdg-config) for the filter-merge semantics.

### `crewster sync`

Syncs local files to the remote HPC cluster using rsync.
Always syncs the entire project root (where `crewster.toml` is located, or the `--project-dir` override), except for what `[sync]` excludes, regardless of which subdirectory you run from.

`crewster sync` refuses to push from, or pull into, your home directory or a directory that contains it. A dry run is refused as well.

```bash
crewster sync                # sync files
crewster sync --dry-run      # preview without syncing (-n for short)
crewster sync --workdir /scratch/user/other   # override remote workdir
crewster sync --push         # push only (local → remote)
crewster sync --pull         # pull only (remote → local)
```

### `crewster exec`

Executes a command directly on the login node (not via scheduler). Useful for setup tasks that need internet access (package installs, dependency downloads).

```bash
crewster exec "julia -e 'using Pkg; Pkg.instantiate()'"
crewster exec --script setup.sh
crewster exec --workdir /scratch/user/other "cmake .."
```

Environment setup (`[env]` section) is applied automatically, except items marked `on = "job"` (see [Where an item runs](#where-an-item-runs)). The working directory follows the same CWD-relative logic as `crewster submit`.

### `crewster submit`

Submits a job to the configured scheduler.
Returns both run_id (e.g., `20260109_1234`, crewster's local tracking ID) and job_id (scheduler job ID, e.g., `12345678`).

The job's working directory is set based on your current position relative to the project root (see [Multi-Setup Runs](#multi-setup-runs)).

```bash
crewster submit "python train.py"
crewster submit --script run.sh
crewster submit -s run.sh --wait
crewster submit --workdir /scratch/user/other "python train.py"  # override remote workdir
```

`#SBATCH` (Slurm) and `#PJM` (PJM) directives written at the top of a script passed via `--script` are honored: crewster hoists them into the prologue of the rendered job script, so they are scanned by `sbatch` / `pjsub` instead of being silently treated as comments.

Only column-zero directive lines that appear before the first executable line in the user script are hoisted, matching the schedulers' own prologue-scan rule. Directives after an executable line, or inside heredocs, are left in the body as-is.

When the same option is set both via config (`[slurm.options]` for Slurm, the `pjm.options` array for PJM) and via a `#SBATCH` / `#PJM` line in the script, the script's value wins (the scheduler's last-occurrence-wins semantics for duplicate directives). The `submit_options` list is passed as command-line flags to `sbatch` / `pjsub` and, per scheduler specifications, overrides script directives unconditionally.

### `crewster status`

Checks the status of a submitted job.
Accepts either run_id or job_id.

```bash
crewster status 12345678
```

### `crewster job-output`

Shows the output of a submitted job.
Accepts either run_id or job_id.

```bash
crewster job-output 12345678
```

Pass `--follow` / `-f` to stream the output of a running job in real time
(equivalent to `tail -F` on the remote output file). Combine with `--error` /
`-e` to follow stderr instead of stdout. For terminal-state jobs the command
prints the final output and exits.

```bash
crewster job-output -f 12345678
crewster job-output -f -e 12345678
```

### `crewster wait`

Waits for a run to complete.
Accepts either run_id or job_id.

```bash
crewster wait 12345678
```

## Project Root and Config Discovery

crewster walks up from the current directory to find `crewster.toml`, similar to how git finds `.git`. This means you can run crewster commands from any subdirectory within your project.

Resolution order: `--config` / `-c` (given after the subcommand, e.g. `crewster sync -c path/to/my.toml --project-dir path/to/project`) > `$CREWSTER_CONFIG` > walk-up discovery > `./crewster.toml`.

For backward compatibility, the legacy `$HPC_CONFIG` environment variable and a `hpc.toml` filename are still honored as a read-only fallback, with a deprecation warning printed to stderr. This fallback is removed in v1.0. If you keep a legacy `hpc.toml`, add `.crewster` to `[sync] ignore_push` so the run-metadata directory is not pushed to the remote.

The directory containing `crewster.toml` is the **project root**. This affects:

- **`crewster sync`**: always syncs the entire project root to `workdir`, except for what `[sync]` excludes, regardless of CWD. It [refuses your home directory](#crewster-sync)
- **`crewster exec` / `crewster submit`**: set the command's / job's `cd` to `workdir` + (CWD relative to project root)
- **`.crewster/runs/`**: run metadata is always stored at the project root

To keep the config file outside the working tree, pass `--project-dir` to override the derived project root:

```bash
crewster sync --config ~/configs/myproj.toml --project-dir ~/work/myproj
```

The override itself is never discovered — it must be passed explicitly, and the current directory is never implicitly treated as the root. Without the flag, the project root always comes from the config file's location.

`--project-dir` requires the config to be explicit too (`--config` or `$CREWSTER_CONFIG`); combining it with walk-up discovery is rejected so a stray ancestor `crewster.toml` can never pair another project's cluster settings with the override tree. The override is per-invocation: commands that read run metadata (`status`, `list`, `job-output`, `wait`) must be given the same `--project-dir` the run was submitted with.

`crewster init` does not walk up — it always creates `crewster.toml` in the current directory.

## Multi-Setup Runs

When running multiple benchmarks or parameter sets from a single project, use subdirectories. crewster automatically maps your local directory structure to the remote.

```
myproject/
  crewster.toml         # workdir = "/remote/myproject"
  src/main.py
  runs/
    setup-a/
      input.dat
    setup-b/
      input.dat
```

```bash
# Sync the project (same result from any subdirectory)
crewster sync

# Submit from a subdirectory — job runs in the matching remote path
cd runs/setup-a
crewster submit "python ../../src/main.py"
# → job cd's to /remote/myproject/runs/setup-a

cd ../setup-b
crewster submit "python ../../src/main.py"
# → job cd's to /remote/myproject/runs/setup-b
```

Key points:

- **sync** is always project-wide. It copies your local project structure to the remote, except for what `[sync]` excludes.
- **submit** uses your CWD to determine the job's working directory on the remote.
- That directory must exist on the remote when the job starts. Otherwise the job fails without running your command. Run `crewster sync` before you submit. If `[sync]` excludes that directory, create it on the remote yourself.
- **`--workdir`** overrides `cluster.workdir` for one-off use without editing `crewster.toml`.
- Large artifacts that shouldn't be synced are managed via `[sync] ignore`.

## Configuration

Edit `crewster.toml`:

```toml
[cluster]
host = "myhpc"                    # SSH host (from ~/.ssh/config)
workdir = "/scratch/user/proj"    # Remote working directory; the project is synced here
scheduler = "slurm"                # "slurm" (default) or "pjm"

[env]
# A single ordered list. Commands run in list order; for `on`, see
# "Where an item runs".
setup = [
    {module = "gcc/12.2.0"},                  # → module load gcc/12.2.0
    {spack = "python@3.11"},                  # → spack load python@3.11
    {source = ["/path/to/venv/bin/activate"]},
    {export = {VAR = "value"}},               # → export VAR="value"
]

[sync]
ignore = ["crewster.toml", ".git"]  # Patterns to exclude from sync
compare = "checksum"           # File comparison: "checksum" (content-based, default) or "timestamp"
pull_dir = "~/data/myproj"     # Pull destination (default: project root). Useful for keeping git repo clean

[slurm.options]
partition = "gpu"      # Example (Slurm): partition
time = "02:00:00"      # Example (Slurm): time limit
mem = "32G"            # Example (Slurm): memory
gpus = 1               # Example (Slurm): number of GPUs
```

A section or field crewster does not define is an error, e.g.
`sync.ignroe: Extra inputs are not permitted`, so a misspelled key cannot
silently leave its setting at the default. The keys inside
`[slurm.options]` and inside `setup` items (command keys and `export`
tables) have no fixed set of names and are not checked this way.

### Variables in `workdir`

`workdir` and `--workdir` can start with `~` and can contain `$NAME` or
`${NAME}` references, e.g. `workdir = "/scratch/${USER}/proj"`. crewster reads
their values on the cluster, and every command that uses `workdir` gets the same
path. Put a `--workdir` value that has a `~` or a reference in single quotes, or
your local shell expands it first.

The values come from the environment of commands run over SSH, which is usually
not a login shell. A variable that your site sets only for login shells is
therefore unset there. `ssh <host> printenv NAME` shows what crewster sees.

These are errors, and the command stops before it changes anything:

- an empty `workdir` or `--workdir`, and a variable that is unset or empty
- a value that contains anything other than ASCII letters, digits and
  `_@+=:,./-`
- any other `$` form in `workdir`, such as `$(...)` or `${VAR:-default}`, and a
  backtick, `"`, backslash, newline or NUL
- any other leading `~` form in `workdir`, such as `~user/proj`
- a resulting path that starts with `-` or `:`

crewster accepts other characters in the text that you write in `workdir` itself,
but a shell, rsync or the scheduler can interpret some of them, and then the
commands use different directories or run part of the path as a command. So use
only the characters listed above for values there too.

### Environment Setup

`setup` is a single ordered list of items. Each item is a table with one
command key, whose name is the command, plus an optional `on` key (see
[Where an item runs](#where-an-item-runs)). Items run in the order they are
written — `setup` is the one place execution order is declared.

Item kinds:

- `{module = "gcc/12.2.0"}` → `module load gcc/12.2.0`
- `{spack = "python@3.11"}` → `spack load python@3.11`
- `{export = {KEY = "val"}}` → `export KEY="val"`
- Any other command key is a generic command rendered as `<key> <args...>`, e.g.
  `{ulimit = ["-s", "unlimited"]}` → `ulimit -s unlimited`, or
  `{source = ["/path/to/venv/bin/activate"]}` → `source /path/to/venv/bin/activate`.
  Pass arguments as a list; a no-argument command is `{mycmd = []}`.

Because a Spack spec is a single unit that contains spaces (version + variants +
arch), `module` and `spack` accept spaces in the spec, e.g.
`{spack = "boost@1.86.0 ~mpi arch=linux-rhel8-a64fx"}`.

To enable Spack itself before loading, source its setup script first — order is
under your control:

```toml
[env]
setup = [
    {source = ["/opt/spack/share/spack/setup-env.sh"]},
    {spack = "boost@1.86.0 ~mpi arch=linux-rhel8-a64fx"},
]
```

Shell special characters (`` ;|&`$<>\'"\n ``) are prohibited in arguments for
security. Arguments to `module`, `spack`, and generic commands are shell-quoted
before they reach the job script (a space is allowed only inside a `module` /
`spack` spec, as above). An `export` value is instead rendered into a
double-quoted context and validated for it, so `${VAR}` references are kept while
command substitution (`$(...)`, backticks, `${VAR@P}`) is rejected.

There is intentionally no bare-string or inline raw-command form: an
unvalidated command is arbitrary code execution. Put arbitrary shell logic in a
remote script and invoke it with `{source = ["script.sh"]}`.

#### Where an item runs

`crewster submit` renders `setup` into the job script, which runs on a compute
node. `crewster exec` renders it into a script that runs on the login node.
By default every item runs in both places. Some sites install a toolchain only
on compute nodes, so loading its module on the login node fails and stops
`crewster exec`. Add `on` to an item to choose where it runs:

| `on`               | `crewster exec` (login node) | `crewster submit` (job script) |
|--------------------|------------------------------|--------------------------------|
| omitted / `"both"` | runs                         | runs                           |
| `"job"`            | skipped                      | runs                           |
| `"exec"`           | runs                         | skipped                        |

```toml
[env]
setup = [
    {module = "gcc/14", on = "job"},      # compute-node-only toolchain
    {module = "cuda/13.3", on = "job"},
    {export = {OMP_NUM_THREADS = "8"}},   # runs in both places
]
```

### PJM Configuration

For PJM scheduler, use array format for options:

```toml
[cluster]
scheduler = "pjm"

[pjm]
options = [
    ["-L", "node=12"],
    ["-L", "rscgrp=small"],
    ["-L", "elapse=00:30:00"],
    ["--mpi", "max-proc-per-node=4"],
    ["-g", "laa4Hoo5"],
    ["-s"]
]
```

### User-level XDG config

`$XDG_CONFIG_HOME/crewster/config.toml` (default: `~/.config/crewster/config.toml`), when present, is used as the source for `crewster init` instead of the built-in template. The file is filter-merged onto the chosen scheduler:

- The inactive scheduler's top-level section (`[pjm]` under `--scheduler slurm`, `[slurm]` under `--scheduler pjm`) is dropped.
- `cluster.scheduler` is forced to match the `--scheduler` argument.
- All other sections carry over with their parsed TOML values intact.
- An unknown section or key, or a section that is not a table, in what remains after that stops `crewster init` with an error naming each one and the XDG file, and `crewster.toml` is not written.

The source XDG file is not modified. This lets the XDG file carry both `[slurm]` and `[pjm]` sections side by side so that `crewster init --scheduler {slurm,pjm}` projects out the active half. Because the file goes through `tomllib.load` and `tomli_w.dump`, comments and original formatting (e.g. inline-array layout) are not preserved in the generated `crewster.toml`; only the parsed data is.

## Requirements

- Python 3.11+
- SSH access to HPC cluster (key-based authentication recommended)
- rsync
- Slurm or PJM on the remote cluster

### rsync Note

rsync from <https://rsync.samba.org/> is recommended over macOS's built-in openrsync. When using checksum-based comparison (`compare = "checksum"`, default), openrsync has a bug where files with sizes that are exact multiples of 64 bytes are always detected as changed, even when identical. This is due to a protocol 29 checksum boundary issue. Confirmed with macOS 15.7's openrsync (protocol version 29, rsync version 2.6.9 compatible). If concerned, use `[sync] compare = "timestamp"` instead.

On macOS, install rsync via Homebrew:

```bash
brew install rsync
```

## Claude Code Integration

This project includes a [Claude Code skill](https://docs.anthropic.com/en/docs/claude-code/skills) (`.claude/skills/crewster/SKILL.md`) that teaches Claude how to use the crewster CLI. The CLI reference in the skill is dynamically generated via `crewster --skill` to stay in sync with the code.

## Development

```bash
make test      # run tests
make lint      # run linter
make check     # run all checks
```
