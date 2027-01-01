# ML radar: run commands

Every command that collects or analyzes data for the
[ML plan](ML_RADAR_DETECTION_PROPOSAL.md), one section per stage. Run them
from the repository root.

The author runs every data command. Claude runs only tests, the mutation
check and `--quick` smoke runs, and analyzes a run when the author asks
(plan §2.2 item 7).

## Before you start

| Shell | Python | Paths | Continue a long command on the next line |
|---|---|---|---|
| Windows PowerShell | `python` | `data\track_d\...` | end the line with `` ` `` |
| WSL (Linux) | `python3` | `data/track_d/...` | end the line with `\` |

Rules for every data command:

- **New output folder.** A command stops at once if its output folder
  already exists. Choose a new name, or delete the old folder first.
- **One folder per run, kept unchanged.** Runs write under `data\track_d\`,
  which stays on your machine and out of git. A run folder is never changed
  after its run. The only exception is the analysis tool, which may add its
  two files.
- **Results come at the end, finished cells at once.** The D2 diagnostic
  keeps every finished cell in `<output>.checkpoint\`, so a stopped run
  continues with `--resume` (see [Long runs](#long-runs)). Its output folder
  appears only when every cell is done and every file is checked.
- **Runs of an hour or more:** read [Long runs](#long-runs) first.
- **Quick runs** (`--quick`) only show that a command works. Do not analyze
  their numbers.
- **Analysis tools** measure nothing. They add `analysis.md` and
  `analysis.json` to the run folder (or to `--output`) and change nothing
  else. You can rerun them on any run.

## Stage map

Track D follows the [plan](ML_RADAR_DETECTION_PROPOSAL.md): the classical
methods and the bounds first, ML only if the gate passes.

```mermaid
flowchart LR
    D1["D1: estimators, array errors, calibration, bounds<br/>tests only"] --> D2["D2 diagnostic<br/>d2-v2"]
    D2 --> A2["D2 analysis<br/>analysis.md"]
    A2 --> G{"Gate, plan §6"}
    A2 --> F2["D2 figures<br/>PNG"]
```

All folders are under `data\track_d\`.

| Stage | Command | Question | Time | Result |
|---|---|---|---|---|
| D1 | Tests and one probe | Are the estimators, the error model, the calibration and the bounds right? | Minutes | Verified 2026-12-31: 54 D1 tests, 71 planted bugs caught |
| D2 | `radar_sim.doa_diagnostic`, then `radar_sim.doa_analysis` | Does calibrated maximum likelihood leave room for ML? | 2.31 hours with 6 workers on the 8-thread laptop (main run, 2027-01-01) | Benchmark `d2-v2`: tests, planted bugs and the quick run passed on 2026-12-31; audit 2027-01-01 (`docs/TRACK_D_D2_AUDIT.md`), its C3 and C4 fixed the same day. Main run 2027-01-01: every data check passed, and **the gate fails**: no useful room for ML in the tested conditions (`docs/TRACK_D_FINDING.md`). D3 does not start. Audit fixes B2 to B6 and C1 on 2027-01-01, after the main run: the code now writes benchmark `d2-v3` (not run); the `d2-v2` results were made before the C1 fix |

## 1. Set up the environment

Once per machine:

```powershell
python -m venv .venv
# Only if activation is blocked: allow scripts for this PowerShell window.
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,notebooks]"
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,notebooks]"
```

- Activate the environment in every new terminal.
- Windows and WSL need separate environments. Never activate a Windows
  environment in WSL. If both use the same folder, give one another name,
  for example `.venv-wsl`.
- The install is editable (`-e`), so code changes need no reinstall.
- In an environment where the package is not installed, point Python at the
  source instead, once per terminal:

```powershell
$env:PYTHONPATH = "src"
```

```bash
export PYTHONPATH=src
```

### Long runs

The D2 main run takes an hour or more. A 3-hour serdes-simulator run lost
all its data on 2026-12-31 when it was interrupted, and two of its long runs
lost a night's work before. These rules come from there (its
`ML_EQUALIZER_COMMANDS.md`, "Long runs"):

| Rule | Why |
|---|---|
| Run long jobs in **WSL** with `nohup` | On Windows, a serdes run stalled twice: once after the PC woke from sleep (all workers busy, no task finished for hours) and once near the end (idle workers while tasks were left). WSL process pools are more robust, and `nohup` ignores a Ctrl+C in the terminal |
| **Keep the PC awake** (plugged in, lid open, the script below running) | Sleep and standby freeze the run; WSL sleeps with Windows too |
| Use `python3 -u` | Writes every progress line to the log at once, so a stall is easy to see |
| Do not start it with PowerShell `Start-Process -NoNewWindow` | It shares the console: a Ctrl+C there (for example, to stop `Get-Content -Wait`) also stops the run |
| Use `--resume` after a stop | Each finished task (a block of calibration fits, or a cell) is kept in `<output>.checkpoint/`; the same command with `--resume` runs only the missing tasks. Use the same command and environment: other settings, code or versions are refused, and a run started in WSL resumes in WSL |

Keep Windows awake while the run lasts. Run this in its own PowerShell
window and leave the window open; closing it ends the request. It changes no
settings.

```powershell
$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$k = Add-Type -MemberDefinition $sig -Name Awake -Namespace Win -PassThru
# 0x80000003 = keep the system and the display awake until this window closes
$k::SetThreadExecutionState([uint32]"0x80000003") | Out-Null
while ($true) { Start-Sleep 60; $k::SetThreadExecutionState([uint32]"0x80000003") | Out-Null }
```

**Is it still progressing?** The diagnostic runs in two steps and prints one
line per finished task, with the count and the time left. First the 340 fit
tasks (both calibration fits of 50 trials of one condition), then the 348
cells:

```text
[112/340] fits_s2_gain_x1.0_t0550-0599: converged 48 (plain) and 50 (regularized) of 50, repeatable (31.0 min so far, about 1.3 h left)
[37/348] s1_c02_two06.4_k020_snr+00: outliers 12 (5b) and 9 (oracle) of 1000 (14.2 min so far, about 2.1 h left)
```

"NOT REPEATABLE" in a fit line means that the block's repeated fit differed
from the first: the data check "Fits repeatable" will fail, so the gate will
not be read. Let the run finish and report it.

Times measured by the quick run with 7 workers on the 8-thread laptop: a fit
task without mutual coupling takes 1 to 2 minutes (the plain fit is nearly
singular there, plan §4.6), one with coupling about 7 seconds; a cell takes
40 seconds (one source) to 3 minutes (two sources). So a line should appear
every few seconds to two minutes. If none appears for 15 minutes, check the
workers:

```bash
top -u "$USER"            # WSL: are the python3 workers using CPU?
tail -n 3 ~/d2-v2.log
```

If the workers are idle or no line comes, stop the run (`kill <PID of the
main python3 process>`, or Ctrl+C in a foreground run) and repeat the same
command with `--resume`. A Ctrl+C ends the run with exit code 130 and the
message `stopped. Finished tasks are kept in ...`.

**After a stop**, nothing finished is lost:

- the finished tasks are in `<output>.checkpoint/`: a fingerprint, one
  `fits_<condition>_t<first>-<last>.task.json` per fit task and one
  `<cell>.task.json` per cell, each written to a temporary file, synced and
  renamed;
- a task file that cannot be used (cut off, edited, of other settings) is
  renamed `.damaged`, reported, and its task runs again;
- the output folder does not exist yet, so the same command with `--resume`
  is accepted.

One rare case needs a hand: if the run stops in the moment between
publishing the outputs and deleting the checkpoint, both folders exist. The
outputs are then complete and checked; delete `<output>.checkpoint` by hand.

## 2. Tests

```powershell
python -m pytest -q                    # unit tests and notebook execution
python scripts/mutation_check.py       # plants 129 bugs and checks that the tests notice
```

GitHub runs the test suite for every pull request
(`.github/workflows/tests.yml`), on Python 3.10 and 3.12.

Before a commit:

```powershell
git diff --cached --check
git diff --cached --stat
git status
```

Each stage below starts with its own short test command.

## 3. Track D, stage D1: classical estimators and array errors

D1 is checked by its tests (plan §4) and one noise-free probe. Run from the
repository root, in PowerShell:

```powershell
$env:PYTHONPATH = "src"
$py = "C:\armin\projects\venv\Scripts\python.exe"

# 1. The D1 tests (a few minutes; the brute-force searches take the longest).
& $py -X utf8 -m pytest -q tests/test_array_model.py tests/test_doa.py tests/test_calibration.py tests/test_array.py tests/test_d1_identifiability.py

# 2. The planted bugs (71 when D1 was verified, 111 with D2, 117 with the audit fixes, 129 with the scorer; about 20 minutes with D2).
& $py -X utf8 scripts/mutation_check.py

# 3. The identifiability probe: a quick smoke run, then the full run (noise-free, 20 draws per row).
& $py -X utf8 scripts/d1_identifiability.py --quick --out $env:TEMP\d1_identifiability_quick
& $py -X utf8 scripts/d1_identifiability.py --out data\track_d\d1_identifiability
```

The probe refuses an existing output directory; pick a new name for a
second run. `data/` is not tracked by git.

| Output (in `data\track_d\d1_identifiability\`) | Content |
|---|---|
| `report.md` | The identifiability table per error combination and the condition number against coupling amplitude |
| `results.json` | Every draw's numbers |
| `manifest.json` | Probe version, package and library versions, seed, settings |

The full test suite (`python -m pytest -q`, including the notebooks) is in
section 2.

## 4. Track D, stage D2: classical diagnostic

The diagnostic measures the eight methods of plan §5.4 in the 348 cells of
plan §5.10 (benchmark `d2-v2`): Study 1, the threshold with a perfect
array, and Study 2, array errors. The analysis tool then computes the
metrics, their intervals and the gate (plan §6). How it works:
[ML_RADAR_ALGORITHM_AND_MODEL.md](ML_RADAR_ALGORITHM_AND_MODEL.md), D2
sections.

Benchmark `d2-v1` is replaced: its quick run (`data\track_d\d2-v1-quick`,
kept as it is) failed the data check "Common random numbers", because
SciPy's `lm` solver made the plain calibration fit depend on the process's
earlier work. `d2-v2` fits with `trf`, once per condition, and adds the data
check "Fits repeatable" (plan §5.10, the change of 2026-12-31).

`d2-v2` is the recorded benchmark. On 2027-01-01, after its main run, the
audit fix C1 changed the spectrum refinement of methods 1, 2, 4a and 4b,
so the code now writes benchmark `d2-v3`, which has not been run. The
commands below are those of the recorded `d2-v2` runs, which were made
before that fix and are kept; `radar_sim.doa_analysis` reads both
versions.

```mermaid
flowchart LR
    Q["Step 2: quick run<br/>d2-v2-quick"] -->|time estimate| M["Step 3: main run<br/>d2-v2"]
    M --> A["Step 4: analysis<br/>analysis.md, analysis.json"]
    A --> F["Step 5: figures<br/>d2-v2-figures"]
    A --> G{"Gate, plan §6"}
```

PowerShell, from the repository root, with the shared environment:

```powershell
$env:PYTHONPATH = "src"
$py = "C:\armin\projects\venv\Scripts\python.exe"
```

**Step 1: check the code (a few minutes; the mutation check longer).**

```powershell
& $py -X utf8 -m pytest -q tests/test_checkpoint.py tests/test_doa_metrics.py tests/test_doa_diagnostic.py tests/test_doa_analysis.py tests/test_doa_figures.py tests/test_calibration.py
& $py -X utf8 scripts/mutation_check.py
& $py -X utf8 -m radar_sim.doa_diagnostic --help
```

`tests/test_doa_diagnostic.py` also kills a small run partway, resumes it,
and compares it byte for byte with an uninterrupted run and with a run on
two workers. On 2026-12-31 the first line gave 112 passed in about 2
minutes on the laptop, and the mutation check caught 110 of 110 bugs in 22
minutes.

On 2027-01-01 the audit fixes C3 and C4 were added: a code comment, and the
analysis's refusal of a cell file whose trials are not 0 to T − 1 in order,
with a new test and the 111th planted bug. Only `tests/test_doa_analysis.py`
ran then (17 passed), and the new bug alone (caught); GitHub runs the full
suite. The same day the author tested stop and resume by hand on another
machine at commit `3cb9b03`: two hard kills, one damaged task file, and
resumes with other worker counts. All result files were byte-identical
except `performance.json`.

Later on 2027-01-01, after the main run, the audit fixes B2 to B6 and C1
were added, each with a test and a planted bug (117 in total). Only the
test files of the changed modules ran (78 and 33 passed), and each new
bug alone (all caught); GitHub runs the full suite.

**Step 2: quick run (about a minute).** 3 fit tasks, then 16 cells of 10
trials each; not for analysis. It ends with a measured estimate of the main
run's time (plan §5.1 item 6).

On 2026-12-31 the recorded quick run (`data\track_d\d2-v2-quick`, made with
the committed code) took 34 seconds with 7 workers. Every data check passed
(exit code 0), and it estimated the main run at 12.0 CPU-hours (cells 9.1,
fits 2.8), about 1.7 hours with 7 workers. The time depends on the laptop's
load. An earlier quick run with 7 workers estimated 19.0 CPU-hours (2.7
hours); runs with 1 and 3 workers estimated 9.7 and 8.8 CPU-hours (2.9 hours
with 3). So more workers cost more CPU time per trial, but 7 still finish
first. Plan for 2 to 3 hours. All these runs gave byte-identical cell files;
`performance.json` holds the times.

```powershell
& $py -X utf8 -m radar_sim.doa_diagnostic --quick --output data\track_d\d2-v2-quick
& $py -X utf8 -m radar_sim.doa_analysis data\track_d\d2-v2-quick
```

```bash
python3 -m radar_sim.doa_diagnostic --quick --output data/track_d/d2-v2-quick
python3 -m radar_sim.doa_analysis data/track_d/d2-v2-quick
```

The analysis of a quick run says "Gate: not read": the gate needs the full
run.

**Step 3: main run (about 2 to 3 hours on the laptop, see Step 2).** 340 fit
tasks, then 348 cells of 1,000 trials. Read [Long runs](#long-runs) first:
run it in WSL, with the PC kept awake. More workers than physical cores
gain little; on another machine, its own quick run gives the estimate.

The recorded main run, `data\track_d\d2-v2`, was made on 2027-01-01 with
the PowerShell command below, at commit `360ea34`. It ran in one go, with
6 workers, in 2.31 hours, and every data check passed. Steps 4 and 5 were
then run on it, into the run folder and `data\track_d\d2-v2-figures`.

```bash
export PYTHONPATH=src
nohup python3 -u -m radar_sim.doa_diagnostic --workers 6 \
  --output data/track_d/d2-v2 > ~/d2-v2.log 2>&1 &
tail -f ~/d2-v2.log
```

If it stops, repeat the same command with `--resume`. The finished tasks
are kept in `data/track_d/d2-v2.checkpoint/` (deleted at the end):

```bash
nohup python3 -u -m radar_sim.doa_diagnostic --workers 6 --resume \
  --output data/track_d/d2-v2 >> ~/d2-v2.log 2>&1 &
```

In PowerShell (foreground; keep the window open and do not press Ctrl+C):

```powershell
& $py -X utf8 -u -m radar_sim.doa_diagnostic --workers 6 --output data\track_d\d2-v2
```

Options:

| Option | Effect |
|---|---|
| `--output DIR` | New run folder (required). Its checkpoint is `DIR.checkpoint`, its unchecked outputs `DIR.partial` |
| `--quick` | 16 cells of 3 conditions, 10 trials each: a smoke run, not for analysis |
| `--workers N` | Worker processes, one BLAS thread each (default: CPU count minus one). Does not change any result |
| `--resume` | Continue a stopped run of the same command from `DIR.checkpoint` |
| `--cells PATTERNS` | Comma-separated cell-ID patterns, to run part of the catalog, for example `--cells "s1_*"` and `--cells "s2_*"` as two runs (quote the patterns in bash). The analysis merges such runs |
| `--trials N`, `--seed N` | Other trial counts or seeds, for tests only: the gate reads only 1,000 trials and seed 20261231 |

Exit codes: 0 when every data check passed; 1 when a data check failed (the
outputs are written, but the gate will not be read); 2 when the run was
refused (an existing output, a checkpoint without `--resume`, a checkpoint
of other settings, a pattern that matches no cell); 130 when it was stopped
with Ctrl+C.

**Step 4: analysis (a few minutes).** It reads the run folder, recomputes
the data checks, and adds `analysis.md` and `analysis.json` to it. It
refuses to overwrite them.

```powershell
& $py -X utf8 -m radar_sim.doa_analysis data\track_d\d2-v2
```

Runs made in parts are analyzed together, with `--output` (they must have
the same code, settings and versions, and no common cell):

```powershell
& $py -X utf8 -m radar_sim.doa_analysis data\track_d\d2-v2-s1 data\track_d\d2-v2-s2 --output data\track_d\d2-v2-analysis
```

When Claude reruns the analysis, it writes with `--output` to a scratch
folder outside the repository, never into the recorded run.

**Step 5: figures (a minute).** Needs matplotlib (the `[notebooks]` extra).
It reads `analysis.json` only and refuses to overwrite a figure.

```powershell
& $py -X utf8 scripts/doa_figures.py data\track_d\d2-v2\analysis.json --output data\track_d\d2-v2-figures
```

**Step 6: what the runs write.**

| File | Written by | Content | Repeatable |
|---|---|---|---|
| `d2-v2\manifest.json` | diagnostic | Benchmark version, settings, cells, seed, the fits' solver and trials per fit task, git commit, a digest of the package source, versions, the command without `--output`, `--workers` or `--resume`. Also the checkpoint's fingerprint | Yes |
| `d2-v2\report.md` | diagnostic | The data checks first, both fits' convergence per condition, then every method's outlier rate per cell | Yes |
| `d2-v2\cells\<cell>.csv` | diagnostic | One row per trial: true angles, the estimates of all 8 methods, both bounds, both fits' convergence, evaluations, condition number and error, the fits' repeat flag, and the data-check quantities | Yes |
| `d2-v2\performance.json` | diagnostic | Seconds per trial of every method and bound per cell, and of both fits per condition; peak memory, workers, the estimated full-run time | No |
| `d2-v2\analysis.md` | analysis | The gate first, then the data checks, the known limits (audit C1), Study 1 thresholds, Study 2 tables, calibration fits, the calibrated span, the sanity values and the run times | From the same run folder, yes. Its run-time section comes from `performance.json` |
| `d2-v2\analysis.json` | analysis | Every number of `analysis.md`, and every metric with its interval for every cell and method | As `analysis.md` |
| `d2-v2-figures\fig1_outlier_rate_k020.png`, `fig1_outlier_rate_k200.png` | figures | Study 1: outlier rate against SNR, per center width and source set | From the same `analysis.json` |
| `d2-v2-figures\fig2_rmse_ratio_one.png`, `fig2_rmse_ratio_two12.8.png` | figures | Study 2: RMSE over the oracle's and over the calibration-limited bound, against the error scale | From the same `analysis.json` |
| `d2-v2-figures\d2_readme_two12.8_snr+20.png` | figures | The README's lead figure: two sources 12.8° apart at 20 dB, RMSE in degrees against the error scale for methods 2, 3 and 5b and the calibration-limited bound | From the same `analysis.json` |
| `d2-v2.checkpoint\` | diagnostic, while it runs | `fingerprint.json`, one `fits_<condition>_t<first>-<last>.task.json` per finished fit task and one `<cell>.task.json` per finished cell; deleted after the outputs are published | — |
| `d2-v2.partial\` | diagnostic, at the end | The outputs before their check; renamed to `d2-v2` once they read back as written | — |

"Repeatable" means byte-identical when the same command runs again in the
same environment, also after a stop and `--resume`, and with any number of
workers. Run times and memory are not repeatable, so they are kept in
`performance.json` only.

## 5. Score another estimator

`radar_sim.doa_score` scores any function `estimator(covariance, calibration,
n_sources)` on the recorded trials of the six gate cells, beside method 5b on
the same trials ([algorithm doc](ML_RADAR_ALGORITHM_AND_MODEL.md) §10.7). It
rebuilds each trial from the seed, so it needs no data folder: the package
holds the recorded reference of those six cells. Each rebuilt trial must
reproduce recorded numbers to a relative 1e-9, so results agree between
machines up to rounding; a trial that differs by more stops the scoring
with the names of the numbers that differ. These are short runs, not long
data commands.

```powershell
$env:PYTHONPATH = "src"
$py = "C:\armin\projects\venv\Scripts\python.exe"

# The example estimator: MUSIC with a closed-form gain, phase and position fit.
& $py -X utf8 examples/my_estimator.py --quick   # 100 trials per cell, under 10 seconds
& $py -X utf8 examples/my_estimator.py           # all 1,000 trials per cell, about a minute
```

An estimator of your own, in a file `my_doa.py` that defines
`estimate(covariance, calibration, n_sources)`:

```powershell
& $py -X utf8 -c "import my_doa; from radar_sim import doa_score as s; print(s.format_scores(s.score_estimator(my_doa.estimate, progress=print)))"
```

Other cells of a recorded run (any of the 348; the run folder is only read):

```powershell
& $py -X utf8 -c "import my_doa; from radar_sim import doa_score as s; print(s.format_scores(s.score_estimator(my_doa.estimate, cells=['s2_gain_x2.0_one_snr+10'], run_dir=r'data\track_d\d2-v2')))"
```

Tune an estimator on trials of another seed, never on the scored ones:
`radar_sim.doa_diagnostic.trial_inputs(cell, trial, seed)` builds a trial
with any seed, and the scorer always uses seed 20261231.

The packaged reference (`src/radar_sim/reference/d2-v2/`) was made from the
recorded main run with

```powershell
& $py -X utf8 -c "from radar_sim import doa_score as s; s.extract_reference(r'data\track_d\d2-v2', r'C:\scratch\score-reference')"
```

It copies eleven columns of each cell file as text, so no value is rounded,
with a manifest that names the run's commit and each source file's SHA-256,
and it refuses an existing output folder. Its check: method 5b's RMSE and
ratio from the extract equal those of the recorded `analysis.json`
(`tests/test_doa_score.py`).

The README's lead figure, `d2_readme_two12.8_snr+20.png`, is drawn by step 5
of stage D2 and copied to `docs/figures/`.
