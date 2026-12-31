# ML radar: run commands

Every command that collects or analyzes data for the
[ML plan](ML_RADAR_DETECTION_PROPOSAL.md), one section per stage. Run them
from the repository root.

You run every data command. Claude runs only tests, the mutation check and
`--quick` smoke runs, and analyzes a run when you ask (plan §2.2 item 7).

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
    D1["D1: estimators, array errors, calibration, bounds<br/>tests only"] --> D2["D2 diagnostic<br/>d2-v1"]
    D2 --> A2["D2 analysis<br/>analysis.md"]
    A2 --> G{"Gate, plan §6"}
```

All folders are under `data\track_d\`.

| Stage | Command (names proposed) | Question | Time | Result |
|---|---|---|---|---|
| D1 | Tests only | Are the estimators, the error model, the calibration and the bounds right? | — | Not implemented yet |
| D2 | `radar_sim.doa_diagnostic`, then `radar_sim.doa_analysis` | Does calibrated maximum likelihood leave room for ML? | Estimated in PR 2 | Not implemented yet |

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
- The install is editable (`-e`), so code changes need no reinstall.
- In an environment where the package is not installed, point Python at the
  source instead, once per terminal:

```powershell
$env:PYTHONPATH = "src"
```

```bash
export PYTHONPATH=src
```

## 2. Tests

```powershell
python -m pytest -q                    # unit tests and notebook execution
python scripts/mutation_check.py       # plants bugs and checks that the tests notice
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

# 2. The planted bugs (all 71; about 15 minutes or more).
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

Not written yet. PR 2 fills this section, laid out like serdes-simulator's
commands file (plan §5.9):

1. check the code;
2. the quick run;
3. the main run, with its estimated time;
4. the analysis;
5. the figures;
6. a table of the output files.
