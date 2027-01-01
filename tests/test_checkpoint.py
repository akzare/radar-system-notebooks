"""Tests of radar_sim.checkpoint: folder rules, atomic writes, damaged task files, task running and publishing.

References: the file system itself (which files exist after each step), a fake clock for the progress lines,
and worker processes that report their own environment.
"""

import json
import math
import os

import pytest

from radar_sim import checkpoint as ck

# The fingerprint of a made-up run.
FINGERPRINT = {"tool": "test", "settings": {"trials": 3, "seed": 1}}


def _open(tmp_path, fingerprint=FINGERPRINT, resume=False):
    """The checkpoint of the output folder tmp_path/run."""
    return ck.Checkpoint.open(tmp_path / "run", fingerprint, resume)


def blas_settings(key):
    """Worker task (module level, so worker processes can import it): this process's BLAS thread variables."""
    return {name: os.environ.get(name) for name in ck.BLAS_THREAD_VARIABLES}


def test_a_new_checkpoint_keeps_its_fingerprint_and_a_second_run_needs_resume(tmp_path):
    # A new run creates '<output>.checkpoint' with the fingerprint in it.
    cp = _open(tmp_path)
    assert cp.folder == tmp_path / "run.checkpoint"
    assert json.loads((cp.folder / ck.FINGERPRINT_FILE).read_text(encoding="utf-8")) == FINGERPRINT
    # Starting again without --resume would silently mix or discard finished tasks: refused.
    with pytest.raises(FileExistsError, match="--resume"):
        _open(tmp_path)


def test_resume_needs_exactly_the_same_fingerprint(tmp_path):
    _open(tmp_path)
    # The same settings resume.
    assert _open(tmp_path, resume=True).digest == ck.fingerprint_digest(FINGERPRINT)
    # Other settings are refused, so tasks of two runs are never mixed.
    other = {"tool": "test", "settings": {"trials": 4, "seed": 1}}
    with pytest.raises(ck.FingerprintMismatch, match="other settings"):
        _open(tmp_path, other, resume=True)


def test_a_folder_without_a_readable_fingerprint_is_refused(tmp_path):
    # A folder that only looks like a checkpoint.
    (tmp_path / "run.checkpoint").mkdir()
    with pytest.raises(ck.FingerprintMismatch, match="not a checkpoint folder"):
        _open(tmp_path, resume=True)
    # A damaged fingerprint file.
    (tmp_path / "run.checkpoint" / ck.FINGERPRINT_FILE).write_text("{not json", encoding="utf-8")
    with pytest.raises(ck.FingerprintMismatch, match="cannot be read"):
        _open(tmp_path, resume=True)


def test_resume_without_a_checkpoint_starts_a_new_run(tmp_path):
    # --resume on a run that never started simply starts it.
    cp = _open(tmp_path, resume=True)
    assert (cp.folder / ck.FINGERPRINT_FILE).exists()


def test_the_fingerprint_text_is_canonical_and_refuses_nan():
    # Key order does not change the digest.
    assert ck.fingerprint_digest({"b": 1, "a": [1, 2]}) == ck.fingerprint_digest({"a": [1, 2], "b": 1})
    # NaN would never compare equal to itself.
    with pytest.raises(ValueError):
        ck.canonical_json({"x": float("nan")})


def test_save_and_load_keep_exact_floats_nan_and_infinity(tmp_path):
    cp = _open(tmp_path)
    value = {"rows": [[0, 0.1, float("nan"), float("inf"), 1e-300]], "text": "x"}
    back = cp.save("cell_a", value)
    # The read-back value is what a resumed run will load.
    assert back["rows"][0][1] == 0.1 and math.isnan(back["rows"][0][2]) and math.isinf(back["rows"][0][3])
    assert back["rows"][0][4] == 1e-300
    loaded = cp.load()
    assert set(loaded) == {"cell_a"}
    # NaN is not equal to itself, so compare the JSON texts.
    assert json.dumps(loaded["cell_a"], sort_keys=True) == json.dumps(back, sort_keys=True)
    # No temporary file is left after a completed write.
    assert not list(cp.folder.glob("*.tmp"))


def test_task_keys_must_be_safe_file_names(tmp_path):
    cp = _open(tmp_path)
    with pytest.raises(ValueError, match="task keys"):
        cp.save("../outside", {})


def test_damaged_task_files_are_set_aside_reported_and_left_out(tmp_path):
    cp = _open(tmp_path)
    cp.save("good", {"v": 1})
    cp.save("foreign", {"v": 2})
    cp.save("invalid", {"v": -1})
    # A truncated file, as a crash would leave it if writes were not atomic.
    (cp.folder / ("cut" + ck.TASK_SUFFIX)).write_text('{"key": "cut", "finger', encoding="utf-8")
    # A task file of another run (another fingerprint).
    path = cp.folder / ("foreign" + ck.TASK_SUFFIX)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["fingerprint"] = "0" * 64
    path.write_text(json.dumps(record), encoding="utf-8")
    # A copied file whose record names another key.
    good_text = (cp.folder / ("good" + ck.TASK_SUFFIX)).read_text(encoding="utf-8")
    (cp.folder / ("moved" + ck.TASK_SUFFIX)).write_text(good_text, encoding="utf-8")
    lines = []
    loaded = cp.load(validate=lambda key, value: None if value["v"] >= 0 else "negative", log=lines.append)
    # Only the sound task is used; the others will run again.
    assert set(loaded) == {"good"}
    for key in ("cut", "foreign", "invalid", "moved"):
        assert not (cp.folder / (key + ck.TASK_SUFFIX)).exists()
        assert (cp.folder / (key + ck.TASK_SUFFIX + ck.DAMAGED_SUFFIX)).exists()
    assert len(lines) == 4 and all("runs again" in line for line in lines)


def test_left_over_temporary_files_are_ignored(tmp_path):
    cp = _open(tmp_path)
    # An interrupted write leaves '<key>.task.json.tmp'; it is not a task file.
    (cp.folder / ("x" + ck.TASK_SUFFIX + ".tmp")).write_text("half", encoding="utf-8")
    assert cp.load() == {}


def test_a_failed_write_never_leaves_a_partial_file_under_the_real_name(tmp_path, monkeypatch):
    target = tmp_path / "file.json"
    target.write_text("old", encoding="utf-8")

    def failing_fsync(fd):
        """Stands in for a disk that fails while the new text is being synced."""
        raise OSError("disk full")

    monkeypatch.setattr(ck.os, "fsync", failing_fsync)
    with pytest.raises(OSError):
        ck.atomic_write_text(target, "complete new text")
    # The real file still holds the old, complete text.
    assert target.read_text(encoding="utf-8") == "old"


def test_run_tasks_runs_only_missing_tasks_and_prints_count_and_time_left(tmp_path):
    cp = _open(tmp_path)
    # Task 'a' was finished by an earlier, stopped run.
    cp.save("a", {"key": "a", "factor": 2})
    calls = []

    def worker(key, factor):
        """A task: records that it ran."""
        calls.append(key)
        return {"key": key, "factor": factor}

    # Fake clock: start, then after b, c and d.
    ticks = iter([0.0, 10.0, 30.0, 36.0])
    lines = []
    out = ck.run_tasks(["a", "b", "c", "d"], worker, (2,), cp, progress=lines.append, summarize=lambda k, v: f"done {k}", clock=lambda: next(ticks))
    assert calls == ["b", "c", "d"]
    assert list(out) == ["a", "b", "c", "d"] and out["c"] == {"key": "c", "factor": 2}
    assert lines[0] == "resuming: 1 of 4 tasks were finished earlier, 3 to go"
    # Time left = this run's mean time per task times the tasks still missing.
    assert lines[1] == "[2/4] b: done b (10 s so far, about 20 s left)"
    assert lines[2] == "[3/4] c: done c (30 s so far, about 15 s left)"
    assert lines[3] == "[4/4] d: done d (36 s so far, about 0 s left)"
    # Every task is on disk.
    assert set(cp.load()) == {"a", "b", "c", "d"}


def test_an_incomplete_new_result_stops_the_run_and_keeps_finished_tasks(tmp_path):
    cp = _open(tmp_path)
    with pytest.raises(RuntimeError, match="incomplete"):
        ck.run_tasks(["a", "b"], lambda key: {"ok": key != "b"}, (), cp, progress=None, validate=lambda k, v: None if v["ok"] else "not ok")
    assert set(cp.load()) == {"a"}


def test_tasks_of_another_task_list_are_refused(tmp_path):
    cp = _open(tmp_path)
    cp.save("zzz", {})
    with pytest.raises(ValueError, match="not part of this run"):
        ck.run_tasks(["a"], lambda key: {}, (), cp, progress=None)


def test_a_run_in_two_steps_shares_one_checkpoint_and_each_step_resumes_alone(tmp_path):
    cp = _open(tmp_path)
    first, second = ["f1", "f2"], ["c1", "c2"]
    # Step 1 finished; step 2 was stopped after c1, which read f1.
    ck.run_tasks(first, lambda key: {"k": key}, (), cp, progress=None, other_keys=second)
    cp.save("c1", {"k": "c1", "read": "f1"})
    calls = []

    def later(key):
        """A task of step 2: reads the result of its step-1 task from the checkpoint."""
        calls.append(key)
        return {"k": key, "read": cp.read("f" + key[1:])["k"]}

    def never(key):
        """Step 1 is finished, so none of its tasks may run again."""
        raise AssertionError(f"task {key} ran again")

    lines = []
    # Each step loads only its own tasks and leaves the other step's files alone.
    assert ck.run_tasks(first, never, (), cp, progress=lines.append, other_keys=second) == {"f1": {"k": "f1"}, "f2": {"k": "f2"}}
    out = ck.run_tasks(second, later, (), cp, progress=lines.append, other_keys=first)
    assert calls == ["c2"] and out == {"c1": {"k": "c1", "read": "f1"}, "c2": {"k": "c2", "read": "f2"}}
    assert lines[0] == "resuming: 2 of 2 tasks were finished earlier, 0 to go"
    assert lines[1] == "resuming: 1 of 2 tasks were finished earlier, 1 to go"
    # Without other_keys the other step's files are foreign; a key of both steps is refused.
    with pytest.raises(ValueError, match="not part of this run"):
        ck.run_tasks(first, never, (), cp, progress=None)
    with pytest.raises(ValueError, match="another step"):
        ck.run_tasks(first, never, (), cp, progress=None, other_keys=["f1"])


def test_read_returns_one_finished_task_and_refuses_missing_foreign_or_incomplete_ones(tmp_path):
    cp = _open(tmp_path)
    cp.save("a", {"v": 1})
    cp.save("neg", {"v": -1})

    def positive(key, value):
        """A complete result has a value of at least 0."""
        return None if value["v"] >= 0 else "negative"

    assert cp.read("a") == {"v": 1} and cp.read("a", validate=positive) == {"v": 1}
    with pytest.raises(ValueError, match="incomplete: negative"):
        cp.read("neg", validate=positive)
    with pytest.raises(ValueError, match="cannot be read"):
        cp.read("missing")
    # A copied file whose record names another key, and a file of another fingerprint.
    path = cp.folder / ("a" + ck.TASK_SUFFIX)
    record = json.loads(path.read_text(encoding="utf-8"))
    (cp.folder / ("copy" + ck.TASK_SUFFIX)).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="not the task record"):
        cp.read("copy")
    record["fingerprint"] = "0" * 64
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="other settings"):
        cp.read("a")
    # Unlike load, read renames nothing.
    assert path.exists() and not list(cp.folder.glob("*" + ck.DAMAGED_SUFFIX))


def test_an_interrupted_task_run_resumes_with_the_same_values(tmp_path):
    def worker(key):
        """A deterministic task."""
        return {"key": key, "value": len(key) * 0.1}

    keys = ["t1", "t22", "t333"]
    reference = ck.run_tasks(keys, worker, (), ck.Checkpoint.open(tmp_path / "ref", FINGERPRINT, False), progress=None)
    calls = []

    def stop_at_second(key):
        """The same task, but the run is stopped (as by Ctrl+C) when the second one starts."""
        if calls:
            raise KeyboardInterrupt
        calls.append(key)
        return worker(key)

    cp = ck.Checkpoint.open(tmp_path / "run", FINGERPRINT, False)
    with pytest.raises(KeyboardInterrupt):
        ck.run_tasks(keys, stop_at_second, (), cp, progress=None)
    # Resume: the finished task is loaded, the rest run, and the values are the same.
    resumed = ck.run_tasks(keys, worker, (), ck.Checkpoint.open(tmp_path / "run", FINGERPRINT, True), progress=None)
    assert resumed == reference


def test_worker_processes_get_one_blas_thread(tmp_path):
    cp = _open(tmp_path)
    out = ck.run_tasks(["w1", "w2"], blas_settings, (), cp, workers=2, progress=None)
    for value in out.values():
        assert all(value[name] == "1" for name in ck.BLAS_THREAD_VARIABLES)


def test_the_single_thread_environment_restores_the_previous_values(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    with ck.single_blas_thread_environment():
        assert all(os.environ[name] == "1" for name in ck.BLAS_THREAD_VARIABLES)
    # A value set before comes back; a variable that was not set is removed again.
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert "MKL_NUM_THREADS" not in os.environ


def test_publish_renames_only_checked_outputs(tmp_path):
    out = tmp_path / "run"

    def write(folder):
        """Writes one output file."""
        (folder / "a.txt").write_text("a", encoding="utf-8")

    def bad_verify(folder):
        """A check that finds a problem."""
        raise RuntimeError("wrong")

    # A failed check: no output folder; the partial folder stays for inspection.
    with pytest.raises(RuntimeError):
        ck.publish(out, write, bad_verify)
    assert not out.exists() and (tmp_path / "run.partial" / "a.txt").exists()
    # The next attempt replaces the left-over partial folder and publishes.
    lines = []
    ck.publish(out, write, lambda folder: None, log=lines.append)
    assert (out / "a.txt").read_text(encoding="utf-8") == "a"
    assert not (tmp_path / "run.partial").exists()
    assert lines and "replaced" in lines[0]
    # A finished output is never replaced.
    with pytest.raises(FileExistsError):
        ck.publish(out, write, lambda folder: None)


def test_format_duration():
    assert ck.format_duration(59.4) == "59 s"
    assert ck.format_duration(600.0) == "10.0 min"
    assert ck.format_duration(4 * 3600.0) == "4.0 h"
    assert ck.format_duration(float("nan")) == "unknown"
