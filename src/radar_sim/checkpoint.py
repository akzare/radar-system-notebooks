"""Checkpoint and resume for long measurement runs (plan section 2.2 item 13).

A long run is split into tasks. Each finished task is kept on disk at once, so a run that stops (a crash, a
kill, a Ctrl+C, a computer that sleeps for good) loses at most the tasks that were running. The files live
in a folder next to the output folder:

    <output>.checkpoint/
        fingerprint.json        the run's settings, seed, git commit and versions (no timestamps)
        <task key>.task.json    one finished task, written by save()

How a tool uses this module:

1. ``Checkpoint.open(output_dir, fingerprint, resume)`` before any work. A new run creates the folder. An
   existing folder without ``resume`` is refused, so finished tasks are never thrown away by mistake; with
   ``resume`` its fingerprint must equal the new one, so tasks of different settings are never mixed.
2. ``run_tasks(...)`` loads the finished tasks, runs only the missing ones (in this process or in worker
   processes with one BLAS thread each), saves each one at once and prints one progress line per task.
   A run in several steps calls it once per step (``other_keys``); a task of a later step can read the
   result of an earlier one with ``Checkpoint.read``.
3. ``publish(output_dir, write, verify)`` writes the outputs into ``<output>.partial``, checks them and only
   then renames that folder to the output folder.
4. ``Checkpoint.remove()`` deletes the checkpoint, after ``publish`` has succeeded.

Every write goes to a temporary file that is flushed, synced to the disk (fsync) and then renamed over the
real name. A rename is atomic, so a stop in the middle of a write never leaves half a file under a real
name. A task file that cannot be read anyway (a damaged disk, a file edited by hand) is renamed
``.damaged``, reported, and its task runs again.

Task values are JSON (numbers, strings, lists, dicts; NaN allowed). This module imports no NumPy, so a tool
can set the BLAS thread variables before NumPy is loaded.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

# Suffix of the checkpoint folder, added to the output folder's name.
CHECKPOINT_SUFFIX = ".checkpoint"
# Suffix of the folder that receives the final outputs before the rename.
PARTIAL_SUFFIX = ".partial"
# The file that records which settings the tasks belong to.
FINGERPRINT_FILE = "fingerprint.json"
# Extension of one finished task.
TASK_SUFFIX = ".task.json"
# Extension added to a task file that could not be used.
DAMAGED_SUFFIX = ".damaged"
# Allowed task keys: letters, digits, dot, plus, dash and underscore (safe as file names everywhere).
KEY_PATTERN = re.compile(r"[A-Za-z0-9._+-]+")
# Environment variables that set the thread count of the BLAS libraries NumPy and SciPy may use.
BLAS_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class FingerprintMismatch(ValueError):
    """A checkpoint folder that does not belong to this run: no fingerprint, or the fingerprint of other settings."""


def checkpoint_dir(output_dir) -> Path:
    """The checkpoint folder of an output folder: the same path with '.checkpoint' added.

    Parameters
    ----------
    output_dir : str or Path
        The run's output folder.
    """
    output_dir = Path(output_dir)
    return output_dir.with_name(output_dir.name + CHECKPOINT_SUFFIX)


def partial_dir(output_dir) -> Path:
    """The folder that receives the final outputs before they are checked and renamed: '<output>.partial'.

    Parameters
    ----------
    output_dir : str or Path
        The run's output folder.
    """
    output_dir = Path(output_dir)
    return output_dir.with_name(output_dir.name + PARTIAL_SUFFIX)


def canonical_json(value) -> str:
    """One JSON text with sorted keys and no spaces, so two equal values always give the same text.

    NaN and infinity are refused: a NaN would not compare equal to itself in a fingerprint.

    Parameters
    ----------
    value : JSON-ready object
        Numbers, strings, booleans, None, lists and dicts with string keys.
    """
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint_digest(fingerprint) -> str:
    """SHA-256 of the canonical text of a fingerprint (hexadecimal), stored in every task file.

    Parameters
    ----------
    fingerprint : JSON-ready dict
        The run's settings.
    """
    return hashlib.sha256(canonical_json(fingerprint).encode("utf-8")).hexdigest()


def _fsync_directory(folder: Path) -> None:
    """Sync a folder's entry list to the disk, so a rename in it survives a power loss (where the system allows it).

    Parameters
    ----------
    folder : Path
        The folder that holds a renamed file.
    """
    try:
        # POSIX: a folder can be opened read-only and synced. Windows cannot open folders this way.
        handle = os.open(str(folder), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(handle)
    except OSError:
        # Some file systems do not support syncing a folder; the file itself was already synced.
        pass
    finally:
        os.close(handle)


def atomic_write_text(path, text: str) -> None:
    """Write a text file so that it is either complete or absent under its real name.

    The text goes to '<name>.tmp', is flushed and synced to the disk, and the temporary file is then
    renamed over the real name (atomic on POSIX and Windows).

    Parameters
    ----------
    path : str or Path
        The real file name.
    text : str
        The content (UTF-8, newlines written as LF on every system).
    """
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    # newline="\n": the same bytes on Windows and Linux.
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        # Push the bytes to the disk before the rename.
        stream.flush()
        os.fsync(stream.fileno())
    # The rename makes the complete file visible under its real name in one step.
    os.replace(temporary, path)
    _fsync_directory(path.parent)


@dataclass(frozen=True)
class Checkpoint:
    """The checkpoint folder of one run. Create it with ``Checkpoint.open``.

    Parameters
    ----------
    folder : Path
        The '<output>.checkpoint' folder.
    digest : str
        SHA-256 of the run's fingerprint (see ``fingerprint_digest``).
    """

    folder: Path
    digest: str

    def __post_init__(self) -> None:
        """Validate the fields: a path and a 64-character hexadecimal digest."""
        if not isinstance(self.folder, Path):
            raise ValueError("folder must be a pathlib.Path")
        if not isinstance(self.digest, str) or not re.fullmatch(r"[0-9a-f]{64}", self.digest):
            raise ValueError("digest must be a SHA-256 hexadecimal string")

    @classmethod
    def open(cls, output_dir, fingerprint: dict, resume: bool) -> "Checkpoint":
        """Create the checkpoint folder of a new run, or reopen the folder of a stopped run.

        Parameters
        ----------
        output_dir : str or Path
            The run's output folder (it must not exist yet; the tool checks that).
        fingerprint : dict
            The run's settings, seed, git commit and versions, as JSON-ready values without timestamps.
        resume : bool
            True to continue a stopped run; False for a new run.

        Raises FileExistsError for an existing checkpoint without resume, and FingerprintMismatch (a
        ValueError) when the existing folder has no fingerprint or the fingerprint of other settings.
        """
        if not isinstance(resume, bool):
            raise ValueError("resume must be True or False")
        folder = checkpoint_dir(output_dir)
        text = canonical_json(fingerprint)
        digest = fingerprint_digest(fingerprint)
        if folder.exists():
            # An earlier run left finished tasks here: never reuse or discard them silently.
            if not resume:
                raise FileExistsError(
                    f"a checkpoint of an earlier run exists: {folder}. "
                    "Add --resume to continue that run, or delete the folder to start again."
                )
            saved_path = folder / FINGERPRINT_FILE
            if not saved_path.exists():
                raise FingerprintMismatch(f"{folder} has no {FINGERPRINT_FILE}; it is not a checkpoint folder")
            try:
                saved = json.loads(saved_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, ValueError) as error:
                # A fingerprint that cannot be read proves nothing about the tasks: refuse them.
                raise FingerprintMismatch(f"{saved_path} cannot be read ({error.__class__.__name__}); delete the folder to start again") from error
            # Resuming needs exactly the same settings, seed, code and versions.
            if canonical_json(saved) != text:
                raise FingerprintMismatch(
                    f"the checkpoint in {folder} was made with other settings, code or versions; "
                    "rerun the same command in the same environment, or delete the folder to start again"
                )
            return cls(folder, digest)
        # A new run (resume=True without a checkpoint simply starts from the beginning).
        folder.mkdir(parents=True)
        # The fingerprint is written first, so every task file in the folder belongs to it.
        atomic_write_text(folder / FINGERPRINT_FILE, text + "\n")
        return cls(folder, digest)

    def _path(self, key: str) -> Path:
        """The file of one task; the key must be safe as a file name.

        Parameters
        ----------
        key : str
            The task key.
        """
        if not isinstance(key, str) or not KEY_PATTERN.fullmatch(key):
            raise ValueError(f"task keys may contain only letters, digits, '.', '+', '-' and '_': {key!r}")
        return self.folder / (key + TASK_SUFFIX)

    def save(self, key: str, value):
        """Keep one finished task on disk, atomically, and return the value as it reads back from the file.

        Returning the read-back value lets a tool use exactly what a resumed run would load, so both give
        the same outputs.

        Parameters
        ----------
        key : str
            The task key.
        value : JSON-ready object
            The task's result (NaN allowed).
        """
        path = self._path(key)
        # The record names its key and fingerprint, so a misplaced or foreign file is recognized on load.
        record = {"key": key, "fingerprint": self.digest, "value": value}
        text = json.dumps(record, sort_keys=True, allow_nan=True) + "\n"
        atomic_write_text(path, text)
        return json.loads(text)["value"]

    def load(self, validate: Optional[Callable[[str, object], Optional[str]]] = None, log: Optional[Callable[[str], None]] = None) -> dict:
        """Every task finished earlier, by key. Damaged task files are renamed '.damaged' and left out.

        A file is damaged if it cannot be read as JSON, is not a task record, names another key or another
        fingerprint, or fails ``validate``. Its task then simply runs again. Left-over '.tmp' files of an
        interrupted write are ignored.

        Parameters
        ----------
        validate : callable, optional
            (key, value) -> None when the value is a complete result of that task, else a short reason.
        log : callable, optional
            Receives one line per damaged file.
        """
        finished = {}
        for path in sorted(self.folder.glob("*" + TASK_SUFFIX)):
            # The key is the file name without its extension.
            key = path.name[: -len(TASK_SUFFIX)]
            problem = None
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, ValueError) as error:
                problem = f"unreadable ({error.__class__.__name__})"
                record = None
            if problem is None:
                if not isinstance(record, dict) or set(record) != {"key", "fingerprint", "value"}:
                    problem = "not a task record"
                elif record["key"] != key:
                    problem = "its key does not match its file name"
                elif record["fingerprint"] != self.digest:
                    problem = "it belongs to other settings"
                elif validate is not None:
                    problem = validate(key, record["value"])
            if problem is None:
                finished[key] = record["value"]
                continue
            # Keep the evidence, out of the way of the next load, and measure the task again.
            target = path.with_name(path.name + DAMAGED_SUFFIX)
            os.replace(path, target)
            if log is not None:
                log(f"damaged task file {path.name}: {problem}; renamed to {target.name}, the task runs again")
        return finished

    def read(self, key: str, validate: Optional[Callable[[str, object], Optional[str]]] = None):
        """The value of one finished task, for a later task that needs it (for example in a worker process).

        Unlike ``load`` it renames nothing: a missing or unusable file raises ValueError, because the task
        that wanted it cannot go on without it.

        Parameters
        ----------
        key : str
            The task key.
        validate : callable, optional
            (key, value) -> None when the value is a complete result of that task, else a short reason.
        """
        # The task's file; the key must be safe as a file name.
        path = self._path(key)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as error:
            # A missing, unreadable or cut-off file cannot give the value.
            raise ValueError(f"task {key} cannot be read from {path} ({error.__class__.__name__})") from error
        # The same tests as in load: a task record of this key and of this run's fingerprint.
        if not isinstance(record, dict) or set(record) != {"key", "fingerprint", "value"} or record["key"] != key:
            raise ValueError(f"{path} is not the task record of {key}")
        if record["fingerprint"] != self.digest:
            raise ValueError(f"{path} belongs to other settings")
        # The caller's own test of a complete result, if it gave one.
        problem = None if validate is None else validate(key, record["value"])
        if problem is not None:
            raise ValueError(f"task {key} is incomplete: {problem}")
        return record["value"]

    def remove(self) -> None:
        """Delete the checkpoint folder; call it only after ``publish`` has succeeded."""
        shutil.rmtree(self.folder)


@contextmanager
def single_blas_thread_environment():
    """Set every BLAS thread variable to 1 inside the block, for the worker processes started there.

    Worker processes are started with the 'spawn' method, so they load NumPy afresh and read these
    variables. The previous values are restored when the block ends.
    """
    saved = {name: os.environ.get(name) for name in BLAS_THREAD_VARIABLES}
    for name in BLAS_THREAD_VARIABLES:
        os.environ[name] = "1"
    try:
        yield
    finally:
        for name, old in saved.items():
            # A variable that was not set before is removed again.
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old


def format_duration(seconds: float) -> str:
    """A short readable duration: seconds below 2 minutes, minutes below 2 hours, else hours.

    Parameters
    ----------
    seconds : float
        A duration (s); NaN or infinity give 'unknown'.
    """
    if not math.isfinite(seconds):
        return "unknown"
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def run_tasks(
    keys: Sequence[str],
    worker: Callable,
    worker_args: tuple,
    checkpoint: Checkpoint,
    workers: int = 1,
    progress: Optional[Callable[[str], None]] = print,
    summarize: Optional[Callable[[str, object], str]] = None,
    validate: Optional[Callable[[str, object], Optional[str]]] = None,
    clock: Callable[[], float] = time.perf_counter,
    other_keys: Sequence[str] = (),
) -> dict:
    """Run every task that the checkpoint does not hold yet, saving each one at once; return all values by key.

    The result of a task must depend only on its key and worker_args, never on the order of the tasks or
    the number of workers. With workers = 1 the tasks run in this process (simplest to debug, and what
    tests use). With more, they run in worker processes started with 'spawn', each with one BLAS thread;
    the worker function must then be a module-level function.

    A run can have several steps, one call each, sharing one checkpoint (for example tasks whose results
    later tasks read with ``Checkpoint.read``). Each call names the other steps' keys in other_keys: their
    files may already be in the checkpoint, and they are neither run nor returned by this call.

    Parameters
    ----------
    keys : sequence of str
        Every task of the run, in a fixed order (distinct, safe as file names).
    worker : callable
        worker(key, *worker_args) -> JSON-ready result of one task.
    worker_args : tuple
        Extra arguments of every call (picklable).
    checkpoint : Checkpoint
        The run's checkpoint.
    workers : int
        Number of processes, at least 1.
    progress : callable, optional
        Receives one line per finished task: the count, the task, its summary, the time so far and left.
    summarize : callable, optional
        (key, value) -> a short text for the progress line.
    validate : callable, optional
        (key, value) -> None for a complete result, else a reason (used on load and on every new result).
    clock : callable
        Seconds as a float; replaceable in tests.
    other_keys : sequence of str
        The keys of the run's other steps (see above).
    """
    keys = tuple(keys)
    if len(set(keys)) != len(keys):
        raise ValueError("task keys must be distinct")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    # This step's keys and the other steps' keys, which must not overlap.
    own, other = set(keys), set(other_keys)
    if own & other:
        raise ValueError("a task cannot belong to this step and to another step")
    # Tasks finished by an earlier, stopped run with the same fingerprint (validate must accept every step's tasks).
    loaded = checkpoint.load(validate=validate, log=progress)
    unknown = sorted(set(loaded) - own - other)
    if unknown:
        raise ValueError(f"{checkpoint.folder} holds tasks that are not part of this run: {unknown[:3]}")
    # This step's finished tasks only; the other steps' files stay untouched.
    finished = {key: value for key, value in loaded.items() if key in own}
    pending = [key for key in keys if key not in finished]
    if finished and progress is not None:
        progress(f"resuming: {len(finished)} of {len(keys)} tasks were finished earlier, {len(pending)} to go")
    start = clock()
    done_now = 0

    def record(key: str, value) -> None:
        """Check one result, save it at once, keep its read-back value and print the progress line."""
        nonlocal done_now
        if validate is not None:
            problem = validate(key, value)
            if problem is not None:
                raise RuntimeError(f"task {key} returned an incomplete result: {problem}")
        finished[key] = checkpoint.save(key, value)
        done_now += 1
        if progress is not None:
            # Time left: the tasks still missing at this run's own average pace (all workers together).
            elapsed = clock() - start
            left = elapsed / done_now * (len(keys) - len(finished))
            text = "" if summarize is None else ": " + summarize(key, finished[key])
            progress(f"[{len(finished)}/{len(keys)}] {key}{text} ({format_duration(elapsed)} so far, about {format_duration(left)} left)")

    if workers == 1:
        for key in pending:
            record(key, worker(key, *worker_args))
    elif pending:
        with single_blas_thread_environment():
            pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
            try:
                futures = {pool.submit(worker, key, *worker_args): key for key in pending}
                # Results are stored by key, so the completion order does not matter.
                for future in as_completed(futures):
                    record(futures[future], future.result())
            except BaseException:
                # Stop at once: tasks not yet started are cancelled; finished ones are already saved.
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            pool.shutdown(wait=True)
    return {key: finished[key] for key in keys}


def publish(output_dir, write: Callable[[Path], None], verify: Callable[[Path], None], log: Optional[Callable[[str], None]] = None) -> None:
    """Write the final outputs into '<output>.partial', check them, then rename that folder to the output folder.

    If ``write`` or ``verify`` raises, the partial folder stays for inspection and the output folder is
    not created; the caller keeps its checkpoint, so nothing is lost.

    Parameters
    ----------
    output_dir : str or Path
        The run's output folder; it must not exist.
    write : callable
        write(folder) writes every output file into folder.
    verify : callable
        verify(folder) raises if any output is missing or wrong.
    log : callable, optional
        Receives a line when a partial folder of an earlier attempt is replaced.
    """
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    partial = partial_dir(output_dir)
    if partial.exists():
        # Left by a run stopped while writing its outputs; everything in it can be written again from the checkpoint.
        shutil.rmtree(partial)
        if log is not None:
            log(f"replaced the unfinished outputs of an earlier attempt: {partial}")
    partial.mkdir(parents=True)
    write(partial)
    verify(partial)
    # One rename makes the checked outputs appear complete under the real name.
    os.replace(partial, output_dir)
    _fsync_directory(output_dir.parent)
