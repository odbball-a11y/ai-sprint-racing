"""One training at a time on a car (Nov 2026: two trainings ran on DONKEY_KONG at once, the game
restarted while the first was still going; the weaker one saved last and overwrote the good result).

`hold(folder)` locks a folder for as long as the block runs; a second process (or a second hold)
raises `Busy`.  The lock is the operating system's, on a small file in the temporary folder, so it
frees itself when a process ends however it ends (crash, kill, power cut): nothing to clean up, and
nothing is written into the car's own folder.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

DIR = Path(tempfile.gettempdir()) / "narming-locks"


class Busy(RuntimeError):
    """Something is already training this folder."""


def _file(folder) -> Path:
    key = os.path.normcase(str(Path(folder).resolve()))
    return DIR / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:20] + ".lock")


def _lock(f) -> None:
    f.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(f) -> None:
    f.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


WAIT = 1.0           # how long a starting training waits for a passing check (`held`) to let go


@contextmanager
def hold(folder, wait: float = WAIT):
    DIR.mkdir(parents=True, exist_ok=True)
    f = open(_file(folder), "a+b")
    try:
        deadline = time.monotonic() + wait
        while True:
            try:
                _lock(f)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise Busy(f"{Path(folder).name} is already training "
                               "(another training of it is still running)") from None
                time.sleep(0.05)
        try:
            yield
        finally:
            _unlock(f)
    finally:
        f.close()


def held(folder) -> bool:
    """Is something training this folder now?"""
    try:
        with hold(folder, wait=0.0):
            return False
    except Busy:
        return True


_SEEN: dict = {}


def held_recently(folder, ttl: float = 1.0) -> bool:
    """`held`, looked up at most once a `ttl` seconds (screens ask every frame)."""
    now = time.monotonic()
    at, answer = _SEEN.get(str(folder), (-1e9, False))
    if now - at >= ttl:
        answer = held(folder)
        _SEEN[str(folder)] = (now, answer)
    return answer


def one_at_a_time(folder_of):
    """Decorator: the call holds the lock of the folder `folder_of(arguments)` names."""
    def wrap(fn):
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def locked(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            with hold(folder_of(bound.arguments)):
                return fn(*args, **kwargs)
        return locked
    return wrap
