"""Crash-safe claims for shared full-chain IDPFold2 outputs."""
import fcntl
from contextlib import contextmanager
from functools import wraps
from pathlib import Path


@contextmanager
def artifact_lock(path, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + '.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def prediction_claim(function):
    @wraps(function)
    def claimed(self, sequence, dest, *args, **kwargs):
        dest = Path(dest)
        with artifact_lock(dest, blocking=False) as acquired:
            if not acquired:
                return False
            if dest.exists():
                if not dest.with_suffix('.json').exists():
                    raise RuntimeError('Prediction is missing provenance: ' + str(dest))
                return True
            function(self, sequence, dest, *args, **kwargs)
            return True
    claimed.uses_artifact_lock = True
    return claimed
