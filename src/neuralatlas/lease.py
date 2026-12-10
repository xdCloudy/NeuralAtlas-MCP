"""Operating-system leases for one local state directory."""

import errno
import os
import stat
import sys
from pathlib import Path

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

RETRY_SECONDS = 0.05
WORKER_READY = b"ready\n"
CONTENDED = {errno.EACCES, errno.EAGAIN, errno.EDEADLK}


class Lease:
    """Keep the same lock file for every participant; closing releases the lease."""

    def __init__(self, path: Path):
        self.path = path
        self.fd: int | None = None

    def __enter__(self):
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        if self.path.is_symlink():
            raise ValueError("Worker lease must be a regular file")
        try:
            self.fd = os.open(self.path, flags, 0o600)
        except OSError:
            raise ValueError("Cannot open worker lease in the state directory") from None
        if not stat.S_ISREG(os.fstat(self.fd).st_mode):
            os.close(self.fd)
            raise ValueError("Worker lease must be a regular file")
        return self

    def acquire(self) -> bool:
        try:
            if sys.platform == "win32":
                msvcrt.locking(self.fd, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in CONTENDED:
                raise ValueError("State directory does not support worker leases") from None
            return False
        return True

    def __exit__(self, *_exc):
        os.close(self.fd)
