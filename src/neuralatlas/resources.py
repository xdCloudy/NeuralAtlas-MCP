"""Memory headroom on the host and in a visible Linux cgroup v2 hierarchy."""

import sys
from pathlib import Path, PurePosixPath


def cgroup_memory_headroom() -> int | None:
    if sys.platform != "linux":
        return None
    try:
        membership = Path("/proc/self/cgroup").read_text(encoding="utf-8")
    except OSError:
        return None
    return cgroup_v2_headroom(Path("/sys/fs/cgroup"), membership)


def cgroup_v2_headroom(mount: Path, membership: str) -> int | None:
    group = next((line[3:] for line in membership.splitlines() if line.startswith("0::")), None)
    if group is None:
        return None
    relative = PurePosixPath(group)
    if not relative.is_absolute() or ".." in relative.parts:
        return None
    location = mount.joinpath(*relative.parts[1:])
    headroom = None
    for path in (location, *location.parents):
        if not path.is_relative_to(mount):
            break
        try:
            maximum = (path / "memory.max").read_text(encoding="ascii").strip()
            if maximum == "max":
                continue
            available = max(
                0, int(maximum) - int((path / "memory.current").read_text(encoding="ascii"))
            )
        except (OSError, ValueError):
            continue
        headroom = available if headroom is None else min(headroom, available)
    return headroom


def effective_memory_headroom(host_bytes: int) -> int:
    limit = cgroup_memory_headroom()
    return host_bytes if limit is None else min(host_bytes, limit)
