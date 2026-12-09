"""Check the locked pins for the current host against PyPI advisories."""

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    report = subprocess.check_output(
        [
            "uv",
            "export",
            "--locked",
            "--format",
            "requirements-txt",
            "--no-hashes",
            "--no-emit-project",
            "--no-dev",
            "--all-extras",
        ],
        text=True,
    )
    # PyPI advisories index the upstream torch version, not its +cpu wheel label.
    report = re.sub(r"(?m)^(torch==[^+\s]+)\+cpu", r"\1", report)
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "requirements.txt"
        path.write_text(report, encoding="utf-8")
        return subprocess.call(
            [
                sys.executable,
                "-m",
                "pip_audit",
                "--disable-pip",
                "--no-deps",
                "--progress-spinner",
                "off",
                "-r",
                str(path),
            ]
        )


if __name__ == "__main__":
    raise SystemExit(main())
