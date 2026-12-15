"""Behaviour of scripts/setup_venv.sh, run against a scratch copy with stubbed uv, uname and python."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def scratch(tmp_path):
    """A minimal checkout whose tools only record what the script asks them to do."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(REPO / "scripts" / "setup_venv.sh", tmp_path / "scripts" / "setup_venv.sh")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\ndependencies = ["torch==2.14.1"]\n')
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "activate").write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    uv = f'#!/bin/sh\necho "uv $*" >> "{log}"\n[ "$1" = "--version" ] && echo "uv 0.0.0"\nexit 0\n'
    for path in (bin_dir / "uv", tmp_path / ".venv" / "bin" / "uv"):
        path.write_text(uv)
    (bin_dir / "uname").write_text('#!/bin/sh\n[ "$1" = "-m" ] && echo "$FAKE_ARCH" || echo "$FAKE_OS"\n')
    (bin_dir / "python").write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if sys.argv[1:3] == ['-m', 'ipykernel']:\n"
        f"    open({str(log)!r}, 'a').write('ipykernel ' + ' '.join(sys.argv[3:]) + '\\n')\n"
        "elif sys.argv[1] == '-c':\n"
        "    exec(sys.argv[2])\n"
    )
    for executable in [*bin_dir.iterdir(), tmp_path / ".venv" / "bin" / "uv"]:
        executable.chmod(0o755)
    return tmp_path


def run(scratch, os_name, arch, *args):
    env = {"PATH": f"{scratch / 'bin'}:/usr/bin:/bin", "HOME": str(scratch), "FAKE_OS": os_name, "FAKE_ARCH": arch}
    result = subprocess.run(
        ["bash", str(scratch / "scripts" / "setup_venv.sh"), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=scratch,
        check=False,
    )
    calls = (scratch / "calls.log").read_text() if (scratch / "calls.log").exists() else ""
    return result, calls


@pytest.mark.parametrize(
    ("os_name", "arch", "runtime", "install", "ready"),
    [
        ("Darwin", "arm64", False, "-e .[macos] --group dev", "Development environment ready"),
        ("Darwin", "arm64", True, "-e .[macos]", "Native Apple Silicon (MPS) environment ready"),
        (
            "Linux",
            "x86_64",
            False,
            "--torch-backend cu132 -e .[all-cuda13] --group dev",
            "Development environment ready",
        ),
        ("Linux", "x86_64", True, "--torch-backend cu132 -e .[all-cuda13]", "Native CUDA 13 environment ready"),
    ],
)
def test_kernel_is_registered_for_development_installs_only(scratch, os_name, arch, runtime, install, ready):
    result, calls = run(scratch, os_name, arch, *(["--runtime"] if runtime else []))
    assert result.returncode == 0, result.stderr
    assert install in calls
    assert ready in result.stdout
    assert ("ipykernel install" in calls) is (not runtime)
    if os_name == "Darwin":
        assert "cu132" not in calls  # no CUDA wheels on a Mac


def test_runtime_profile_is_refused_on_unsupported_platforms(scratch):
    result, calls = run(scratch, "Darwin", "x86_64", "--runtime")
    assert result.returncode == 1
    assert "Linux x86_64 only" in result.stderr
    assert calls == ""
