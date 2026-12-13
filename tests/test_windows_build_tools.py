from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.setup import windows_build_tools as tools


def test_bootstrap_precedes_pip_and_stops_on_failure():
    wrapper = (Path(__file__).resolve().parents[1] / "setup.bat").read_text()
    call = "%VENV_PYTHON% -m scripts.setup.windows_build_tools\nif errorlevel 1 exit /b 1"
    assert wrapper.index(":venv_ready\n\nset VENV_PYTHON") < wrapper.index(call) < wrapper.index("-m pip")


@pytest.fixture
def arm(monkeypatch, tmp_path):
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path))
    monkeypatch.setattr(tools.sysconfig, "get_platform", lambda: "win-arm64")
    installer = tmp_path / "Microsoft Visual Studio" / "Installer"
    installer.mkdir(parents=True)
    run = Mock()
    monkeypatch.setattr(tools.subprocess, "run", run)
    return installer, run


@pytest.mark.parametrize("platform", ["win-amd64", "win32", "linux-aarch64"])
def test_other_interpreters_skip_discovery(arm, monkeypatch, platform):
    monkeypatch.setattr(tools.sysconfig, "get_platform", lambda: platform)
    tools.ensure_build_tools()
    arm[1].assert_not_called()


def test_fresh_install_rechecks_actual_compiler(arm):
    installer, run = arm
    root = installer.parent / "Build Tools"

    def execute(cmd, **kwargs):
        if cmd[0] == "winget":
            assert "Microsoft.VisualStudio.2022.BuildTools" in cmd
            assert "--wait" in cmd[-1]
            assert all(component in cmd[-1] for component in tools.COMPONENTS)
            (installer / "vswhere.exe").touch()
            vc = root / "VC" / "Auxiliary" / "Build"
            vc.mkdir(parents=True)
            (vc / "vcvarsall.bat").touch()
        elif isinstance(cmd, list):
            assert cmd[2] == "*"
            return Mock(stdout=f"{installer}\r\n{root}\r\n")
        else:
            assert "arm64 && cl" in cmd
            work = Path(kwargs["cwd"])
            assert "_M_ARM64" in (work / "probe.cpp").read_text()
            (work / "probe.exe").touch()
        return Mock(returncode=0)

    run.side_effect = execute
    tools.ensure_build_tools()
    tools.ensure_build_tools()
    assert run.call_count == 5


@pytest.mark.parametrize("status, message", [(3010, "Restart Windows"), (5, "exit 5"), (0, "check failed")])
def test_partial_install_modified_and_failure_blocks_pip(arm, status, message):
    installer, run = arm
    (installer / "vswhere.exe").touch()
    run.side_effect = [Mock(stdout=""), Mock(stdout="Build Tools\n"), Mock(returncode=status), Mock(stdout="")]
    with pytest.raises(SystemExit, match=message):
        tools.ensure_build_tools()
    assert tools.PRODUCT in run.call_args_list[1].args[0]
    modify = run.call_args_list[2]
    assert "RunAs" in modify.args[0][-1]
    args = modify.kwargs["env"]["LAB_ARGS"]
    assert 'modify --installPath "Build Tools"' in args
    assert "VC.Tools.ARM64" in args and "--wait" not in args


@pytest.mark.parametrize("status, output", [(1, True), (0, False)])
def test_probe_requires_success_and_binary(arm, status, output):
    root, run = arm
    vc = root / "VC" / "Auxiliary" / "Build"
    vc.mkdir(parents=True)
    (vc / "vcvarsall.bat").touch()

    def execute(cmd, **kwargs):
        if output:
            (Path(kwargs["cwd"]) / "probe.exe").touch()
        return Mock(returncode=status)

    run.side_effect = execute
    assert not tools.can_build(root)
