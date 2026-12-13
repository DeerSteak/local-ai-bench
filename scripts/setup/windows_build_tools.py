"""Windows bootstrap runs before third-party Python dependencies are available."""

import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile


PRODUCT = "Microsoft.VisualStudio.Product.BuildTools"
COMPONENTS = (
    "Microsoft.VisualStudio.Workload.VCTools",
    "Microsoft.VisualStudio.Component.VC.Tools.ARM64",
    "Microsoft.VisualStudio.Component.Windows11SDK.26100",
)


def installations(installer, product):
    vswhere = installer / "vswhere.exe"
    if not vswhere.is_file():
        return []
    result = subprocess.run(
        [str(vswhere), "-products", product, "-version", "[17.0,18.0)" if product == PRODUCT else "[17.0,)",
         "-property", "installationPath", "-utf8"],
        check=True, capture_output=True, encoding="utf-8-sig",
    )
    return [Path(line) for line in result.stdout.splitlines() if line]


def can_build(root):
    vcvars = root / "VC" / "Auxiliary" / "Build" / "vcvarsall.bat"
    if not vcvars.is_file():
        return False
    with tempfile.TemporaryDirectory() as work:
        (Path(work) / "probe.cpp").write_text(
            "#include <windows.h>\n#ifndef _M_ARM64\n#error Wrong target\n#endif\n"
            "int main() { return GetCurrentProcessId() == 0; }\n"
        )
        result = subprocess.run(
            'cmd.exe /d /c call "%LAB_VCVARS%" arm64 && cl /nologo probe.cpp',
            cwd=work, env={**os.environ, "LAB_VCVARS": str(vcvars)}, capture_output=True,
        )
        return result.returncode == 0 and (Path(work) / "probe.exe").is_file()


def install(installer):
    args = "--passive --norestart --includeRecommended" + "".join(
        f" --add {component}" for component in COMPONENTS
    )
    existing = installations(installer, PRODUCT)
    if existing:
        return subprocess.run([
            "powershell.exe", "-NoProfile", "-Command",
            "$ErrorActionPreference='Stop'; "
            "$p=Start-Process -FilePath $env:LAB_INSTALLER -Verb RunAs -Wait -PassThru "
            "-ArgumentList $env:LAB_ARGS; exit $p.ExitCode",
        ], env={**os.environ, "LAB_INSTALLER": str(installer / "setup.exe"),
                "LAB_ARGS": f'modify --installPath "{existing[0]}" {args}'}).returncode
    return subprocess.run([
        "winget", "install", "--exact", "--id", "Microsoft.VisualStudio.2022.BuildTools",
        "--source", "winget", "--accept-package-agreements", "--accept-source-agreements",
        "--override", f"--wait {args}",
    ]).returncode


def ensure_build_tools():
    if sysconfig.get_platform().lower() != "win-arm64":
        return
    installer = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio" / "Installer"
    if any(map(can_build, installations(installer, "*"))):
        return
    sys.stdout.write("Installing Visual C++ Arm64 Build Tools and Windows SDK ...\n")
    sys.stdout.flush()
    status = install(installer)
    if status == 3010:
        raise SystemExit("Restart Windows and rerun setup.bat to finish installing Visual C++.")
    if status or not any(map(can_build, installations(installer, "*"))):
        raise SystemExit(f"Visual C++ Arm64 build check failed (installer exit {status}). "
                         "Check MSVC ARM64 and the Windows SDK in Visual Studio Installer, then rerun setup.bat.")


if __name__ == "__main__":
    try:
        ensure_build_tools()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Visual C++ setup failed. Check winget and Visual Studio Installer. {exc}") from exc
