from pathlib import Path
import io
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.setup.runtime_update import (
    detect_nvidia_compute_capability, detect_nvidia_max_cuda_version,
    fetch_latest_llamacpp_source_tag, fetch_llamacpp_release, fetch_llamacpp_releases,
    homebrew_llamacpp_prefix,
    llamacpp_clone_command,
    latest_llamacpp_tag_from_refs, llamacpp_build_job_count, llamacpp_build_parallel_args,
    llamacpp_cmake_flags, llamacpp_source_release, normalize_llamacpp_release_tag,
    rebuild_managed_llamacpp,
    RuntimeUpdateControl, select_macos_llamacpp_asset, select_windows_llamacpp_assets,
    update_homebrew_llamacpp, update_macos_llamacpp, update_windows_llamacpp,
    update_managed_vllm, validate_vllm_environment, vllm_executable,
)
from scripts.setup.vllm_install import VllmSupport


SUPPORT = VllmSupport("supported", "cuda_wheel", "supported")
SOURCE_RELEASE = {"tag_name": "b10362"}


@pytest.fixture(autouse=True)
def windows_release_host(monkeypatch):
    monkeypatch.setattr("platform.machine", lambda: "AMD64")


def test_llamacpp_source_release_provides_tag_and_numeric_build():
    assert llamacpp_source_release(SOURCE_RELEASE) == ("b10362", "10362")
    with pytest.raises(ValueError, match="release tag"):
        llamacpp_source_release({"tag_name": "latest"})


def test_latest_llamacpp_source_tag_uses_numeric_tag_order():
    refs = "\n".join([
        "aaa\trefs/tags/b9999",
        "bbb\trefs/tags/b10000",
        "ccc\trefs/tags/not-a-build",
    ])

    assert latest_llamacpp_tag_from_refs(refs) == "b10000"


def test_latest_llamacpp_source_tag_reports_git_failure():
    def run(command, **kwargs):
        assert command[-1] == "b*"
        assert kwargs["timeout"] == 30
        return SimpleNamespace(returncode=1, stdout="", stderr="network unavailable")

    with pytest.raises(RuntimeError, match="network unavailable"):
        fetch_latest_llamacpp_source_tag(run=run)


def test_llamacpp_release_tag_accepts_prefixed_or_numeric_values():
    assert normalize_llamacpp_release_tag("b10362") == "b10362"
    assert normalize_llamacpp_release_tag(" 10362 ") == "b10362"
    with pytest.raises(ValueError, match="release tag"):
        normalize_llamacpp_release_tag("main")


def test_release_history_keeps_numeric_builds_including_prereleases():
    payload = [
        {"tag_name": "b10362", "draft": False, "prerelease": True},
        {"tag_name": "b10361", "draft": False, "prerelease": False},
        {"tag_name": "b10360", "draft": True, "prerelease": False},
        {"tag_name": "nightly", "draft": False, "prerelease": False},
    ]

    class Response:
        def __init__(self, text): self.stream = io.StringIO(text)
        def read(self, *args): return self.stream.read(*args)
        def __enter__(self): return self
        def __exit__(self, *_args): pass

    releases = fetch_llamacpp_releases(
        opener=lambda *_args, **_kwargs: Response(json.dumps(payload)),
    )

    assert [release["tag_name"] for release in releases] == ["b10362", "b10361"]


def test_latest_llamacpp_release_uses_first_build_tag_not_unrelated_latest_release():
    payload = [
        {"tag_name": "v0.2.0", "draft": False, "prerelease": False, "assets": []},
        {"tag_name": "b10362", "draft": False, "prerelease": False, "assets": []},
    ]

    class Response:
        def __init__(self): self.stream = io.StringIO(json.dumps(payload))
        def read(self, *args): return self.stream.read(*args)
        def __enter__(self): return self
        def __exit__(self, *_args): pass

    assert fetch_llamacpp_release(opener=lambda *_args, **_kwargs: Response())["tag_name"] \
        == "b10362"


def test_llamacpp_clone_checks_out_exact_release_tag(tmp_path):
    assert llamacpp_clone_command(tmp_path / "llama.cpp", "b10362") == [
        "git", "clone", "--branch", "b10362", "--depth", "1",
        "https://github.com/ggml-org/llama.cpp",
        str(tmp_path / "llama.cpp"),
    ]


def test_runtime_update_control_prevents_commands_after_cancellation():
    control = RuntimeUpdateControl()
    control.cancel()
    result = control.run(["never-run"])
    assert result.returncode == -1
    assert result.stderr == "update cancelled"


def test_runtime_update_control_streams_utf8_output(capsys):
    output = []
    control = RuntimeUpdateControl(output.append)

    result = control.run([
        sys.executable, "-c", "print('Downloading — 50% ✓')",
    ])

    assert result.returncode == 0
    assert result.stdout == "Downloading — 50% ✓\n"
    assert output == ["Downloading — 50% ✓\n"]
    assert capsys.readouterr().out == "Downloading — 50% ✓\n"


def test_vllm_executable_uses_platform_venv_layout():
    assert vllm_executable(Path("/runtime"), "posix") == Path("/runtime/bin/vllm")
    assert vllm_executable(Path("C:/runtime"), "nt") == Path("C:/runtime/Scripts/vllm.exe")


def test_validate_vllm_environment_requires_executable(tmp_path):
    result = validate_vllm_environment(tmp_path, run=lambda *args, **kwargs: None)
    assert not result.success
    assert "missing" in result.detail


def test_validate_vllm_environment_captures_version(tmp_path):
    executable = vllm_executable(tmp_path)
    executable.parent.mkdir()
    executable.touch()
    result = validate_vllm_environment(
        tmp_path,
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="vllm 0.10.0\n", stderr=""),
    )
    assert result.success
    assert result.version == "vllm 0.10.0"


def test_validate_vllm_environment_allows_a_slow_cold_import(tmp_path):
    executable = vllm_executable(tmp_path)
    executable.parent.mkdir()
    executable.touch()
    calls = []

    def run(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0, stdout="vllm 0.27.1\n", stderr="")

    assert validate_vllm_environment(tmp_path, run=run).success
    assert calls[0][1]["timeout"] == 60
    assert calls[1][1]["timeout"] == 300


def test_validate_vllm_environment_rejects_wrong_hardware_runtime(tmp_path):
    executable = vllm_executable(tmp_path)
    executable.parent.mkdir()
    executable.touch()

    def run(command, **_kwargs):
        if "-c" in command:
            return SimpleNamespace(returncode=1, stdout="", stderr="PyTorch is not a CUDA build")
        return SimpleNamespace(returncode=0, stdout="vllm 1.0", stderr="")

    result = validate_vllm_environment(tmp_path, support=SUPPORT, run=run)
    assert not result.success
    assert "not a CUDA build" in result.detail


def test_update_managed_vllm_recreates_venv_at_final_path_after_staging(tmp_path):
    target = tmp_path / "vllm-env"
    target.mkdir()
    (target / "old").write_text("old", encoding="utf-8")

    installed_at = []
    installed_versions = []

    def installer(_support, **kwargs):
        destination = kwargs["venv_dir"]
        installed_at.append(destination)
        installed_versions.append(kwargs.get("version"))
        executable = vllm_executable(destination)
        executable.parent.mkdir(parents=True)
        executable.touch()
        return True

    result = update_managed_vllm(
        SUPPORT, target, installer=installer, version="1.0",
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="vllm 1.0", stderr=""),
        token_factory=lambda: "test",
    )

    assert result.success
    assert result.version == "vllm 1.0"
    assert vllm_executable(target).is_file()
    assert not (target / "old").exists()
    assert not (tmp_path / ".vllm-env-backup-test").exists()
    assert installed_at == [tmp_path / ".vllm-env-update-test", target]
    assert installed_versions == ["1.0", "1.0"]


def test_update_managed_vllm_preserves_target_when_staging_fails(tmp_path):
    target = tmp_path / "vllm-env"
    target.mkdir()
    marker = target / "old"
    marker.touch()

    result = update_managed_vllm(
        SUPPORT, target, installer=lambda *args, **kwargs: False,
        token_factory=lambda: "test",
    )

    assert not result.success
    assert marker.exists()


def test_update_managed_vllm_reports_cancellation_and_preserves_target(tmp_path):
    target = tmp_path / "vllm-env"
    target.mkdir()
    marker = target / "old"
    marker.touch()
    control = RuntimeUpdateControl()

    def installer(*args, **kwargs):
        control.cancel()
        return False

    result = update_managed_vllm(
        SUPPORT, target, installer=installer, control=control,
        token_factory=lambda: "test",
    )
    assert not result.success
    assert "cancelled" in result.detail
    assert marker.exists()


def test_update_managed_vllm_stops_before_validation_when_cancelled(tmp_path):
    target = tmp_path / "vllm-env"
    target.mkdir()
    marker = target / "old"
    marker.touch()
    control = RuntimeUpdateControl()

    def installer(_support, **kwargs):
        executable = vllm_executable(kwargs["venv_dir"])
        executable.parent.mkdir(parents=True)
        executable.touch()
        control.cancel()
        return True

    result = update_managed_vllm(
        SUPPORT, target, installer=installer, control=control,
        token_factory=lambda: "test",
    )
    assert not result.success and "cancelled" in result.detail
    assert marker.exists()


def test_update_managed_vllm_reports_cancellation_during_validation(tmp_path):
    target = tmp_path / "vllm-env"
    target.mkdir()
    marker = target / "old"
    marker.touch()

    class Control(RuntimeUpdateControl):
        def run(self, command, **_kwargs):
            self.cancel()
            return subprocess.CompletedProcess(command, -1, "", "update cancelled")

    def installer(_support, **kwargs):
        executable = vllm_executable(kwargs["venv_dir"])
        executable.parent.mkdir(parents=True)
        executable.touch()
        return True

    result = update_managed_vllm(
        SUPPORT, target, installer=installer, control=Control(),
        token_factory=lambda: "test",
    )
    assert not result.success and "cancelled" in result.detail
    assert marker.exists()


def test_update_managed_vllm_rolls_back_failed_final_install(tmp_path):
    target = tmp_path / "vllm-env"
    target.mkdir()
    marker = target / "old"
    marker.touch()
    installs = []

    def installer(_support, **kwargs):
        installs.append(kwargs["venv_dir"])
        if len(installs) == 2:
            return False
        executable = vllm_executable(kwargs["venv_dir"])
        executable.parent.mkdir(parents=True)
        executable.touch()
        return True

    result = update_managed_vllm(
        SUPPORT, target, installer=installer,
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="vllm 1.0", stderr=""),
        token_factory=lambda: "test",
    )

    assert not result.success
    assert "prior environment was preserved" in result.detail
    assert marker.exists()
    assert installs == [tmp_path / ".vllm-env-update-test", target]


def test_update_managed_vllm_reports_retained_backup_after_success(tmp_path):
    target = tmp_path / "vllm-env"
    target.mkdir()

    def installer(_support, **kwargs):
        executable = vllm_executable(kwargs["venv_dir"])
        executable.parent.mkdir(parents=True)
        executable.touch()
        return True

    backup = tmp_path / ".vllm-env-backup-test"

    def remove(path):
        if Path(path) == backup:
            raise OSError("busy")
        __import__("shutil").rmtree(path)

    result = update_managed_vllm(
        SUPPORT, target, installer=installer,
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="vllm 1.0", stderr=""),
        remove=remove,
        token_factory=lambda: "test",
    )

    assert result.success
    assert "backup remains" in result.detail
    assert vllm_executable(target).is_file()
    assert backup.exists()


def test_update_managed_vllm_rejects_unmanaged_or_unsupported_target(tmp_path):
    missing = update_managed_vllm(SUPPORT, tmp_path / "missing")
    unsupported = update_managed_vllm(
        VllmSupport("unsupported", None, "unsupported here"), tmp_path,
    )
    assert "does not exist" in missing.detail
    assert unsupported.detail == "unsupported here"


def test_detect_nvidia_compute_capability_reads_first_gpu():
    result = detect_nvidia_compute_capability(
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="8.9\n8.9\n"),
    )
    assert result == "8.9"


def test_llamacpp_cmake_flags_match_backend():
    assert llamacpp_cmake_flags("cuda", nvcc="/cuda/nvcc", compute_capability="8.9") == [
        "-DGGML_CUDA=ON", "-DCMAKE_CUDA_COMPILER=/cuda/nvcc",
        "-DCMAKE_CUDA_ARCHITECTURES=89",
    ]
    assert llamacpp_cmake_flags("rocm") == ["-DGGML_HIP=ON"]
    assert llamacpp_cmake_flags("xpu") == [
        "-DGGML_SYCL=ON", "-DCMAKE_C_COMPILER=icx", "-DCMAKE_CXX_COMPILER=icpx",
    ]
    assert llamacpp_cmake_flags("cpu") == []


@pytest.mark.parametrize(("memory_gib", "expected"), [
    (16, 1), (30, 1), (31, 4), (60, 4), (61, 8), (128, 8),
])
def test_llamacpp_sycl_build_scales_jobs_with_installed_memory(memory_gib, expected):
    memory = memory_gib * 1024 ** 3
    assert llamacpp_build_job_count("xpu", total_memory_bytes=memory) == expected
    assert llamacpp_build_parallel_args(
        "xpu", total_memory_bytes=memory,
    ) == ["--parallel", str(expected)]


def test_non_sycl_builds_retain_unrestricted_parallelism():
    assert llamacpp_build_job_count("cuda", total_memory_bytes=128 * 1024 ** 3) is None
    assert llamacpp_build_parallel_args("cuda") == ["-j"]


def test_homebrew_llamacpp_prefix_rejects_missing_formula():
    result = homebrew_llamacpp_prefix(
        run=lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout=""),
    )
    assert result is None


def test_update_homebrew_llamacpp_upgrades_and_validates_all_tools(tmp_path):
    prefix = tmp_path / "Cellar" / "llama.cpp" / "1"
    for name in ("llama-server", "llama-bench", "llama-batched-bench"):
        tool = prefix / "bin" / name
        tool.parent.mkdir(parents=True, exist_ok=True)
        tool.touch()
    commands = []

    def run(command, **kwargs):
        commands.append((command, kwargs))
        if command == ["brew", "--prefix", "llama.cpp"]:
            return SimpleNamespace(returncode=0, stdout=str(prefix), stderr="")
        if "--version" in command:
            return SimpleNamespace(returncode=0, stdout="version: 7001", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    result = update_homebrew_llamacpp(prefix / "bin" / "llama-server", run=run)

    assert result.success and result.version == "version: 7001"
    assert [entry[0] for entry in commands[1:3]] == [
        ["brew", "update"], ["brew", "upgrade", "llama.cpp"],
    ]
    assert commands[1][1]["env"]["NONINTERACTIVE"] == "1"


def test_update_homebrew_llamacpp_rejects_unrelated_system_binary(tmp_path):
    prefix = tmp_path / "homebrew" / "llama.cpp"
    result = update_homebrew_llamacpp(
        tmp_path / "usr" / "bin" / "llama-server",
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=str(prefix), stderr=""),
    )
    assert not result.success
    assert "not owned by Homebrew" in result.detail


def test_detect_nvidia_max_cuda_version_reads_driver_header():
    result = detect_nvidia_max_cuda_version(
        run=lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="NVIDIA-SMI 580.1 CUDA Version: 13.0",
        ),
    )
    assert result == "13.0"


def test_select_windows_assets_prefers_compatible_cuda_pair():
    assets = [
        {"name": "llama-b1-bin-win-cuda-12.4-x64.zip"},
        {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip"},
        {"name": "llama-b1-bin-win-vulkan-x64.zip"},
    ]
    selected = select_windows_llamacpp_assets({"assets": assets}, "12.4")
    assert [asset["name"] for asset in selected] == [
        "llama-b1-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
    ]


def test_select_windows_assets_can_force_vulkan_with_cuda_available():
    assets = [
        {"name": "llama-b1-bin-win-cuda-12.4-x64.zip"},
        {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip"},
        {"name": "llama-b1-bin-win-vulkan-x64.zip"},
    ]
    selected = select_windows_llamacpp_assets(
        {"assets": assets}, "12.4", vulkan=True,
    )
    assert [asset["name"] for asset in selected] == [
        "llama-b1-bin-win-vulkan-x64.zip",
    ]


def test_windows_release_selection_rejects_sycl_vulkan_conflict():
    with pytest.raises(ValueError, match="mutually exclusive"):
        select_windows_llamacpp_assets({"assets": []}, None, intel_xpu=True, vulkan=True)


def test_select_windows_assets_uses_sycl_exclusively_for_intel_xpu():
    assets = [
        {"name": "llama-b1-bin-win-sycl-x64.zip"},
        {"name": "llama-b1-bin-win-vulkan-x64.zip"},
    ]
    selected = select_windows_llamacpp_assets(
        {"assets": assets}, None, intel_xpu=True,
    )
    assert [asset["name"] for asset in selected] == ["llama-b1-bin-win-sycl-x64.zip"]
    assert select_windows_llamacpp_assets(
        {"assets": assets[1:]}, None, intel_xpu=True,
    ) == []


def test_select_macos_asset_matches_machine_architecture():
    assets = [
        {"name": "llama-b10362-bin-macos-arm64.tar.gz"},
        {"name": "llama-b10362-bin-macos-x64.tar.gz"},
    ]
    release = {"assets": assets}
    assert select_macos_llamacpp_asset(release, "arm64") == assets[0]
    assert select_macos_llamacpp_asset(release, "x86_64") == assets[1]
    assert select_macos_llamacpp_asset(release, "ppc64") is None


def test_update_macos_llamacpp_installs_and_validates_managed_release(tmp_path):
    target = tmp_path / "llama.cpp"
    asset = {
        "name": "llama-b10362-bin-macos-arm64.tar.gz",
        "browser_download_url": "https://x/release.tar.gz", "size": 10,
    }

    def downloader(_url, destination, **_kwargs):
        destination.touch()
        return destination

    def extractor(_archive, destination):
        for name in ("llama-server", "llama-bench", "llama-batched-bench"):
            tool = destination / "bin" / name
            tool.parent.mkdir(parents=True, exist_ok=True)
            tool.touch()

    result = update_macos_llamacpp(
        target, "arm64", release_fetcher=lambda: {"assets": [asset]},
        downloader=downloader, extractor=extractor,
        run=lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout="version: 10362", stderr="",
        ), token_factory=lambda: "test",
    )

    assert result.success and result.version == "10362"
    assert (target / "bin" / "llama-server").is_file()


def test_update_windows_llamacpp_stages_validates_and_swaps(tmp_path):
    target = tmp_path / "llama.cpp"
    target.mkdir()
    (target / "old").touch()
    asset = {
        "name": "llama-b1-bin-win-vulkan-x64.zip", "browser_download_url": "https://x/a.zip",
        "size": 10,
    }

    def downloader(_url, destination, **_kwargs):
        destination.touch()
        return destination

    def extractor(_archive, destination):
        for name in ("llama-server", "llama-bench", "llama-batched-bench"):
            tool = destination / "bin" / f"{name}.exe"
            tool.parent.mkdir(parents=True, exist_ok=True)
            tool.touch()

    result = update_windows_llamacpp(
        target, None, release_fetcher=lambda: {"assets": [asset]},
        downloader=downloader, extractor=extractor,
        run=lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="version: 7002", stderr="",
        ), token_factory=lambda: "test",
    )

    assert result.success and result.version == "version: 7002"
    assert (target / "bin" / "llama-server.exe").is_file()
    assert not (target / "old").exists()
    assert not (tmp_path / ".llama.cpp-downloads-test").exists()


def test_update_windows_llamacpp_preserves_target_when_validation_fails(tmp_path):
    target = tmp_path / "llama.cpp"
    target.mkdir()
    marker = target / "old"
    marker.touch()
    asset = {"name": "llama-win-vulkan-x64.zip", "browser_download_url": "https://x/a", "size": 1}

    result = update_windows_llamacpp(
        target, None, release_fetcher=lambda: {"assets": [asset]},
        downloader=lambda _url, destination, **_kwargs: destination,
        extractor=lambda _archive, destination: destination.mkdir(exist_ok=True),
        token_factory=lambda: "test",
    )
    assert not result.success
    assert marker.exists()


def test_rebuild_managed_llamacpp_builds_all_tools_before_swap(tmp_path, monkeypatch):
    target = tmp_path / "llama.cpp"
    target.mkdir()
    (target / "old").touch()
    commands = []
    monkeypatch.setattr("scripts.setup.runtime_update.find_nvcc", lambda: "/cuda/nvcc")

    def run(command, **kwargs):
        commands.append(command)
        if command[:2] == ["git", "clone"]:
            staged = Path(command[-1])
            for name in ("llama-server", "llama-bench", "llama-batched-bench"):
                tool = staged / "build" / "bin" / name
                tool.parent.mkdir(parents=True, exist_ok=True)
                tool.touch()
        if "--version" in command:
            return SimpleNamespace(returncode=0, stdout="version: 7000", stderr="")
        if "--list-devices" in command:
            return SimpleNamespace(returncode=0, stdout="CUDA0: NVIDIA GPU", stderr="")
        if command[:1] == ["nvidia-smi"]:
            return SimpleNamespace(returncode=0, stdout="8.9\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    result = rebuild_managed_llamacpp(
        target, "cuda", run=run, os_name="posix", release_fetcher=lambda: SOURCE_RELEASE,
        token_factory=lambda: "test",
    )

    assert result.success
    configure = next(command for command in commands if command[:2] == ["cmake", "-B"])
    build = next(command for command in commands if command[:2] == ["cmake", "--build"])
    assert "-DBUILD_SHARED_LIBS=OFF" in configure
    assert "-DLLAMA_BUILD_NUMBER=10362" in configure
    assert "-DCMAKE_CUDA_ARCHITECTURES=89" in configure
    assert all(name in build for name in ("llama-server", "llama-bench", "llama-batched-bench"))
    assert not (target / "old").exists()


def test_vulkan_rebuild_enables_vulkan_backend():
    assert llamacpp_cmake_flags("vulkan") == ["-DGGML_VULKAN=ON"]


def test_rebuild_managed_llamacpp_preserves_cpu_runtime_when_cuda_build_has_no_cuda(tmp_path,
                                                                                   monkeypatch):
    target = tmp_path / "llama.cpp"
    target.mkdir()
    marker = target / "old"
    marker.touch()
    monkeypatch.setattr("scripts.setup.runtime_update.find_nvcc", lambda: "/cuda/nvcc")

    def run(command, **_kwargs):
        if command[:2] == ["git", "clone"]:
            staged = Path(command[-1])
            for name in ("llama-server", "llama-bench", "llama-batched-bench"):
                tool = staged / "build" / "bin" / name
                tool.parent.mkdir(parents=True, exist_ok=True)
                tool.touch()
        if command[:1] == ["nvidia-smi"]:
            return SimpleNamespace(returncode=0, stdout="8.9\n", stderr="")
        if "--version" in command:
            return SimpleNamespace(returncode=0, stdout="version: 7000", stderr="")
        if "--list-devices" in command:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    result = rebuild_managed_llamacpp(
        target, "cuda", run=run, os_name="posix", release_fetcher=lambda: SOURCE_RELEASE,
        token_factory=lambda: "test",
    )
    assert not result.success
    assert "exposes cpu" in result.detail
    assert marker.exists()


def test_rebuild_managed_llamacpp_preserves_checkout_on_build_failure(tmp_path):
    target = tmp_path / "llama.cpp"
    target.mkdir()
    marker = target / "old"
    marker.touch()

    result = rebuild_managed_llamacpp(
        target, "cpu",
        run=lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="failed"),
        release_fetcher=lambda: SOURCE_RELEASE,
        token_factory=lambda: "test",
    )

    assert not result.success
    assert marker.exists()


def test_rebuild_managed_llamacpp_rolls_back_when_final_path_validation_fails(tmp_path):
    target = tmp_path / "llama.cpp"
    target.mkdir()
    marker = target / "old"
    marker.touch()
    version_calls = 0

    def run(command, **kwargs):
        nonlocal version_calls
        if command[:2] == ["git", "clone"]:
            staged = Path(command[-1])
            for name in ("llama-server", "llama-bench", "llama-batched-bench"):
                tool = staged / "build" / "bin" / name
                tool.parent.mkdir(parents=True, exist_ok=True)
                tool.touch()
        if "--version" in command:
            version_calls += 1
            if version_calls == 2:
                return SimpleNamespace(returncode=127, stdout="", stderr="missing shared library")
            return SimpleNamespace(returncode=0, stdout="version: 7000", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    result = rebuild_managed_llamacpp(
        target, "cpu", run=run, os_name="posix", release_fetcher=lambda: SOURCE_RELEASE,
        token_factory=lambda: "test",
    )

    assert not result.success
    assert "prior checkout was preserved" in result.detail
    assert marker.exists()
    assert not (target / "build" / "bin" / "llama-server").exists()


def test_windows_source_fallback_builds_and_validates_executables(tmp_path):
    target = tmp_path / 'runtime'
    target.mkdir()
    commands = []
    def run(command, **kwargs):
        commands.append(command)
        if command[:2] == ['git', 'clone']:
            root = Path(command[-1])
            root.mkdir()
            for name in ('llama-server', 'llama-bench', 'llama-batched-bench'):
                (root / f'{name}.exe').touch()
        output = 'version: 0.4.0 (build 10809, commit 5266f24)' if '--version' in command else ''
        return SimpleNamespace(returncode=0, stdout=output, stderr='')
    result = rebuild_managed_llamacpp(target, 'cpu', run=run, os_name='nt',
                                      release_fetcher=lambda: {'tag_name':'b10809'}, log=lambda _:None)
    assert result.success
    assert result.version == '10809'
    assert (target/'llama-server.exe').exists()
    assert any('-DLLAMA_BUILD_NUMBER=10809' in command for command in commands)


def test_metal_source_build_explicitly_enables_metal():
    assert llamacpp_cmake_flags('metal') == ['-DGGML_METAL=ON']


@pytest.mark.parametrize("requested", [None, "0.28.0"])
def test_dgx_update_pins_selected_release_for_both_installs(tmp_path, monkeypatch, requested):
    import scripts.setup.runtime_update as module

    target = tmp_path / "vllm-env"
    target.mkdir()
    selected = requested or "0.29.0"
    def versions():
        assert requested is None
        return ["0.29.0", "0.28.0"]
    monkeypatch.setattr(module, "fetch_vllm_versions", versions)
    calls = []
    def installer(support, **kwargs):
        calls.append(kwargs["version"])
        executable = vllm_executable(kwargs["venv_dir"])
        executable.parent.mkdir(parents=True)
        executable.touch()
        return True
    result = update_managed_vllm(
        VllmSupport("experimental", "cu130_wheel", "DGX"), target,
        version=requested, installer=installer,
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=f"vllm {selected}", stderr=""),
    )
    assert result.success
    assert calls == [selected, selected]
    assert result.version == f"vllm {selected}"


@pytest.mark.parametrize("failure", ["empty", "network"])
def test_dgx_release_lookup_failure_preserves_installation(tmp_path, monkeypatch, failure):
    import scripts.setup.runtime_update as module

    target = tmp_path / "vllm-env"
    target.mkdir()
    marker = target / "existing"
    marker.write_text("original")
    def versions():
        if failure == "network":
            raise OSError("release lookup unavailable")
        return []
    monkeypatch.setattr(module, "fetch_vllm_versions", versions)
    def installer(*args, **kwargs):
        pytest.fail("Must not install the old pin after release lookup fails")
    result = update_managed_vllm(
        VllmSupport("experimental", "cu130_wheel", "DGX"), target, installer=installer,
    )
    assert not result.success
    assert marker.read_text() == "original"


def test_windows_arm_update_uses_native_cuda_and_vulkan_only(monkeypatch):
    monkeypatch.setattr("platform.machine", lambda: "ARM64")
    assets = [{"name": name} for arch in ("x64", "arm64") for name in (
        f"llama-b1-bin-win-cuda-13.5-{arch}.zip",
        f"cudart-llama-bin-win-cuda-13.5-{arch}.zip",
        f"llama-b1-bin-win-vulkan-{arch}.zip",
    )]
    release = {"assets": assets}
    assert select_windows_llamacpp_assets(release, "13.5") == assets[3:5]
    assert select_windows_llamacpp_assets(release, "13.4") == assets[5:]
    assert select_windows_llamacpp_assets(release, "13.5", vulkan=True) == assets[5:]
    assert not select_windows_llamacpp_assets({"assets": assets[:3]}, "13.5")
    monkeypatch.setattr("platform.machine", lambda: "unknown")
    assert not select_windows_llamacpp_assets(release, "13.5")
