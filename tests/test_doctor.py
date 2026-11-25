from alambique.train.doctor import (
    GPU,
    HardwareReport,
    diagnose,
    parse_nvidia_smi,
)

PACKAGES_OK = {
    "torch": "2.5.0",
    "transformers": "4.50.0",
    "peft": "0.14.0",
    "trl": "0.15.0",
    "datasets": "3.2.0",
    "bitsandbytes": "0.45.0",
    "unsloth": None,
}


def _report(**overrides):
    base = {
        "gpus": [],
        "ram_mb": 32 * 1024,
        "disk_free_gb": 200.0,
        "rocm_available": False,
        "python": "3.14.0",
        "platform": "win32",
        "packages": dict(PACKAGES_OK),
    }
    base.update(overrides)
    return HardwareReport(**base)


def test_parse_nvidia_smi_handles_names_with_commas():
    out = "NVIDIA GeForce RTX 4070, 12282\nTesla T4, 15360\n"
    gpus = parse_nvidia_smi(out)
    assert [(g.name, g.vram_mb) for g in gpus] == [
        ("NVIDIA GeForce RTX 4070", 12282),
        ("Tesla T4", 15360),
    ]
    assert all(g.vendor == "nvidia" for g in gpus)


def test_parse_nvidia_smi_ignores_garbage():
    assert parse_nvidia_smi("NVIDIA-SMI has failed\n") == []


def test_nvidia_12gb_gets_cuda_profile():
    d = diagnose(_report(gpus=[GPU("nvidia", "RTX 4070", 12282)]))
    assert d.profile == "cuda-12gb"
    assert d.max_model == "8B"
    assert "trl+peft" in d.backend  # unsloth is not installed in the fixture


def test_unsloth_preferred_when_installed():
    pkgs = dict(PACKAGES_OK, unsloth="2026.1")
    d = diagnose(_report(gpus=[GPU("nvidia", "RTX 4070", 12282)], packages=pkgs))
    assert "unsloth" in d.backend


def test_6gb_gpu_gets_cuda_6gb_profile():
    d = diagnose(_report(gpus=[GPU("nvidia", "RTX 3060 Laptop GPU", 6144)]))
    assert d.profile == "cuda-6gb"
    assert d.max_model == "~4B"
    assert any(
        "cuda-12gb profile requires" in r for r in d.reasons
    )  # explains why it is not the 12gb one


def test_tiny_gpu_falls_back_to_cpu_profile_with_reason():
    d = diagnose(_report(gpus=[GPU("nvidia", "GTX 1050", 4096)]))
    assert d.profile == "cpu-12gb"
    assert d.max_model == "~4B"
    assert any("GTX 1050" in r for r in d.reasons)


def test_amd_without_rocm_is_explained():
    d = diagnose(_report(gpus=[GPU("amd", "RX 7800 XT", 16384)], rocm_available=False))
    assert d.profile == "cpu-12gb"
    assert any("ROCm" in r for r in d.reasons)


def test_amd_with_rocm_gets_rocm_profile():
    d = diagnose(_report(gpus=[GPU("amd", "RX 7800 XT", 16384)], rocm_available=True))
    assert d.profile == "rocm-12gb"


def test_insufficient_ram_yields_no_profile():
    d = diagnose(_report(ram_mb=8 * 1024))
    assert d.profile is None
    assert any("12 GB" in r for r in d.reasons)


def test_missing_packages_are_listed():
    pkgs = dict(PACKAGES_OK, torch=None, trl=None)
    d = diagnose(_report(packages=pkgs))
    assert d.missing_packages == ["torch", "trl"]
