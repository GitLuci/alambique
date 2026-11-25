"""`alambique doctor`: hardware detection and training profile selection.

Profiles (all assume 4-bit QLoRA):

    cuda-12gb   NVIDIA GPU >= 12 GB VRAM        -> trains up to 8B
    rocm-12gb   AMD GPU >= 12 GB VRAM + ROCm    -> trains up to 8B
    cuda-6gb    NVIDIA GPU >= 6 GB VRAM         -> trains up to ~4B (class B on GPU)
    cpu-12gb    no GPU, >= 12 GB RAM            -> trains up to ~4B (overnight)

The cuda-6gb profile comes from real hardware (a 6 GB RTX 3060 Laptop): a 3B model
in NF4 uses ~3-4 GB with gradient checkpointing, so it fits and trains in hours
what a CPU would take days to do.

The doctor fails early with a diagnosis instead of letting training break half
way. Detection goes through injectable probes so it can be tested without the
matching hardware.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from importlib import metadata

from alambique import paths

# "12 GB" cards report ~12288 MB, but some variants reserve memory for the
# system; the margin avoids rejecting hardware that works in practice.
MIN_VRAM_MB = 11_000
MIN_VRAM_6GB_MB = 5_500
MIN_RAM_MB = 11_000

# What `pip install alambique[train]` brings. unsloth is an optional extra (CUDA).
TRAIN_PACKAGES = ("torch", "transformers", "peft", "trl", "datasets", "bitsandbytes")
OPTIONAL_PACKAGES = ("unsloth",)

PROFILES = ("cuda-12gb", "rocm-12gb", "cuda-6gb", "cpu-12gb")


@dataclass
class GPU:
    vendor: str  # "nvidia" | "amd"
    name: str
    vram_mb: int


@dataclass
class HardwareReport:
    gpus: list[GPU] = field(default_factory=list)
    ram_mb: int = 0
    disk_free_gb: float = 0.0
    rocm_available: bool = False
    python: str = ""
    platform: str = ""
    packages: dict[str, str | None] = field(default_factory=dict)


@dataclass
class Diagnosis:
    profile: str | None
    max_model: str | None  # "8B" | "~4B"
    backend: str | None
    reasons: list[str] = field(default_factory=list)
    missing_packages: list[str] = field(default_factory=list)


def parse_nvidia_smi(output: str) -> list[GPU]:
    """Parse `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`."""
    gpus = []
    for line in output.splitlines():
        if "," not in line:
            continue
        name, _, mem = line.rpartition(",")
        try:
            gpus.append(GPU(vendor="nvidia", name=name.strip(), vram_mb=int(mem.strip())))
        except ValueError:
            continue
    return gpus


def _probe_nvidia() -> list[GPU]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return []
    return parse_nvidia_smi(out.stdout) if out.returncode == 0 else []


def _probe_rocm() -> bool:
    """Is ROCm installed? (Training on AMD requires Linux + ROCm >= 6.0.)"""
    return shutil.which("rocm-smi") is not None or shutil.which("rocminfo") is not None


def _ram_mb() -> int:
    if sys.platform == "win32":
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(stat)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return int(stat.ullTotalPhys // 2**20)
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2**20)
    except (ValueError, OSError, AttributeError):
        return 0


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in TRAIN_PACKAGES + OPTIONAL_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def collect() -> HardwareReport:
    """Probe the real machine. For tests, build the HardwareReport by hand."""
    return HardwareReport(
        gpus=_probe_nvidia(),  # AMD is covered by rocm_available; a dedicated probe is future work
        ram_mb=_ram_mb(),
        disk_free_gb=shutil.disk_usage(paths.alambique_home()).free / 2**30,
        rocm_available=_probe_rocm(),
        python=platform.python_version(),
        platform=sys.platform,
        packages=_package_versions(),
    )


def diagnose(report: HardwareReport) -> Diagnosis:
    reasons: list[str] = []
    missing = [p for p in TRAIN_PACKAGES if report.packages.get(p) is None]

    nvidia = [g for g in report.gpus if g.vendor == "nvidia"]
    for gpu in nvidia:
        if gpu.vram_mb >= MIN_VRAM_MB:
            backend = "unsloth (CUDA)" if report.packages.get("unsloth") else "trl+peft (CUDA)"
            return Diagnosis("cuda-12gb", "8B", backend, reasons, missing)
        reasons.append(
            f"GPU {gpu.name} has {gpu.vram_mb} MB; the cuda-12gb profile requires "
            f">= {MIN_VRAM_MB} MB"
        )
    for gpu in nvidia:
        if gpu.vram_mb >= MIN_VRAM_6GB_MB:
            reasons.append(
                "cuda-6gb profile: class B only (<= 4B), but orders of magnitude faster than CPU"
            )
            return Diagnosis("cuda-6gb", "~4B", "trl+peft (CUDA)", reasons, missing)

    amd = [g for g in report.gpus if g.vendor == "amd"]
    if amd and report.rocm_available:
        gpu = max(amd, key=lambda g: g.vram_mb)
        if gpu.vram_mb >= MIN_VRAM_MB:
            return Diagnosis("rocm-12gb", "8B", "trl+peft (ROCm)", reasons, missing)
        reasons.append(
            f"GPU {gpu.name} has {gpu.vram_mb} MB; the rocm-12gb profile requires "
            f">= {MIN_VRAM_MB} MB"
        )
    elif amd:
        reasons.append("AMD GPU detected but no ROCm: training on AMD requires Linux + ROCm >= 6.0")

    if report.ram_mb >= MIN_RAM_MB:
        reasons.append("no usable GPU: the CPU profile trains up to ~4B, taking hours (overnight)")
        return Diagnosis("cpu-12gb", "~4B", "trl+peft (CPU)", reasons, missing)

    reasons.append(f"{report.ram_mb} MB of RAM is not enough; the project minimum is 12 GB")
    return Diagnosis(None, None, None, reasons, missing)
