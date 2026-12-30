"""Fetch the pinned upstream source on a CPU host. Build outside Git."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import shutil
from qihc.experiment_runtime.storage import save, digest, worker_lock

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("QIHC_BASE", "/inspire/hdd/global_user/czxs25210022/why"))
REV = "585496274af5abb0849d0d47e135496b4688680b"
MQ = BASE / "deps" / ("MQLib-" + REV[:10])
URL = "https://github.com/MQLib/MQLib.git"
WIN = os.name == "nt"
EXT = "dll" if WIN else "so"
FILES = (
    [
        "problem/" + s
        for s in (
            "heuristic",
            "instance",
            "max_cut_instance",
            "max_cut_heuristic",
            "qubo_instance",
        )
    ]
    + [
        "heuristics/" + s
        for s in (
            "base_solution",
            "extended_solution",
            "maxcut/max_cut_solution",
            "maxcut/max_cut_simple_solution",
            "qubo/qubo_simple_solution",
            "maxcut/burer2002",
            "maxcut/duarte2005",
        )
    ]
    + ["util/random"]
)


def fingerprint():
    key = hashlib.sha256(REV.encode())
    for f in [*sorted(HERE.glob("*.cpp")), *sorted(HERE.glob("*.h")), Path(__file__)]:
        key.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return key.hexdigest()[:16]


BUILD = BASE / "native" / ("cut-" + fingerprint())
LIB = BUILD / ("scale." + EXT)


def get_sources():
    if not MQ.is_dir():
        MQ.mkdir(parents=True)
        subprocess.run(["git", "init", "--quiet", str(MQ)], check=True)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(MQ), *args], text=True).strip()

    if subprocess.call(
        ["git", "-C", str(MQ), "cat-file", "-e", REV + "^{commit}"],
        stderr=subprocess.DEVNULL,
    ):
        if git("status", "--porcelain"):
            raise RuntimeError("unrecognized destination")
        git("fetch", "--no-tags", "--depth", "1", URL, REV)
        git("checkout", "--detach", REV)
    if git("rev-parse", "HEAD") != REV or git("status", "--porcelain"):
        raise RuntimeError("unexpected MQLib checkout")


def compile_library(source=HERE / "native.cpp", folder=BUILD, library=LIB, tag=None):
    """Both MQLib and the other native heuristics use the same compiler flags."""
    get_sources()
    files = [str(source)] + [str(MQ / "src" / (s + ".cpp")) for s in FILES]
    if WIN:
        # The unmodified MQLib source includes the POSIX clock header.
        (folder / "sys").mkdir(exist_ok=True)
        shutil.copyfile(HERE / "wall.h", folder / "sys" / "time.h")
        if os.environ.get("VCToolsInstallDir") and shutil.which("cl"):
            setup = ""
        else:
            base = (
                Path(os.environ["ProgramFiles(x86)"])
                / "Microsoft Visual Studio"
                / "Installer"
            )
            vs = subprocess.check_output(
                [
                    str(base / "vswhere.exe"),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
            ).strip()
            call = Path(vs) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if not call.is_file():
                raise RuntimeError("Use VS x64 Developer prompt.")
            setup = 'call "' + str(call) + '" >nul || exit /b 1\n'
        args = [
            "cl",
            "/nologo",
            "/O2",
            "/MD",
            "/EHsc",
            "/arch:AVX2",
            "/std:c++17",
            "/LD",
            "/D_CRT_SECURE_NO_WARNINGS",
            "/D_USE_MATH_DEFINES",
            "/I" + str(folder),
            "/I" + str(MQ / "include"),
            "/FI" + str(HERE / "msvc.h"),
            *files,
            "/Fe:" + library.name,
        ]
        script = folder / "native_build.cmd"
        script.write_text(
            "@echo off\n" + setup + subprocess.list2cmdline(args) + "\n",
            encoding="ascii",
        )
        subprocess.run(["cmd.exe", "/d", "/c", str(script)], cwd=folder, check=True)
    else:
        args = [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O3",
            "-mavx2",
            "-shared",
            "-fPIC",
            "-I" + str(MQ / "include"),
            *files,
            "-o",
            str(library),
        ]
        subprocess.run(args, cwd=folder, check=True)
    save(
        folder / "built.json",
        dict(
            binary=digest(library),
            source=tag or fingerprint(),
            mqlib=REV,
            args=args,
            python=sys.version,
        ),
    )


if __name__ == "__main__":
    with worker_lock(BUILD.parent / "compile.lock"):
        BUILD.mkdir(exist_ok=True)
        if not (BUILD / "built.json").exists():
            compile_library()
        print(LIB, digest(LIB))
