"""Build (once) and load pockettitan/csrc/moe_cpu.c with the system C compiler; no Python build deps.
Windows: MSVC (found with vswhere), /O2 /arch:AVX2 /openmp.  Linux: gcc/cc -O3 -march=native -fopenmp.
macOS: clang -O3 (-Xpreprocessor -fopenmp only if libomp is present; otherwise single-threaded)."""
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path

SRC = Path(__file__).parent / "csrc" / "moe_cpu.c"
OUT = Path(__file__).parent / "_build"


def _vcvars():
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if vswhere.exists():
        p = subprocess.run([str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
                           capture_output=True, text=True).stdout.strip()
        if p:
            v = Path(p) / "VC/Auxiliary/Build/vcvars64.bat"
            if v.exists():
                return v
    raise RuntimeError("MSVC not found (install Visual Studio Build Tools with the C++ workload)")


def lib_path(src=SRC, sysname=None):
    """The library's name carries a hash of the source: a new version never has to overwrite a library another
    process has loaded (Windows locks it), and an old build is never picked up by mistake."""
    tag = hashlib.sha256(src.read_bytes()).hexdigest()[:10]
    return OUT / (f"{src.stem}_{tag}.dll" if (sysname or platform.system()) == "Windows" else f"lib{src.stem}_{tag}.so")


def build(force=False, src=SRC):
    OUT.mkdir(exist_ok=True)
    sysname = platform.system()
    lib = lib_path(src, sysname)
    if lib.exists() and not force:
        return lib
    # built under a name of this process, then renamed: two processes may build at once, and an interrupted
    # build never leaves a truncated library under the final name
    tmp = OUT / f"tmp_{os.getpid()}"
    tmp.mkdir(exist_ok=True)
    part = tmp / lib.name
    if sysname == "Windows":
        bat = tmp / f"build_{src.stem}.bat"
        lines = [f'@call "{_vcvars()}" >nul', f'cl /nologo /O2 /arch:AVX2 /fp:precise /openmp /LD "{src}" /Fe:"{part}" /Fo:"{tmp}/"']
        bat.write_text("\r\n".join(lines) + "\r\n")
        r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True)
    else:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        flags = ["-O3", "-shared", "-fPIC"]
        if sysname == "Linux":
            flags += ["-march=native", "-fopenmp"]
        r = subprocess.run([cc, *flags, str(src), "-o", str(part), "-lm"], capture_output=True, text=True)
    try:
        if r.returncode != 0:
            raise RuntimeError("build failed:\n" + r.stdout + r.stderr)
        try:
            os.replace(part, lib)
        except PermissionError:  # another process built it and has it loaded: same source, same library
            if not lib.exists():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return lib


def load():
    d = ctypes.CDLL(str(build()))
    f = d.moe_cpu
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                  ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    return f


class CbArgs(ctypes.Structure):
    _fields_ = [("h", ctypes.c_void_p), ("inds", ctypes.c_void_p), ("tab_row", ctypes.c_void_p), ("sc", ctypes.c_void_p),
                ("A0", ctypes.c_int64), ("A1", ctypes.c_int64), ("gu_bytes", ctypes.c_int64),
                ("k", ctypes.c_int), ("D", ctypes.c_int), ("I", ctypes.c_int), ("nthreads", ctypes.c_int),
                ("y", ctypes.c_void_p), ("scratch", ctypes.c_void_p), ("uses", ctypes.c_int64), ("calls", ctypes.c_int64),
                ("G", ctypes.c_int)]


def callback_ptr():
    return ctypes.cast(ctypes.CDLL(str(build())).moe_cpu_cb, ctypes.c_void_p).value


def cuda_launch_host_func():
    """cudaLaunchHostFunc from the CUDA runtime PyTorch loaded (recorded as a host node under graph capture)."""
    import glob
    import torch
    lib = Path(torch.__file__).parent / "lib"
    names = glob.glob(str(lib / "cudart64_*.dll")) + glob.glob(str(lib / "libcudart.so*"))
    if not names:  # Linux wheels ship cudart in nvidia/cuda_runtime
        import nvidia.cuda_runtime as cr  # noqa
        names = glob.glob(str(Path(cr.__path__[0]) / "lib" / "libcudart.so*"))
    rt = ctypes.CDLL(names[0])
    f = rt.cudaLaunchHostFunc
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    return f
