from __future__ import annotations

import subprocess
import sysconfig
from pathlib import Path

import pybind11


def main() -> None:
    here = Path(__file__).resolve().parent
    src = here / "intraday_factors_cpp.cpp"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = here / f"_intraday_factors_cpp{ext_suffix}"

    py_inc = sysconfig.get_path("include")
    pb_inc = pybind11.get_include()

    cmd = [
        "clang++",
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-undefined",
        "dynamic_lookup",
        f"-I{py_inc}",
        f"-I{pb_inc}",
        str(src),
        "-o",
        str(out),
    ]
    print("Compiling:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Built extension: {out}")


if __name__ == "__main__":
    main()
