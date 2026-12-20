from __future__ import annotations

import os
import sys
import tempfile
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _compiler_supports_flag(compiler, flag: str, extra_link: list[str] | None = None) -> bool:
    if sys.platform == "darwin":
        return False
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "probe.cpp")
        with open(src, "w", encoding="utf-8") as f:
            f.write("int main() { return 0; }\n")
        try:
            objs = compiler.compile([src], output_dir=td, extra_postargs=["-fPIC", flag])
            if extra_link:
                so = os.path.join(td, "probe.so")
                compiler.link_shared_object(objs, so, extra_postargs=extra_link)
            return True
        except Exception:
            return False


class _PybindInclude:
    def __str__(self) -> str:
        import pybind11
        return pybind11.get_include()


class OptionalBuildExt(build_ext):
    def build_extensions(self) -> None:
        is_msvc = self.compiler.compiler_type == "msvc"
        use_openmp = (
            sys.platform.startswith("linux")
            and not is_msvc
            and os.environ.get("SEPTUM_DISABLE_OPENMP", "0") != "1"
        )
        omp_ok = use_openmp and _compiler_supports_flag(self.compiler, "-fopenmp", ["-fopenmp"])
        for ext in self.extensions:
            if is_msvc:
                ext.extra_compile_args = ["/O2", "/std:c++20"]
                ext.extra_link_args = []
            elif sys.platform == "darwin":
                ext.extra_compile_args = ["-O3", "-std=c++20", "-Wall", "-Wextra"]
                ext.extra_link_args = []
            else:
                ext.extra_compile_args = ["-O3", "-std=c++20", "-Wall", "-Wextra"]
                ext.extra_link_args = []
                if omp_ok:
                    ext.extra_compile_args.append("-fopenmp")
                    ext.extra_link_args.append("-fopenmp")
        super().build_extensions()

    def build_extension(self, ext: Extension) -> None:
        if os.environ.get("SEPTUM_PURE_PYTHON", "0") == "1":
            return
        try:
            super().build_extension(ext)
        except Exception as exc:
            if os.environ.get("SEPTUM_ALLOW_PURE_PYTHON", "0") != "1":
                raise RuntimeError(
                    f"Failed to compile SEPTUM C++20 extension ({exc}). "
                    "Install a C++20 compiler, or set SEPTUM_ALLOW_PURE_PYTHON=1 to opt into the slow Python/NumPy backend."
                ) from exc
            print(f"warning: skipping C++20 extension ({exc}) because SEPTUM_ALLOW_PURE_PYTHON=1", file=sys.stderr)


ext_modules = []
cpp_src = os.path.join("src", "septum", "_core.cpp")
if os.path.isfile(cpp_src):
    ext_modules.append(
        Extension(
            "septum._core",
            sources=[cpp_src],
            include_dirs=[_PybindInclude()],
            language="c++",
        )
    )

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt},
)
