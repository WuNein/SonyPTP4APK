"""Build optional arm64 libjpeg-turbo for the NPU debug APK (CMake 3.31, Ninja)."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile

root = Path(__file__).resolve().parents[1]
work = root / ".npu" / "jpeg"
source = work / "libjpeg-turbo-3.2.2"
build = work / "build"
if len(sys.argv) != 2:
    raise SystemExit("Usage: python tools/build_jpeg.py path/to/libjpeg-turbo-3.2.2.tar.gz")
archive = Path(sys.argv[1])
digest = "4472c52069c5e42ceb073ecf56cfb88c832227c7e04a6d2b53fe32cd47c7e4d9"
if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
    raise SystemExit("Expected libjpeg-turbo-3.2.2.tar.gz release archive")
with tarfile.open(archive) as tar:
    tar.extractall(work, filter="data")
ndk = Path(os.environ["ANDROID_HOME"]) / "ndk/27.3.13750724"
subprocess.run([
    "cmake", "-G", "Ninja", "-S", source, "-B", build,
    f"-DCMAKE_TOOLCHAIN_FILE={ndk}/build/cmake/android.toolchain.cmake",
    "-DANDROID_ABI=arm64-v8a", "-DANDROID_PLATFORM=android-31",
    "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
    "-DENABLE_SHARED=OFF", "-DENABLE_STATIC=ON", "-DWITH_SIMD=ON",
    "-DWITH_TOOLS=OFF", "-DWITH_TURBOJPEG=OFF",
], check=True)
subprocess.run(["cmake","--build",build,"--clean-first","--target","jpeg-static"], check=True)
