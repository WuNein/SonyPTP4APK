$ErrorActionPreference = 'Stop'
$root = ".npu/planes"
$java = "$root/java/com/mya1/transfer/ui"
$lib = "$root/libs/arm64-v8a"
New-Item -ItemType Directory -Force $java,$lib | Out-Null
Copy-Item tools/jpegbench/PlaneTrial.java $java
$code = [IO.File]::ReadAllText("$PWD/app/src/npu/java/com/mya1/transfer/ui/LiveJpeg.java")
$code = $code.Replace("private int warmup;", "private int warmup; private final PlaneTrial planes=new PlaneTrial();").Replace("int size=opts.inSampleSize;", "planes.accept(jpeg); int size=opts.inSampleSize;")
if (!$code.Contains("planes.accept(jpeg)")) {throw "LiveJpeg hook missing"}
[IO.File]::WriteAllText("$PWD/$java/LiveJpeg.java",$code)
& "$env:ANDROID_HOME/ndk/27.3.13750724/toolchains/llvm/prebuilt/windows-x86_64/bin/clang.exe" --target=aarch64-linux-android26 -shared -O3 -fPIC -Wall -Werror "-Wl,-z,max-page-size=16384" -I.npu/jpeg/build -I.npu/jpeg/libjpeg-turbo-3.2.2/src tools/jpegbench/planes.c .npu/jpeg/build/libjpeg.a "-Wl,--exclude-libs,ALL" "-Wl,--no-undefined" -lm -o "$lib/libplanes.so"
if ($LASTEXITCODE) { throw "Native build failed" }
& ./gradlew.bat -Pnpu=true --offline -I tools/jpegbench/bench.gradle assembleDebug
if ($LASTEXITCODE) { throw "Gradle build failed" }
Copy-Item app/build/outputs/apk/debug/app-debug.apk "$root/bench.apk"
