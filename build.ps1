param(
    [Parameter(Position = 0)]
    [ValidateSet("build", "release", "test", "install", "clean", "logs")]
    [string]$Task = "build"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

# Automatically use local portable .toolchains if present; otherwise fall back to system env
$LocalJdk = Join-Path $Root ".toolchains\jdk-17"
$LocalSdk = Join-Path $Root ".toolchains\android-sdk"
$LocalGradle = Join-Path $Root ".toolchains\gradle-home"
if (Test-Path $LocalJdk) { $env:JAVA_HOME = $LocalJdk }
if (Test-Path $LocalSdk) {
    $env:ANDROID_HOME = $LocalSdk
    $env:ANDROID_SDK_ROOT = $LocalSdk
}
if (Test-Path $LocalGradle) { $env:GRADLE_USER_HOME = $LocalGradle }

$Adb = if ($env:ANDROID_HOME -and (Test-Path (Join-Path $env:ANDROID_HOME "platform-tools\adb.exe"))) {
    Join-Path $env:ANDROID_HOME "platform-tools\adb.exe"
} else {
    "adb"
}
$Gradlew = Join-Path $Root "gradlew.bat"

switch ($Task) {
    "build" {
        & $Gradlew assembleDebug
        $apk = Join-Path $Root "app\build\outputs\apk\debug\app-debug.apk"
        if (Test-Path $apk) {
            Write-Host "`nAPK ready: $apk" -ForegroundColor Green
        }
    }
    "release" {
        & $Gradlew assembleRelease -x lintVitalRelease
        $apk = Join-Path $Root "app\build\outputs\apk\release\app-release.apk"
        if (Test-Path $apk) {
            Write-Host "`nSigned Release APK ready: $apk" -ForegroundColor Green
        }
    }
    "test" {
        & $Gradlew testDebugUnitTest
    }
    "install" {
        & $Gradlew assembleDebug
        $apk = Join-Path $Root "app\build\outputs\apk\debug\app-debug.apk"
        & $Adb install -r $apk
        & $Adb shell am start -n com.mya1.transfer/.ui.MainActivity
    }
    "clean" {
        & $Gradlew clean
    }
    "logs" {
        & $Adb logcat -s MyA1:* AndroidRuntime:E
    }
}
