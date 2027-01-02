"""Read MyA1 live-view diagnostics from one explicitly selected ADB device.

Run from the repository root. No camera commands, screen captures or log clearing.
The CSV contains 300-decoded-frame windows, not sensor-to-display latency.
"""
import argparse
import csv
import re
import subprocess
from pathlib import Path

WINDOW = re.compile(
    r"300 帧平均 · PTP ([\d.]+) ms · 等待解码 ([\d.]+) ms · JPEG ([\d.]+) ms · "
    r"([\d.]+) KiB · JPEG P50/P95 ([\d.]+)/([\d.]+) ms · 解码输入 ([\d.]+) fps · "
    r"最大收帧间隔 ([\d.]+) ms · 累计替换 (\d+) 帧 · 跳过重复 (\d+) 帧")
COLUMNS = ["tablet_time", "pid", "tid", "ptp_ms", "queue_ms", "jpeg_ms", "jpeg_kib",
           "jpeg_p50_ms", "jpeg_p95_ms", "input_fps", "max_gap_ms", "replaced_total",
           "duplicates_total"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, help="ADB serial or ip:port")
    parser.add_argument("--adb", default=".toolchains/android-sdk/platform-tools/adb.exe")
    parser.add_argument("--package", default="com.mya1.transfer.npu")
    parser.add_argument("--output", type=Path, default=Path("app/build/liveview"))
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    adb = [args.adb, "-s", args.device]
    pid = subprocess.check_output(adb + ["shell", "pidof", args.package], text=True).strip()
    if not pid.isdigit():
        raise SystemExit("Start one MyA1 instance on the selected tablet first.")
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / f"liveview-{pid}.csv"
    seen = set()
    if dest.exists():
        with dest.open(encoding="utf-8-sig", newline="") as f:
            seen.update(tuple(row[:3]) for row in csv.reader(f))
    cmd = adb + ["logcat", "-v", "threadtime", "--pid=" + pid]
    if not args.follow:
        cmd.append("-d")
    cmd.extend(["-s", "MyA1:I"])
    with dest.open("a", encoding="utf-8-sig", newline="") as f, subprocess.Popen(
            cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace") as proc:
        writer = csv.writer(f)
        if not seen:
            writer.writerow(COLUMNS)
        try:
            for line in proc.stdout:
                if "[liveview]" not in line:
                    continue
                match = WINDOW.search(line)
                if not match:
                    continue
                day, time, process, thread = line.split()[:4]
                key = (day + " " + time, process, thread)
                if key in seen:
                    continue
                seen.add(key)
                writer.writerow((*key, *match.groups()))
                f.flush()
                print(time, "PTP", match[1], "JPEG", match[3], "P95", match[6],
                      "fps", match[7], "max gap", match[8], flush=True)
        except KeyboardInterrupt:
            proc.terminate()
        else:
            if proc.wait():
                raise SystemExit("ADB logcat failed; verify the selected device.")
    print(dest)


if __name__ == "__main__":
    main()
