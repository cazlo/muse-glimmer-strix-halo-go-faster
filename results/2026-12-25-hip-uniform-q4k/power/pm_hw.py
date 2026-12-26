#!/usr/bin/env python3
"""pm_hw.py FILE: once a second one tab-separated line (read only): epoch, power of the SoC (amdgpu hwmon power1_average, W),
GPU clock (MHz), memory clock and fabric clock (current DPM level, MHz), GPU temperature, CPU temperature (k10temp),
fan 1 speed and target (rpm), GPU busy (%), GTT in use (MiB), mean and max CPU clock (MHz), tuned profile, platform profile.
Stop it by PID."""
import glob, os, re, sys, time
def rd(p, d="0"):
    try: return open(p).read().strip()
    except OSError: return d
def hw(name):
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        if rd(h + "/name") == name: return h
    return "/nonexistent"
D = sorted(glob.glob("/sys/class/drm/card[0-9]/device"))[0]; G, C, E = hw("amdgpu"), hw("k10temp"), hw("cros_ec")
def level(f):
    m = re.search(r"(\d+)Mhz \*", rd(f"{D}/{f}", "")); return m[1] if m else "0"
cf = sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"))
out = open(sys.argv[1], "a", buffering=1)
if out.tell() == 0: out.write("epoch\tpower_W\tsclk\tmclk\tfclk\tgpu_C\tcpu_C\tfan_rpm\tfan_target\tbusy\tgtt_MiB\tcpu_MHz_mean\tcpu_MHz_max\ttuned\tplatform\n")
nxt = time.time()
while True:
    f = [int(rd(x)) // 1000 for x in cf] or [0]
    out.write("\t".join(str(v) for v in (round(time.time(), 2), round(int(rd(G + "/power1_average")) / 1e6, 2), int(rd(G + "/freq1_input")) // 1000000, level("pp_dpm_mclk"), level("pp_dpm_fclk"),
        int(rd(G + "/temp1_input")) // 1000, int(rd(C + "/temp1_input")) // 1000, rd(E + "/fan1_input"), rd(E + "/fan1_target"), rd(D + "/gpu_busy_percent"), int(rd(D + "/mem_info_gtt_used")) // 1048576,
        sum(f) // len(f), max(f), rd("/etc/tuned/active_profile", "?"), rd("/sys/firmware/acpi/platform_profile", "?"))) + "\n")
    nxt += 1; time.sleep(max(0.0, nxt - time.time()))
