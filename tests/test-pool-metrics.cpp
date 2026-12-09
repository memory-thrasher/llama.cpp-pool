#include "testing.h"
#include "pool/pool-metrics.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

// WS-23 (design B3): the payload builder is pure and the sampler reads from a
// configurable proc_root, so both are testable without touching the real /proc.

static void test_build_payload(testing & t) {
    pool::metrics_snapshot snap;
    snap.cpu.util = 12.3;
    snap.cpu.load = {0.5, 0.4, 0.3};
    snap.cpu.temp_c = -1.0;    // unavailable -> null
    snap.cpu.power_w = -1.0;   // unavailable -> null
    snap.mem.used_mb = 65536;
    snap.mem.total_mb = 131072;
    snap.mem.swap_used_mb = 0;

    pool::metrics_disk d;
    d.label = "root"; d.mount = "/"; d.size_mb = 476000; d.used_mb = 120000; d.avail_mb = 330000; d.pct = 25.0;
    snap.disks.push_back(d);

    pool::metrics_io o;
    o.device = "nvme0n1"; o.r_mb_s = 12.3; o.w_mb_s = 45.6;
    snap.io.push_back(o);

    pool::metrics_gpu g;
    g.label = "gpu0"; g.util = 75.0; g.mem_used_mb = 24000; g.mem_total_mb = 24576;
    g.temp_c = 60.0; g.power_w = 280.0; g.clock_mhz = 1600.0;
    snap.gpus.push_back(g);

    pool::metrics_proc p;
    p.label = "router"; p.pid = 1234; p.cpu = 5.2; p.rss_mb = 1200; p.r_mb_s = 0.0; p.w_mb_s = 0.0;
    snap.procs.push_back(p);
    pool::metrics_proc pm;
    pm.label = "model Qwen3.8-27B-Q4_K_M"; pm.pid = 9999; pm.cpu = 80.0; pm.rss_mb = 30000;
    snap.procs.push_back(pm);

    const json j = pool::build_metrics_payload("9c56e123-ee75-40e2-8ea0-b61f303d7d21", snap);

    t.assert_equal("router_id", "9c56e123-ee75-40e2-8ea0-b61f303d7d21", j["router_id"].get<std::string>());
    t.assert_true("enabled", j["enabled"].get<bool>());
    t.assert_true("has updated_at", j.contains("updated_at"));
    t.assert_equal("cpu.util", 12.3, j["cpu"]["util"].get<double>());
    t.assert_equal("load size", 3, (int) j["cpu"]["load"].size());
    t.assert_true("temp_c null when -1", j["cpu"]["temp_c"].is_null());
    t.assert_true("power_w null when -1", j["cpu"]["power_w"].is_null());
    t.assert_equal("mem.used_mb", (int64_t) 65536, j["mem"]["used_mb"].get<int64_t>());
    t.assert_equal("disks[0].label", "root", j["disks"][0]["label"].get<std::string>());
    t.assert_equal("io[0].device", "nvme0n1", j["io"][0]["device"].get<std::string>());
    t.assert_equal("gpus[0].util", 75.0, j["gpus"][0]["util"].get<double>());
    t.assert_equal("gpus[0].temp_c (not -1)", 60.0, j["gpus"][0]["temp_c"].get<double>());
    t.assert_equal("procs size", 2, (int) j["procs"].size());
    t.assert_equal("procs[0].label", "router", j["procs"][0]["label"].get<std::string>());
    t.assert_equal("procs[1].label", "model Qwen3.8-27B-Q4_K_M", j["procs"][1]["label"].get<std::string>());
    // the payload must be compact (< 4 KB)
    t.assert_true("payload < 4 KB", j.dump().size() < 4096);
}

namespace {
std::string make_fake_proc() {
    const std::string root = std::filesystem::temp_directory_path().string() + "/fakeproc_" + std::to_string((int) std::time(nullptr)) + "_" + std::to_string((int) getpid());
    std::filesystem::create_directories(root + "/1");
    auto wf = [&](const std::string & path, const std::string & content) {
        std::ofstream f(root + path);
        f << content;
    };
    wf("/stat", "cpu  100 0 50 1000 100 0 0 0 0 0\ncpu0 50 0 25 500 50 0 0 0 0 0\n");
    wf("/loadavg", "0.50 0.42 0.37 1/345 12345\n");
    wf("/meminfo", "MemTotal:       131072 kB\nMemAvailable:    65536 kB\nSwapTotal:       128000 kB\nSwapFree:        128000 kB\n");
    // root ext4 (kept) + a network mount under /mnt (dropped)
    wf("/mounts", "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n/dev/nfs /mnt/share nfs rw 0 0\nproc /proc proc rw 0 0\n");
    // whole disk kept; partition + loop dropped
    wf("/diskstats",
       " 259   0 nvme0n1   1000 0 20000 100 2000 0 40000 200 0 300 500\n"
       " 259   1 nvme0n1p1  500 0 10000 50 1000 0 20000 100 0 150 250\n"
       "   7   0 loop0      10 0   100 5 20 0 40 10 0 20 30\n");
    // pid 1: comm "(fake)", utime=100 stime=50 (fields 14,15), VmRSS, io
    wf("/1/stat", "1 (fake) S 0 0 0 0 -1 4194304 100 0 0 0 100 50 0 0 20 0 1 0 50 1234567890 100 18446744073709551615 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n");
    wf("/1/status", "Name:\tfake\nVmRSS:\t  123456 kB\n");
    wf("/1/io", "rchar: 100\nsyscr: 10\nread_bytes: 1048576\nwrite_bytes: 524288\n");
    return root;
}
} // namespace

static void test_sample_fake_proc(testing & t) {
    const std::string root = make_fake_proc();
    pool::metrics_state st;
    pool::metrics_proc self;
    self.label = "router";
    self.pid = 1;
    std::vector<pool::metrics_proc> procs = {self};

    // two samples so the delta-based fields have a baseline (values are static, so
    // util/io read 0; this is a structure + parsing smoke test)
    (void) pool::sample_metrics(root, "/sys", "", procs, st);
    const pool::metrics_snapshot snap = pool::sample_metrics(root, "/sys", "", procs, st);

    // meminfo: used = (131072 - 65536) / 1024 = 64 MB
    t.assert_equal("mem.total_mb", (int64_t) 128, snap.mem.total_mb);
    t.assert_equal("mem.used_mb", (int64_t) 64, snap.mem.used_mb);
    // loadavg
    t.assert_equal("load size", 3, (int) snap.cpu.load.size());
    // disks: only the root ext4 mount (the nfs + proc mounts are dropped)
    t.assert_equal("one disk", 1, (int) snap.disks.size());
    t.assert_equal("disk label", "root", snap.disks[0].label);
    // io: nvme0n1 kept, nvme0n1p1 (partition) and loop0 dropped
    t.assert_equal("one io device", 1, (int) snap.io.size());
    t.assert_equal("io device", "nvme0n1", snap.io[0].device);
    // procs: the fake pid 1 is read
    t.assert_equal("one proc", 1, (int) snap.procs.size());
    t.assert_equal("proc label", "router", snap.procs[0].label);
    t.assert_equal("proc rss_mb (123456/1024)", (int64_t) 120, snap.procs[0].rss_mb);

    // cleanup the fake /proc
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
}

// GPU label dedup: nvidia-smi indices and drm card numbers are separate
// namespaces and both can yield "gpu1" on a mixed-vendor box. the coordinator
// allowlists ^gpu[0-9]+$ , so collisions must be renumbered to the next free
// gpuN (a suffixed name like "gpu1-2" is rejected and drops the whole payload).
static void test_gpu_label_dedup(testing & t) {
    const std::string tmp = std::filesystem::temp_directory_path().string() +
        "/fakegpu_" + std::to_string((int) std::time(nullptr)) + "_" + std::to_string((int) getpid());
    const std::string proc_root = make_fake_proc();

    // fake sysfs: one AMD card (drm card1, vendor 0x1002) -> label "gpu1"
    const std::string sysfs = tmp + "/sys";
    const std::string dev = sysfs + "/class/drm/card1/device";
    std::filesystem::create_directories(dev + "/hwmon/hwmon0");
    auto wf = [&](const std::string & path, const std::string & content) {
        std::ofstream f(path);
        f << content;
    };
    wf(dev + "/vendor", "0x1002\n");
    wf(dev + "/gpu_busy_percent", "55\n");
    wf(dev + "/mem_info_vram_used", "17179869184\n");   // 16 GiB
    wf(dev + "/mem_info_vram_total", "34359738368\n");  // 32 GiB
    wf(dev + "/hwmon/hwmon0/name", "amdgpu\n");
    wf(dev + "/hwmon/hwmon0/temp1_input", "65000\n");
    wf(dev + "/hwmon/hwmon0/freq1_input", "2400000000\n");
    wf(dev + "/hwmon/hwmon0/power1_average", "250000000\n");

    // fake nvidia-smi: indices 0 and 1 -> "gpu0" and "gpu1"; the latter collides
    const std::string smi = tmp + "/fake-nvidia-smi";
    wf(smi, "#!/bin/sh\necho '0, 50, 30, 10240, 24576, 60, 200, 1800'\necho '1, 60, 40, 12288, 24576, 61, 210, 1900'\n");
    std::filesystem::permissions(smi, std::filesystem::perms::owner_all);

    pool::metrics_state st;
    pool::metrics_proc self;
    self.label = "router";
    self.pid = 1;
    std::vector<pool::metrics_proc> procs = {self};

    const pool::metrics_snapshot snap = pool::sample_metrics(proc_root, sysfs, smi, procs, st);

    t.assert_equal("gpu count", 3, (int) snap.gpus.size());
    if (snap.gpus.size() != 3) {
        std::error_code ec;
        std::filesystem::remove_all(proc_root, ec);
        std::filesystem::remove_all(tmp, ec);
        return;
    }
    // nvidia gpu0/gpu1 keep their labels; the AMD card1 collision becomes gpu2
    t.assert_equal("first label", "gpu0", snap.gpus[0].label);
    t.assert_equal("second label", "gpu1", snap.gpus[1].label);
    t.assert_equal("renumbered label", "gpu2", snap.gpus[2].label);
    // the renumbered card's data survives the relabel
    t.assert_equal("gpu2 vram used mb", (int64_t) 16384, snap.gpus[2].mem_used_mb);
    t.assert_equal("gpu2 vram total mb", (int64_t) 32768, snap.gpus[2].mem_total_mb);
    t.assert_true("gpu2 temp ~65", snap.gpus[2].temp_c > 64.0 && snap.gpus[2].temp_c < 66.0);
    // every label matches the coordinator allowlist shape ^gpu[0-9]+$
    for (const auto & g : snap.gpus) {
        bool ok = g.label.size() > 3 && g.label.compare(0, 3, "gpu") == 0;
        for (size_t i = 3; i < g.label.size(); i++) {
            ok = ok && g.label[i] >= '0' && g.label[i] <= '9';
        }
        t.assert_true("label '" + g.label + "' matches ^gpu[0-9]+$", ok);
    }

    std::error_code ec;
    std::filesystem::remove_all(proc_root, ec);
    std::filesystem::remove_all(tmp, ec);
}

int main() {
    testing t(std::cout);
    t.verbose = true;

    t.test("build_metrics_payload: structure + nulls + size", test_build_payload);
    t.test("sample_metrics: fake /proc parsing + filters", test_sample_fake_proc);
    t.test("sample_metrics: gpu label dedup for mixed vendors", test_gpu_label_dedup);

    return t.summary();
}
