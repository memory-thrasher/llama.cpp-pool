#include "pool-metrics.h"

#include "common.h"
#include "log.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <sys/statvfs.h>
#include <thread>
#include <unistd.h>

#include <cctype>

namespace pool {

namespace {

// 5 s sampling interval (fixed, not user-tunable - design B7)
const int SAMPLE_INTERVAL_S = 5;
const int CONNECT_TIMEOUT_S = 5;
const int POST_TIMEOUT_S = 5;
// 1 s live-speed sampling: POST each sample to the coordinator and fold it into
// the persistent (parallelism, tok/s) histogram. short timeouts so a slow or
// down coordinator never stalls the 1 s cadence (samples are best-effort).
const int SPEED_SAMPLE_INTERVAL_S = 1;
const int SPEED_CONNECT_TIMEOUT_S = 1;
const int SPEED_POST_TIMEOUT_S = 2;
const int HIST_FLUSH_TICKS = 30; // persist the histogram every 30 s and on shutdown
const int NVIDIA_TIMEOUT_MS = 2000; // a hung nvidia-smi must not block the sample
const int PROTO_VERSION = 1;
const size_t MAX_GPUS = 8;
const size_t MAX_DISKS = 16;
const size_t MAX_PROCS = 32;

int64_t ncpu() {
    const long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int64_t) n : 1;
}

int64_t hz() {
    const long n = ::sysconf(_SC_CLK_TCK);
    return n > 0 ? (int64_t) n : 100;
}

// read a whole file; empty string on any failure (best-effort)
std::string read_file(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        return "";
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// first line of a file; empty on failure
std::string read_first_line(const std::string & path) {
    const std::string s = read_file(path);
    const size_t nl = s.find('\n');
    return nl == std::string::npos ? s : s.substr(0, nl);
}

std::string rfc3339_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm_utc{};
#ifdef _WIN32
    gmtime_s(&tm_utc, &t);
#else
    gmtime_r(&t, &tm_utc);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return buf;
}

// forward declaration (defined below, used by sample_cpu)
double read_cpu_temp_c(const std::string & sysfs_root);

// read the current read_bytes / write_bytes counters of a pid (for the delta)
int64_t read_bytes_now(const std::string & proc_root, int64_t pid) {
    const std::string s = read_file(proc_root + "/" + std::to_string(pid) + "/io");
    std::istringstream ss(s);
    std::string line;
    while (std::getline(ss, line)) {
        if (line.rfind("read_bytes:", 0) == 0) {
            std::istringstream ls(line.substr(11));
            int64_t v = 0;
            if (ls >> v) return v;
        }
    }
    return 0;
}

int64_t write_bytes_now(const std::string & proc_root, int64_t pid) {
    const std::string s = read_file(proc_root + "/" + std::to_string(pid) + "/io");
    std::istringstream ss(s);
    std::string line;
    while (std::getline(ss, line)) {
        if (line.rfind("write_bytes:", 0) == 0) {
            std::istringstream ls(line.substr(12));
            int64_t v = 0;
            if (ls >> v) return v;
        }
    }
    return 0;
}

// read an integer value named `key` from /proc/meminfo-style "Key: N unit" lines
int64_t read_meminfo_kb(const std::string & proc_root, const std::string & key) {
    const std::string s = read_file(proc_root + "/meminfo");
    std::istringstream ss(s);
    std::string line;
    while (std::getline(ss, line)) {
        if (line.rfind(key, 0) != 0) {
            continue;
        }
        std::istringstream ls(line.substr(key.size()));
        int64_t kb = 0;
        ls >> kb;
        return kb;
    }
    return -1;
}

//
// CPU: /proc/stat jiffies delta + /proc/loadavg + hwmon temp
//

bool sample_cpu(const std::string & proc_root, const std::string & sysfs_root, metrics_cpu & cpu, metrics_state & st) {
    // /proc/stat first line: cpu user nice system idle iowait irq softirq steal guest guest_nice
    const std::string first = read_first_line(proc_root + "/stat");
    double idle = 0.0, total = 0.0;
    {
        std::istringstream ss(first);
        std::string tag;
        double v;
        bool first_field = true;
        while (ss >> tag >> v) {
            if (first_field) {
                first_field = false;
                if (tag != "cpu") {
                    break;
                }
                continue;
            }
            total += v;
            if (tag == "user" || tag == "system" || tag == "idle" || tag == "iowait" ||
                tag == "irq" || tag == "softirq" || tag == "steal") {
                // all accounted
            }
            if (tag == "idle" || tag == "iowait") {
                idle += v;
            }
        }
    }
    if (total > 0) {
        if (st.cpu_init) {
            const double d_total = total - st.cpu_total;
            const double d_idle  = idle - st.cpu_idle;
            if (d_total > 0.0) {
                cpu.util = 100.0 * (1.0 - d_idle / d_total);
                if (cpu.util < 0.0) cpu.util = 0.0;
                if (cpu.util > 100.0) cpu.util = 100.0;
            }
        }
        st.cpu_idle = idle;
        st.cpu_total = total;
        st.cpu_init = true;
    }

    // /proc/loadavg: "0.50 0.42 0.37 1/345 12345"
    {
        const std::string line = read_first_line(proc_root + "/loadavg");
        double l1 = 0, l5 = 0, l15 = 0;
        std::istringstream ss(line);
        if (ss >> l1 >> l5 >> l15) {
            cpu.load = {l1, l5, l15};
        }
    }

    // CPU temp: pick the chip by name (k10temp -> temp1 = Tctl; coretemp -> "Package id 0").
    // a bare hwmon*/temp1_input would match the NIC or NVMe first, so select by name.
    cpu.temp_c = read_cpu_temp_c(sysfs_root);
    // CPU power: this box (Ryzen 7950X) has no readable power1_average and RAPL is
    // 0400 root, so it stays -1 (serialized as null) unless a privileged setup is added.
    return true;
}

// read a hwmon temp (millidegrees) file; -1 on failure
int64_t read_hwmon_temp_c(const std::string & path) {
    const std::string s = read_first_line(path);
    long long v = 0;
    if (std::istringstream(s) >> v) {
        return v;
    }
    return -1;
}

// find a hwmon chip by name and read the temp for the given label ("Tctl" for k10temp,
// "Package id 0" for coretemp); -1 when not found. best-effort.
double read_cpu_temp_c(const std::string & sysfs_root) {
    // iterate /sys/class/hwmon/hwmon*
    std::vector<std::string> chips;
    // directory iteration is platform-specific; use a fixed scan of hwmon0..hwmon15
    for (int i = 0; i < 16; i++) {
        const std::string dir = sysfs_root + "/class/hwmon/hwmon" + std::to_string(i);
        std::string name = read_first_line(dir + "/name");
        // trim
        while (!name.empty() && std::isspace((unsigned char) name.back())) name.pop_back();
        if (name.empty()) {
            continue;
        }
        if (name == "k10temp" || name == "cpu_thermal") {
            // Tctl is temp1_input for k10temp; cpu_thermal uses temp1 too
            const int64_t mv = read_hwmon_temp_c(dir + "/temp1_input");
            if (mv > 0) {
                return mv / 1000.0;
            }
        } else if (name == "coretemp") {
            // "Package id 0" is temp1_input
            const int64_t mv = read_hwmon_temp_c(dir + "/temp1_input");
            if (mv > 0) {
                return mv / 1000.0;
            }
        }
    }
    return -1.0;
}

//
// RAM: /proc/meminfo
//
void sample_mem(const std::string & proc_root, metrics_mem & mem) {
    const int64_t total_kb  = read_meminfo_kb(proc_root, "MemTotal:");
    const int64_t avail_kb  = read_meminfo_kb(proc_root, "MemAvailable:");
    const int64_t swap_t_kb = read_meminfo_kb(proc_root, "SwapTotal:");
    const int64_t swap_f_kb = read_meminfo_kb(proc_root, "SwapFree:");
    if (total_kb > 0) {
        mem.total_mb = total_kb / 1024;
        mem.used_mb  = (total_kb - avail_kb) / 1024;
    }
    if (swap_t_kb > 0) {
        mem.swap_used_mb = (swap_t_kb - swap_f_kb) / 1024;
    }
}

//
// Disks: /proc/mounts, local block devices only, neutral labels
//
bool is_network_or_fuse(const std::string & fs) {
    return fs == "nfs" || fs == "nfs4" || fs == "cifs" || fs == "smbfs" || fs == "smb2" ||
           fs == "9p" || fs == "fuse" || fs == "fuseblk" || fs == "fuse.sshfs" ||
           fs == "fuse.ntfs-3g" || fs == "davfs" || fs == "glusterfs" || fs == "ceph";
}

// the pseudo filesystems that are not block-backed
bool is_pseudo_fs(const std::string & fs) {
    return fs == "proc" || fs == "sysfs" || fs == "devtmpfs" || fs == "tmpfs" || fs == "devpts" ||
           fs == "cgroup" || fs == "cgroup2" || fs == "pstore" || fs == "securityfs" ||
           fs == "debugfs" || fs == "tracefs" || fs == "configfs" || fs == "mqueue" ||
           fs == "hugetlbfs" || fs == "binfmt_misc" || fs == "autofs" || fs == "bpf" ||
           fs == "rpc_pipefs" || fs == "nsfs" || fs == "efivarfs" || fs == "squashfs";
}

void sample_disks(const std::string & proc_root, std::vector<metrics_disk> & out) {
    const std::string mounts = read_file(proc_root + "/mounts");
    std::istringstream ss(mounts);
    std::string line;
    std::set<std::string> seen_devices;
    int disk_idx = 0;
    bool root_done = false;
    while (std::getline(ss, line) && out.size() < MAX_DISKS) {
        std::istringstream ls(line);
        std::string device, mount, fs;
        if (!(ls >> device >> mount >> fs)) {
            continue;
        }
        // only "/" or under /mnt/
        const bool is_root = (mount == "/");
        const bool is_mnt  = mount.rfind("/mnt/", 0) == 0;
        if (!is_root && !is_mnt) {
            continue;
        }
        if (is_network_or_fuse(fs) || is_pseudo_fs(fs)) {
            continue;
        }
        if (seen_devices.count(device)) {
            continue; // dedupe by device (bind mounts, multiple entries)
        }
        seen_devices.insert(device);
        metrics_disk d;
        d.mount = mount;
        // statvfs for size/used/avail
        struct statvfs sv{};
        if (statvfs(mount.c_str(), &sv) == 0) {
            const uint64_t frsz = sv.f_frsize;
            d.size_mb  = (int64_t) (sv.f_blocks * frsz) / (1024 * 1024);
            d.used_mb  = (int64_t) ((sv.f_blocks - sv.f_bfree) * frsz) / (1024 * 1024);
            d.avail_mb = (int64_t) (sv.f_bavail * frsz) / (1024 * 1024);
            const uint64_t avail = sv.f_bavail * frsz;
            const uint64_t used  = (sv.f_blocks - sv.f_bfree) * frsz;
            const uint64_t tot   = used + avail;
            d.pct = tot > 0 ? (100.0 * used / tot) : 0.0;
        }
        // neutral label: root for "/", disk1, disk2, ...
        d.label = is_root ? "root" : ("disk" + std::to_string(++disk_idx));
        if (is_root) {
            root_done = true;
        }
        out.push_back(std::move(d));
    }
    (void) root_done;
}

//
// I/O: /proc/diskstats, whole physical disks, sector deltas
//
bool is_whole_disk(const std::string & name) {
    // nvme0n1, sda, dm-0 : whole disks. NOT nvme0n1p1, sda1 (partitions), loop*, ram*
    if (name.rfind("loop", 0) == 0 || name.rfind("ram", 0) == 0 || name == "zram0") {
        return false;
    }
    if (name.rfind("nvme", 0) == 0) {
        // nvme<digits>n<digits> (no trailing p<digits>)
        size_t i = 4;
        while (i < name.size() && std::isdigit((unsigned char) name[i])) i++;
        if (i < name.size() && name[i] == 'n') i++;
        while (i < name.size() && std::isdigit((unsigned char) name[i])) i++;
        return i == name.size();
    }
    if (name.rfind("sd", 0) == 0) {
        // sda, sdb, ... (no trailing digits)
        return name.size() == 3;
    }
    if (name.rfind("dm-", 0) == 0) {
        return true;
    }
    return false;
}

void sample_io(const std::string & proc_root, const std::vector<metrics_io> & prev_names, std::vector<metrics_io> & out, metrics_state & st) {
    const std::string s = read_file(proc_root + "/diskstats");
    std::istringstream ss(s);
    std::string line;
    const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    double dt = (st.last_t > 0) ? (now - st.last_t) : 0.0;
    while (std::getline(ss, line)) {
        std::istringstream ls(line);
        int major = 0, minor = 0;
        std::string name;
        int64_t sectors_read = 0, sectors_written = 0;
        ls >> major >> minor >> name;
        if (name.empty()) {
            continue;
        }
        if (!is_whole_disk(name)) {
            continue;
        }
        // fields: name is the 3rd; then reads(4) reads_merged(5) sectors_read(6) ms_read(7) writes(8) writes_merged(9) sectors_written(10)
        int64_t reads = 0, reads_merged = 0;
        ls >> reads >> reads_merged >> sectors_read;
        int64_t ms_read = 0, writes = 0, writes_merged = 0;
        ls >> ms_read >> writes >> writes_merged >> sectors_written;

        metrics_io io;
        io.device = name;
        if (st.disk_sectors.count(name) && dt > 0.0) {
            const int64_t prev_r = st.disk_sectors[name].first;
            const int64_t prev_w = st.disk_sectors[name].second;
            io.r_mb_s = ((double) (sectors_read - prev_r) * 512.0) / dt / 1e6;
            io.w_mb_s = ((double) (sectors_written - prev_w) * 512.0) / dt / 1e6;
        }
        if (io.r_mb_s < 0) io.r_mb_s = 0;
        if (io.w_mb_s < 0) io.w_mb_s = 0;
        out.push_back(io);
        st.disk_sectors[name] = {sectors_read, sectors_written};
    }
    st.last_t = now;
    (void) prev_names;
}

//
// Procs: router (self) + model children. labeled by alias, never argv.
//
void sample_proc_one(const std::string & proc_root, metrics_proc & p, metrics_state & st) {
    const std::string stat = read_file(proc_root + "/" + std::to_string(p.pid) + "/stat");
    if (stat.empty()) {
        // vanished (exited child, PID reuse): drop the sample, keep the label
        p.cpu = 0.0;
        return;
    }
    // the comm field (2) is in parens and may contain spaces: parse after the last ')'
    const size_t rp = stat.rfind(')');
    if (rp == std::string::npos) {
        p.cpu = 0.0;
        return;
    }
    // fields after ')': state(3) ppid(4) pgrp(5) session(6) tty(7) tpgid(8) flags(9) minflt(10) cminflt(11) majflt(12) cmajflt(13) utime(14) stime(15) ...
    std::istringstream ss(stat.substr(rp + 2));
    std::string state;
    int64_t ppid, pgrp, session, tty, tpgid, flags, minflt, cminflt, majflt, cmajflt, utime, stime;
    ss >> state >> ppid >> pgrp >> session >> tty >> tpgid >> flags >> minflt >> cminflt >> majflt >> cmajflt >> utime >> stime;
    const double jiffies = (double) utime + (double) stime;

    const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const int64_t cap = 100 * ncpu();
    if (st.procs.count(p.pid)) {
        const auto & prev = st.procs[p.pid];
        const double dt = now - st.last_t;
        if (dt > 0.0) {
            p.cpu = ((jiffies - prev.jiffies) / hz()) / dt * 100.0;
            p.r_mb_s = ((double) (read_bytes_now(proc_root, p.pid) - prev.r_bytes)) / dt / 1e6;
            p.w_mb_s = ((double) (write_bytes_now(proc_root, p.pid) - prev.w_bytes)) / dt / 1e6;
            p.cpu = std::max(0.0, std::min((double) cap, p.cpu));
            if (p.r_mb_s < 0) p.r_mb_s = 0;
            if (p.w_mb_s < 0) p.w_mb_s = 0;
        }
    }
    st.procs[p.pid] = {jiffies, read_bytes_now(proc_root, p.pid), write_bytes_now(proc_root, p.pid), majflt};

    // RSS
    const std::string status = read_file(proc_root + "/" + std::to_string(p.pid) + "/status");
    std::istringstream sss(status);
    std::string line;
    while (std::getline(sss, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream ls(line.substr(6));
            int64_t kb = 0;
            if (ls >> kb) {
                p.rss_mb = kb / 1024;
            }
            break;
        }
    }
}

void sample_procs(const std::string & proc_root, std::vector<metrics_proc> & procs, metrics_state & st) {
    for (auto & p : procs) {
        if (p.pid <= 0) {
            continue;
        }
        sample_proc_one(proc_root, p, st);
    }
}

//
// GPU
//

// run a command and capture its output; returns false on timeout (the process is
// detached and finishes in the background, its output discarded)
bool run_cmd_bounded(const std::string & cmd, int timeout_ms, std::string & out) {
    std::mutex m;
    std::condition_variable cv;
    std::string result;
    bool done = false;
    std::thread t([&]() {
        FILE * f = popen(cmd.c_str(), "r");
        if (f) {
            char buf[4096];
            while (fgets(buf, sizeof(buf), f)) {
                result += buf;
            }
            pclose(f);
        }
        std::lock_guard<std::mutex> lk(m);
        done = true;
        cv.notify_all();
    });
    {
        std::unique_lock<std::mutex> lk(m);
        if (!cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return done; })) {
            t.detach();
            return false;
        }
    }
    if (t.joinable()) {
        t.join();
    }
    out = result;
    return true;
}

void sample_gpu_nvidia(const std::string & nvidia_smi, std::vector<metrics_gpu> & out) {
    if (nvidia_smi.empty()) {
        return;
    }
    // index,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.current.graphics
    const std::string cmd = nvidia_smi +
        " --query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.current.graphics"
        " --format=csv,noheader,nounits 2>/dev/null";
    std::string s;
    if (!run_cmd_bounded(cmd, NVIDIA_TIMEOUT_MS, s)) {
        return; // hung or no output
    }
    std::istringstream ss(s);
    std::string line;
    while (std::getline(ss, line) && out.size() < MAX_GPUS) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        std::vector<double> v(8, -1);
        std::istringstream ls(line);
        std::string item;
        int i = 0;
        while (std::getline(ls, item, ',') && i < 8) {
            try {
                v[i] = std::stod(item);
            } catch (...) {
                v[i] = -1;
            }
            i++;
        }
        if (i < 4) {
            continue;
        }
        metrics_gpu g;
        g.label = "gpu" + std::to_string((int) v[0]);
        g.util = v[1];
        g.mem_used_mb = (int64_t) v[3];
        g.mem_total_mb = (int64_t) v[4];
        g.temp_c = v[5];
        g.power_w = v[6];
        g.clock_mhz = v[7];
        out.push_back(std::move(g));
    }
}

void sample_gpu_amd(const std::string & sysfs_root, std::vector<metrics_gpu> & out) {
    // /sys/class/drm/cardN/device/ where vendor == 0x1002 (AMD)
    for (int card = 0; card < 8; card++) {
        const std::string dev = sysfs_root + "/class/drm/card" + std::to_string(card) + "/device";
        std::string vendor = read_first_line(dev + "/vendor");
        while (!vendor.empty() && std::isspace((unsigned char) vendor.back())) vendor.pop_back();
        if (vendor != "0x1002") {
            continue;
        }
        metrics_gpu g;
        g.label = "gpu" + std::to_string(card);
        // gpu_busy_percent
        {
            const std::string s = read_first_line(dev + "/gpu_busy_percent");
            long x = 0;
            if (std::istringstream(s) >> x) g.util = (double) x;
        }
        // vram used/total (bytes)
        {
            const int64_t used = read_hwmon_temp_c(dev + "/mem_info_vram_used");
            const int64_t tot  = read_hwmon_temp_c(dev + "/mem_info_vram_total");
            if (used > 0) g.mem_used_mb = used / (1024 * 1024);
            if (tot > 0)  g.mem_total_mb = tot / (1024 * 1024);
        }
        // sensors live under device/hwmon/hwmonN (system-wide numbering, so a
        // fixed wide scan); the amdgpu chip carries edge temp + sclk + PPT
        for (int h = 0; h < 16; h++) {
            const std::string hw = dev + "/hwmon/hwmon" + std::to_string(h);
            std::string name = read_first_line(hw + "/name");
            while (!name.empty() && std::isspace((unsigned char) name.back())) name.pop_back();
            if (name != "amdgpu") {
                continue;
            }
            const int64_t mv = read_hwmon_temp_c(hw + "/temp1_input");
            if (mv > 0) {
                g.temp_c = mv / 1000.0;
            }
            {
                // freq1_input (sclk) is in Hz
                const std::string s = read_first_line(hw + "/freq1_input");
                long long x = 0;
                if (std::istringstream(s) >> x && x > 0) {
                    g.clock_mhz = (double) x / 1000000.0;
                }
            }
            {
                // power1_average (PPT) is in micro-watts
                const std::string s = read_first_line(hw + "/power1_average");
                long long x = 0;
                if (std::istringstream(s) >> x && x > 0) {
                    g.power_w = (double) x / 1000000.0;
                }
            }
            break;
        }
        out.push_back(std::move(g));
    }
}

} // namespace

//
// build_metrics_payload
//

// one live-speed sample from a model child (GET /pool/gen on its local port).
struct child_gen_sample {
    double gen_tps = -1.0;    // -1 = unavailable (child unreachable, sleeping, or malformed)
    int    n_busy_slots = 0;  // slots processing or generating right now
};

// poll a model child's live generation speed + busy-slot count. gen_tps = -1.0 on
// any failure. short timeouts: a hung child must not stall the sampling loop.
static child_gen_sample fetch_child_gen(int port) {
    child_gen_sample out;
    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(1);
    cli.set_read_timeout(1);
    auto res = cli.Get("/pool/gen");
    if (!res || res->status != 200) {
        return out;
    }
    const json j = json::parse_no_throw(res->body);
    if (j.is_discarded() || !j.contains("gen_tps") || !j["gen_tps"].is_number()) {
        return out;
    }
    const double tps = j["gen_tps"].get<double>();
    if (tps < 0.0) {
        return out;
    }
    out.gen_tps = tps;
    if (j.contains("n_busy_slots") && j["n_busy_slots"].is_number_integer()) {
        out.n_busy_slots = j["n_busy_slots"].get<int>();
    }
    return out;
}

static double fetch_child_gen_tps(int port) {
    return fetch_child_gen(port).gen_tps;
}

json build_metrics_payload(const std::string & router_id, const metrics_snapshot & snap) {
    // a float of -1.0 means "unavailable" -> null
    auto optnum = [](double v) -> json { return v < 0 ? json(nullptr) : json(v); };

    json j;
    j["router_id"] = router_id;
    j["enabled"] = true;
    j["updated_at"] = rfc3339_now();

    json cpu = json::object();
    cpu["util"] = snap.cpu.util;
    cpu["load"] = json(snap.cpu.load);
    cpu["temp_c"] = optnum(snap.cpu.temp_c);
    cpu["power_w"] = optnum(snap.cpu.power_w);
    j["cpu"] = cpu;

    json mem = json::object();
    mem["used_mb"] = snap.mem.used_mb;
    mem["total_mb"] = snap.mem.total_mb;
    mem["swap_used_mb"] = snap.mem.swap_used_mb;
    j["mem"] = mem;

    json disks = json::array();
    for (const auto & d : snap.disks) {
        json jd = json::object();
        jd["label"] = d.label;
        jd["size_mb"] = d.size_mb;
        jd["used_mb"] = d.used_mb;
        jd["avail_mb"] = d.avail_mb;
        jd["pct"] = d.pct;
        disks.push_back(jd);
    }
    j["disks"] = disks;

    json io = json::array();
    for (const auto & o : snap.io) {
        json jo = json::object();
        jo["device"] = o.device;
        jo["r_mb_s"] = o.r_mb_s;
        jo["w_mb_s"] = o.w_mb_s;
        io.push_back(jo);
    }
    j["io"] = io;

    json gpus = json::array();
    for (const auto & g : snap.gpus) {
        json jg = json::object();
        jg["label"] = g.label;
        jg["util"] = g.util;
        jg["mem_used_mb"] = g.mem_used_mb;
        jg["mem_total_mb"] = g.mem_total_mb;
        jg["temp_c"] = optnum(g.temp_c);
        jg["power_w"] = optnum(g.power_w);
        jg["clock_mhz"] = g.clock_mhz;
        gpus.push_back(jg);
    }
    j["gpus"] = gpus;

    json procs = json::array();
    for (const auto & p : snap.procs) {
        json jp = json::object();
        jp["label"] = p.label;
        jp["pid"] = p.pid;
        jp["cpu"] = p.cpu;
        jp["rss_mb"] = p.rss_mb;
        jp["r_mb_s"] = p.r_mb_s;
        jp["w_mb_s"] = p.w_mb_s;
        // the live generation speed (tokens/s), only present while the child generates
        if (p.gen_tps >= 0.0) {
            jp["gen_tps"] = p.gen_tps;
        }
        procs.push_back(jp);
    }
    j["procs"] = procs;

    return j;
}

//
// sample_metrics
//

metrics_snapshot sample_metrics(
        const std::string & proc_root,
        const std::string & sysfs_root,
        const std::string & nvidia_smi,
        const std::vector<metrics_proc> & procs,
        metrics_state & st) {
    metrics_snapshot snap;
    sample_cpu(proc_root, sysfs_root, snap.cpu, st);
    sample_mem(proc_root, snap.mem);
    sample_disks(proc_root, snap.disks);
    std::vector<metrics_io> prev_names;
    sample_io(proc_root, prev_names, snap.io, st);
    sample_gpu_nvidia(nvidia_smi, snap.gpus);
    sample_gpu_amd(sysfs_root, snap.gpus);

    // nvidia-smi indices and drm card numbers are separate namespaces; on a
    // mixed-vendor box both can yield "gpu1". the coordinator allowlists
    // ^gpu[0-9]+$, so renumber collisions to the next free gpuN.
    for (size_t i = 0; i < snap.gpus.size(); i++) {
        bool dup = false;
        for (size_t j = 0; j < i; j++) {
            if (snap.gpus[j].label == snap.gpus[i].label) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            continue;
        }
        for (int n = 0; n < 32; n++) {
            const std::string cand = "gpu" + std::to_string(n);
            bool taken = false;
            for (size_t j = 0; j < snap.gpus.size(); j++) {
                if (j != i && snap.gpus[j].label == cand) {
                    taken = true;
                    break;
                }
            }
            if (!taken) {
                snap.gpus[i].label = cand;
                break;
            }
        }
    }

    // copy the procs (label, pid) and fill in the measured fields
    snap.procs = procs;
    if (snap.procs.size() > MAX_PROCS) {
        snap.procs.resize(MAX_PROCS);
    }
    sample_procs(proc_root, snap.procs, st);
    return snap;
}

//
// pool_metrics_collector
//

// Persistent (parallelism, tok/s) histogram. For each (model, busy_slots, rounded
// gen_tps) it keeps the total seconds spent in that state. No timestamps: the only
// question it answers is whether total effective speed rises with used-slot count,
// and the finite value list keeps this at a few hundred lines that can be kept
// indefinitely. Loaded on startup; flushed every HIST_FLUSH_TICKS and on shutdown,
// so a restart never loses history.
class speed_histogram {
public:
    // record one second of operation; gen_tps < 0 (unavailable) is not recorded
    void record(const std::string & model_id, int busy_slots, double gen_tps) {
        if (gen_tps < 0.0) {
            return;
        }
        std::lock_guard<std::mutex> lk(mtx);
        if (busy_slots < 0) {
            busy_slots = 0;
        }
        data[model_id][busy_slots][(int) std::llround(gen_tps)]++;
    }

    // load previously persisted counts, merging into whatever is already in memory
    void load(const std::string & path) {
        std::ifstream f(path);
        if (!f) {
            return;
        }
        std::lock_guard<std::mutex> lk(mtx);
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::istringstream ss(line);
            std::string model_id;
            int  busy = 0, tok_s = 0;
            unsigned long long seconds = 0;
            if (ss >> model_id >> busy >> tok_s >> seconds) {
                data[model_id][busy][tok_s] += seconds;
            }
        }
    }

    // write the current counts to path via tmp + rename, so a crash mid-write
    // cannot corrupt the log
    void flush(const std::string & path) {
        std::lock_guard<std::mutex> lk(mtx);
        const std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::trunc);
            if (!f) {
                return;
            }
            f << "# pool speed histogram for this router; no timestamps on purpose.\n";
            f << "# columns: model_id  busy_slots  tok_s  seconds\n";
            for (const auto & kv_model : data) {
                for (const auto & kv_busy : kv_model.second) {
                    for (const auto & kv_tok : kv_busy.second) {
                        f << kv_model.first << ' ' << kv_busy.first << ' '
                          << kv_tok.first << ' ' << kv_tok.second << '\n';
                    }
                }
            }
        }
        std::rename(tmp.c_str(), path.c_str());
    }

private:
    std::mutex mtx;
    // model_id -> busy_slots -> tok_s (rounded) -> total seconds
    std::map<std::string, std::map<int, std::map<int, unsigned long long>>> data;
};

// histogram file path: LLAMA_POOL_SPEED_HIST overrides, otherwise it sits beside
// the router-id file (<models_dir>/.pool/speed-hist-<router_id>.log), which puts it
// under the router's work dir next to the other router artifacts
static std::string hist_path_for(const pool_config & cfg) {
    if (const char * env = std::getenv("LLAMA_POOL_SPEED_HIST"); env && *env) {
        return env;
    }
    std::string p = cfg.id_path;
    const std::string suffix = "/router-id";
    if (p.size() >= suffix.size() && p.compare(p.size() - suffix.size(), suffix.size(), suffix) == 0) {
        p.erase(p.size() - suffix.size());
    }
    return p + "/speed-hist-" + cfg.router_id + ".log";
}

struct pool_metrics_collector::state {
    pool_config cfg;
    std::function<std::vector<metrics_proc>()> procs_provider;
    std::thread thread;
    std::atomic<bool> running{false};
    std::atomic<bool> stopping{false};
    std::atomic<bool> send_disabled{false};
    int failures = 0;
    // 1 s live-speed sampler (its own thread): POST each sample to the coordinator
    // and fold it into the persistent histogram
    std::thread speed_thread;
    std::atomic<bool> speed_stopping{false};
    speed_histogram hist;
    std::string hist_path;
};

pool_metrics_collector::pool_metrics_collector() = default;

pool_metrics_collector::~pool_metrics_collector() {
    stop();
}

// POST the payload to <server>/pool/metrics; true on a 2xx
static bool post_metrics(const pool_config & cfg, const std::string & body) {
    httplib::Client cli(cfg.server);
    cli.set_connection_timeout(CONNECT_TIMEOUT_S);
    cli.set_read_timeout(POST_TIMEOUT_S);
    cli.set_write_timeout(POST_TIMEOUT_S);
    const httplib::Headers headers = {
        {"Authorization", "Bearer " + cfg.token},
        {"X-Pool-Proto", std::to_string(PROTO_VERSION)},
        {"X-Pool-Router-Id", cfg.router_id},
        {"Content-Type", "application/json"},
    };
    auto res = cli.Post("/pool/metrics", headers, body, "application/json");
    if (!res) {
        return false;
    }
    return res->status >= 200 && res->status < 300;
}

// POST one 1 s live-speed sample to <server>/pool/metrics/speed; true on a 2xx.
// Best effort: the caller folds the sample into the local histogram regardless of
// whether this lands, so a coordinator outage only costs the 24 h raw window.
static bool post_speed_sample(const pool_config & cfg, const std::string & model_id, const child_gen_sample & s) {
    json j;
    j["router_id"] = cfg.router_id;
    j["model_id"] = model_id;
    j["gen_tps"] = s.gen_tps;
    j["n_busy_slots"] = s.n_busy_slots;
    httplib::Client cli(cfg.server);
    cli.set_connection_timeout(SPEED_CONNECT_TIMEOUT_S);
    cli.set_read_timeout(SPEED_POST_TIMEOUT_S);
    cli.set_write_timeout(SPEED_POST_TIMEOUT_S);
    const httplib::Headers headers = {
        {"Authorization", "Bearer " + cfg.token},
        {"X-Pool-Proto", std::to_string(PROTO_VERSION)},
        {"X-Pool-Router-Id", cfg.router_id},
        {"Content-Type", "application/json"},
    };
    auto res = cli.Post("/pool/metrics/speed", headers, j.dump(), "application/json");
    if (!res) {
        return false;
    }
    return res->status >= 200 && res->status < 300;
}

bool pool_metrics_collector::start(const pool_config & cfg, std::function<std::vector<metrics_proc>()> procs_provider, std::string & err) {
    if (st) {
        err = "pool metrics collector is already running";
        return false;
    }
    st = std::make_unique<state>();
    st->cfg = cfg;
    st->procs_provider = std::move(procs_provider);
    st->running = true;
    try {
        st->thread = std::thread([this]() { loop(); });
    } catch (const std::exception & e) {
        st->stopping = true;
        if (st->thread.joinable()) st->thread.join();
        st.reset();
        err = std::string("failed to start the pool metrics thread: ") + e.what();
        return false;
    }
    // 1 s speed sampler: load the persistent histogram, then start the thread.
    // Best effort - a failure here degrades to system stats only, not fatal.
    st->hist_path = hist_path_for(cfg);
    st->hist.load(st->hist_path);
    try {
        st->speed_thread = std::thread([this]() { speed_loop(); });
    } catch (const std::exception & e) {
        st->speed_stopping = true;
        if (st->speed_thread.joinable()) st->speed_thread.join();
        LOG_WRN("pool metrics: speed sampler not started: %s\n", e.what());
    }
    LOG_INF("%s", "pool metrics: collector started (5 s system stats, 1 s speed)\n");
    return true;
}

void pool_metrics_collector::stop() {
    state * st = this->st.get();
    if (!st || !st->running.exchange(false)) {
        return;
    }
    st->stopping = true;
    st->speed_stopping = true;
    if (st->thread.joinable()) {
        st->thread.join();
    }
    if (st->speed_thread.joinable()) {
        st->speed_thread.join(); // speed_loop flushes the histogram on its way out
    }
    this->st.reset();
    LOG_INF("%s", "pool metrics: collector stopped\n");
}

// the nvidia-smi path, if present; empty skips NVIDIA sampling
static std::string nvidia_smi_path(const pool_config & cfg) {
    (void) cfg;
    const char * p = std::getenv("LLAMA_POOL_NVIDIA_SMI");
    if (p && *p) {
        return p;
    }
    // probe the standard locations
    static const char * candidates[] = {"/usr/bin/nvidia-smi", "/usr/local/bin/nvidia-smi"};
    for (const char * c : candidates) {
        std::ifstream f(c);
        if (f) {
            return c;
        }
    }
    return "";
}

void pool_metrics_collector::loop() {
    state * st = this->st.get();
    if (!st) {
        return;
    }
    metrics_state ms;
    int backoff = 0;
    while (!st->stopping.load()) {
        std::vector<metrics_proc> procs;
        try {
            if (st->procs_provider) {
                procs = st->procs_provider();
            }
        } catch (const std::exception &) {
            procs.clear();
        }
        metrics_snapshot snap = sample_metrics("/proc", "/sys", nvidia_smi_path(st->cfg), procs, ms);
        // the live generation speed of each model child (GET /pool/gen on its local port)
        for (auto & p : snap.procs) {
            if (p.port > 0) {
                p.gen_tps = fetch_child_gen_tps(p.port);
            }
        }
        const json payload = build_metrics_payload(st->cfg.router_id, snap);
        const bool ok = post_metrics(st->cfg, payload.dump());
        if (ok) {
            st->failures = 0;
            backoff = 0;
        } else {
            st->failures++;
            // rate-limited logging: first failure, then every 60th
            if (st->failures == 1 || st->failures % 60 == 0) {
                LOG_WRN("pool metrics: sample post failed (consecutive=%d)\n", st->failures);
            }
            backoff = std::min(backoff + 1, 6); // up to ~6 extra seconds
        }
        // sleep the interval (+ backoff), interruptibly
        const int sleep_s = SAMPLE_INTERVAL_S + backoff;
        for (int i = 0; i < sleep_s && !st->stopping.load(); i++) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    }
}

// the 1 s live-speed sampler: poll each model child's /pool/gen, POST the sample to
// the coordinator, and fold it into the persistent histogram. runs on its own thread
// so a slow coordinator never throttles the 5 s system-stats loop.
void pool_metrics_collector::speed_loop() {
    state * st = this->st.get();
    if (!st) {
        return;
    }
    int tick = 0;
    while (!st->speed_stopping.load()) {
        tick++;
        std::vector<metrics_proc> procs;
        try {
            if (st->procs_provider) {
                procs = st->procs_provider();
            }
        } catch (const std::exception &) {
            procs.clear();
        }
        for (const auto & p : procs) {
            if (p.port > 0 && !p.model_id.empty()) {
                const child_gen_sample s = fetch_child_gen(p.port);
                if (s.gen_tps >= 0.0) {
                    post_speed_sample(st->cfg, p.model_id, s);
                    st->hist.record(p.model_id, s.n_busy_slots, s.gen_tps);
                }
            }
        }
        if (tick % HIST_FLUSH_TICKS == 0) {
            st->hist.flush(st->hist_path);
        }
        // sleep the interval, interruptibly
        for (int i = 0; i < SPEED_SAMPLE_INTERVAL_S && !st->speed_stopping.load(); i++) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    }
    st->hist.flush(st->hist_path); // final flush on shutdown
}

bool pool_metrics_collector::send_disabled_signal(const pool_config & cfg) {
    json j;
    j["router_id"] = cfg.router_id;
    j["enabled"] = false;
    // retry until acked (the coordinator deletes this router's rows)
    for (int i = 0; i < 10; i++) {
        if (post_metrics(cfg, j.dump())) {
            LOG_INF("%s", "pool metrics: disabled signal acked (opt-out recorded)\n");
            return true;
        }
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    LOG_WRN("%s", "pool metrics: could not ack the disabled signal (coordinator may be down)\n");
    return false;
}

pool_metrics_collector & pool_metrics_instance() {
    static pool_metrics_collector inst;
    return inst;
}

} // namespace pool
