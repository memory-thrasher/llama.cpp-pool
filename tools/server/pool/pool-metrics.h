#pragma once

#include "pool-config.h"
#include "json.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

using json = common_json;

namespace pool {

// one router instance: the router (self) or a model child. labeled by alias,
// never by argv or /proc comm (privacy, design B2).
struct metrics_proc {
    std::string label;   // "router" or "model <alias>"
    std::string model_id; // model identifier (empty for the router itself); joins to router_models.model_id
    int64_t   pid = 0;
    int       port = 0;      // the model child's local HTTP port; 0 = not pollable (the router itself)
    double    cpu = 0.0;      // %, per-core so it can exceed 100; bounded 0..100*ncpu
    int64_t   rss_mb = 0;
    double    r_mb_s = 0.0;   // read MB/s
    double    w_mb_s = 0.0;   // write MB/s
    double    gen_tps = -1.0; // live generation speed (tokens/s); -1 = not generating or unavailable
};

struct metrics_disk {
    std::string label;   // neutral: root, disk1, ... (never the raw mount path by default)
    std::string mount;
    int64_t     size_mb = 0;
    int64_t     used_mb = 0;
    int64_t     avail_mb = 0;
    double      pct = 0.0;
};

struct metrics_io {
    std::string device;    // whole physical disk: nvme0n1, sda (not partitions, not loop)
    double      r_mb_s = 0.0;
    double      w_mb_s = 0.0;
};

struct metrics_gpu {
    std::string label;   // neutral: gpu0, gpu1, ...
    double      util = 0.0;          // %
    int64_t     mem_used_mb = 0;
    int64_t     mem_total_mb = 0;
    double      temp_c = -1.0;       // -1 = unavailable
    double      power_w = -1.0;      // -1 = unavailable
    double      clock_mhz = 0.0;
};

struct metrics_cpu {
    double              util = 0.0;   // %
    std::vector<double> load;         // 1/5/15 min load averages (three numbers)
    double              temp_c = -1.0; // -1 = unavailable
    double              power_w = -1.0; // -1 = unavailable (this box: RAPL is 0400 root)
};

struct metrics_mem {
    int64_t used_mb = 0;
    int64_t total_mb = 0;
    int64_t swap_used_mb = 0;
};

// the fully sampled system state; the unit-test seam
struct metrics_snapshot {
    metrics_cpu                cpu;
    metrics_mem                mem;
    std::vector<metrics_disk>  disks;
    std::vector<metrics_io>    io;
    std::vector<metrics_gpu>   gpus;
    std::vector<metrics_proc>  procs;
};

// Build the compact JSON payload from a snapshot. PURE (the unit-test target).
// A value of -1 in a float field (temp_c, power_w) is serialized as null.
json build_metrics_payload(const std::string & router_id, const metrics_snapshot & snap);

// raw counters carried between samples for delta-based metrics (cpu, io, per-proc).
// owned by the collector; the sampler reads the previous values and updates them.
struct metrics_state {
    bool     cpu_init = false;
    double   cpu_idle = 0.0;
    double   cpu_total = 0.0;
    std::map<std::string, std::pair<int64_t, int64_t>> disk_sectors; // device -> {read, write}
    struct proc_raw {
        double      jiffies = 0.0;
        int64_t     r_bytes = 0;
        int64_t     w_bytes = 0;
        int64_t     majflt = 0;
    };
    std::map<int64_t, proc_raw> procs;
    double last_t = 0.0;
};

// Sample the machine into a snapshot. proc_root/sysfs_root are configurable so the
// unit test points at a fake /proc. nvidia_smi is the path to the NVIDIA tool; empty
// skips NVIDIA sampling. Fully best-effort: any missing sensor yields null/empty, never
// a failure. `st` carries the previous raw counters for the delta-based fields.
metrics_snapshot sample_metrics(
        const std::string & proc_root,
        const std::string & sysfs_root,
        const std::string & nvidia_smi,
        const std::vector<metrics_proc> & procs,
        metrics_state & st);

// Background collector: its own thread and its own HTTP client. It is deliberately NOT
// the pool event queue (that 32-entry queue carries capacity events that spread-first
// dispatch depends on). Samples every 5 s (fixed) and POSTs to <server>/pool/metrics
// with the standard pool auth (Bearer token + X-Pool-Router-Id). Drop a sample on any
// failure; short timeouts; rate-limited logging.
class pool_metrics_collector {
public:
    pool_metrics_collector();
    ~pool_metrics_collector();
    pool_metrics_collector(const pool_metrics_collector &) = delete;
    pool_metrics_collector & operator=(const pool_metrics_collector &) = delete;

    // start the collector. procs_provider returns the (label, pid) of the router (self)
    // and each ready pool-advertised model child; it is called off the HTTP threads.
    bool start(const pool_config & cfg, std::function<std::vector<metrics_proc>()> procs_provider, std::string & err);
    void stop();

    // send one explicit "metrics disabled" signal (a payload with enabled=false) so the
    // coordinator deletes this router's rows. retried until acked, then stops.
    // called at start when --no-pool-metrics is set.
    bool send_disabled_signal(const pool_config & cfg);

private:
    struct state;
    std::unique_ptr<state> st;
    void loop();
    void speed_loop();
};

// global instance, owned by the server
pool_metrics_collector & pool_metrics_instance();
}
