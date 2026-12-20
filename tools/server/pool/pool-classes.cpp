#include "pool-classes.h"

#include "common.h"
#include "json.h"
#include "log.h"
#include "hash/hash.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>

using json = common_json;

namespace pool {

namespace {

const int PROTO_VERSION = 1;
const int PULL_CONNECT_TIMEOUT_S = 3;
const int PULL_READ_TIMEOUT_S    = 5;
const int64_t DEFAULT_TTL_MS     = 2000;

// after a failed pull the last good coordinator view is still served for this
// long, so a transient blip (coordinator restart, network hiccup) does not drop
// loaded fleet classes and turn every pool request into a fatal "model is not
// loaded". the coordinator stays the dispatch authority: a stale view only
// changes enqueue-vs-error, never which member serves
const int64_t ADVERT_STALE_GRACE_MS = 60000;

uint64_t json_uint(const json & obj, const char * key, uint64_t fallback) {
    if (obj.is_object() && obj.contains(key) && obj[key].is_number()) {
        return obj[key].get<uint64_t>();
    }
    return fallback;
}

// WS-28: remove the top-level "priority" session key (an integer) from a raw
// request body so the continuity key and request id are priority-independent:
// the same conversation hashes identically whether or not the field is
// present. Byte-faithful targeted removal, no re-serialize - the remaining
// bytes are identical to what a client that never sent the field would have
// produced. Returns the input unchanged when there is no top-level priority.
std::string strip_priority(const std::string & raw) {
    if (raw.find("\"priority\"") == std::string::npos) {
        return raw;
    }
    const size_t n = raw.size();
    const auto is_ws = [](char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    };
    bool in_string = false;
    bool escape = false;
    int depth = 0;
    for (size_t i = 0; i < n; i++) {
        const char c = raw[i];
        if (in_string) {
            if (escape) {
                escape = false;
            } else if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            // the top-level priority key is "priority" followed by ':' (a
            // string value "priority" is followed by ',' or '}')
            if (depth == 1 && raw.compare(i, 10, "\"priority\"") == 0) {
                size_t j = i + 10;
                while (j < n && is_ws(raw[j])) {
                    j++;
                }
                if (j < n && raw[j] == ':') {
                    j++;
                    while (j < n && is_ws(raw[j])) {
                        j++;
                    }
                    if (j < n && raw[j] == '-') {
                        j++;
                    }
                    const size_t digit_start = j;
                    while (j < n && raw[j] >= '0' && raw[j] <= '9') {
                        j++;
                    }
                    // a clean integer only: at least one digit, and the value
                    // ends at a JSON terminator (not a fraction, exponent, or hex)
                    bool clean = (j > digit_start);
                    if (clean && j < n) {
                        const char next = raw[j];
                        clean = (next == ',' || next == '}' || next == ']' ||
                                 next == ' ' || next == '\t' || next == '\n' || next == '\r');
                    }
                    if (clean) {
                        // drop the token [i, j) plus one adjacent comma so the
                        // object stays well-formed
                        size_t b = i;
                        while (b > 0 && is_ws(raw[b - 1])) {
                            b--;
                        }
                        if (b > 0 && raw[b - 1] == ',') {
                            return raw.substr(0, b - 1) + raw.substr(j);
                        }
                        size_t a = j;
                        while (a < n && is_ws(raw[a])) {
                            a++;
                        }
                        if (a < n && raw[a] == ',') {
                            // skip whitespace after the comma too, so the result
                            // matches the backward branch byte-for-byte
                            size_t after_comma = a + 1;
                            while (after_comma < n && is_ws(raw[after_comma])) {
                                after_comma++;
                            }
                            return raw.substr(0, i) + raw.substr(after_comma);
                        }
                        // sole key: drop the token
                        return raw.substr(0, i) + raw.substr(j);
                    }
                }
            }
            in_string = true;
            continue;
        }
        if (c == '{' || c == '[') {
            depth++;
            continue;
        }
        if (c == '}' || c == ']') {
            depth--;
            continue;
        }
    }
    return raw;
}

} // namespace

std::string pool_conv_key(const std::string & raw_body) {
    // WS-28: priority-independent - the session priority is stripped before
    // hashing so a conversation's continuity key never changes when its
    // priority changes
    const std::string body = strip_priority(raw_body);
    const size_t n = std::min(body.size(), size_t(8192));
    return hash_sha256_hex(body.data(), n);
}

std::string pool_request_id(const std::string & raw_body) {
    // WS-28: priority-independent - the session priority is stripped before
    // hashing so the same conversation maps to the same request id whether or
    // not priority is present
    const std::string body = strip_priority(raw_body);
    const std::string hex = hash_sha256_hex(body.data(), body.size());
    if (hex.size() < 32) {
        return hex; // a truncated digest, should not happen
    }
    // the first 16 bytes (32 hex chars), formatted 8-4-4-4-12 lowercase to
    // match the schema uuid pattern. no version-bit fiddling (D-G5)
    return hex.substr(0, 8) + "-" + hex.substr(8, 4) + "-" + hex.substr(12, 4) +
           "-" + hex.substr(16, 4) + "-" + hex.substr(20, 12);
}

pool_classes::pool_classes(const pool_config & cfg, std::function<std::vector<pool_local_member>()> local_members)
        : cfg_(cfg), local_members_(std::move(local_members)), ttl_ms_(DEFAULT_TTL_MS) {
    const std::string ttl = common_get_env("LLAMA_POOL_ADVERT_TTL_MS");
    if (!ttl.empty()) {
        try {
            const int64_t v = std::stoll(ttl);
            if (v > 0) {
                ttl_ms_ = v;
            }
        } catch (const std::exception &) {
            // keep the default on an invalid value
        }
    }
}

bool pool_classes::stale() const {
    return std::chrono::steady_clock::now() - last_pull_ >= std::chrono::milliseconds(ttl_ms_);
}

bool pool_classes::pull() {
    httplib::Client cli(cfg_.server);
    cli.set_connection_timeout(PULL_CONNECT_TIMEOUT_S);
    cli.set_read_timeout(PULL_READ_TIMEOUT_S);
    const httplib::Headers headers = {
        {"Authorization", "Bearer " + cfg_.token},
        {"X-Pool-Proto", std::to_string(PROTO_VERSION)},
    };
    auto res = cli.Get("/pool/classes", headers);
    if (!res) {
        LOG_DBG("pool: classes pull failed: cannot reach %s\n", cfg_.server.c_str());
        return false;
    }
    if (res->status != 200) {
        LOG_DBG("pool: classes pull failed: status=%d\n", res->status);
        return false;
    }
    json body;
    try {
        body = json::parse(res->body);
    } catch (const std::exception &) {
        return false;
    }
    if (!body.is_object() || !body.contains("classes") || !body["classes"].is_array()) {
        return false;
    }
    std::vector<pool_class_entry> out;
    for (auto & item : body["classes"]) {
        pool_class_entry e;
        if (item.is_object() && item.contains("tag") && item["tag"].is_string()) {
            e.tag = item["tag"].get<std::string>();
        }
        e.member_count   = json_uint(item, "member_count", 1);
        e.advertised_ctx = json_uint(item, "advertised_ctx", 1);
        e.min_ctx        = json_uint(item, "min_ctx", 1);
        e.max_ctx        = json_uint(item, "max_ctx", 1);
        // a class with no loaded member is absent, not listed with a zero count
        if (!e.tag.empty() && e.member_count >= 1) {
            out.push_back(std::move(e));
        }
    }
    coord_ = std::move(out);
    return true;
}

std::map<std::string, pool_class_ad> pool_classes::get() {
    std::lock_guard<std::mutex> lk(mutex_);

    // the local state, always available: one entry per tag of the loaded members
    std::map<std::string, pool_class_ad> local;
    if (local_members_) {
        std::vector<pool_local_member> members;
        try {
            members = local_members_();
        } catch (const std::exception &) {
            // the router state is unavailable, keep serving the coordinator state
        }
        for (auto & m : members) {
            pool_class_ad & ad = local[m.tag];
            ad.member_count++;
            if (ad.member_count == 1) {
                ad.advertised_ctx = m.n_ctx;
                ad.min_ctx        = m.n_ctx;
                ad.max_ctx        = m.n_ctx;
            } else {
                ad.advertised_ctx = std::max(ad.advertised_ctx, m.n_ctx);
                ad.min_ctx        = std::min(ad.min_ctx, m.n_ctx);
                ad.max_ctx        = std::max(ad.max_ctx, m.n_ctx);
            }
        }
    }

    const auto now = std::chrono::steady_clock::now();
    if (cfg_.enabled() && stale()) {
        last_pull_ = now; // one pull attempt per TTL
        if (pull()) {
            coord_ok_ = true;
            last_coord_ok_ = now;
        } else {
            coord_ok_ = false;
        }
    }

    std::map<std::string, pool_class_ad> out;
    for (auto & [tag, ad] : local) {
        out[tag] = ad;
    }
    // the coordinator count already includes the local members, it wins whole.
    // after a failed pull keep serving the last good view for the grace window:
    // dropping it would empty the view on a router with no local model and
    // fatal every pool request, even though the coordinator is reachable again
    // on the next tick
    const bool coord_fresh = coord_ok_ ||
        (last_coord_ok_ != std::chrono::steady_clock::time_point{} &&
         std::chrono::duration_cast<std::chrono::milliseconds>(
             now - last_coord_ok_).count() < ADVERT_STALE_GRACE_MS);
    if (!coord_.empty() && coord_fresh) {
        for (auto & c : coord_) {
            out[c.tag] = {c.member_count, c.advertised_ctx, c.min_ctx, c.max_ctx};
        }
    }
    return out;
}

std::string pool_classes::pick_local_member(const std::string & tag, int64_t est_ctx) {
    std::vector<pool_local_member> members;
    if (local_members_) {
        try {
            members = local_members_();
        } catch (const std::exception &) {
            // no local members available
        }
    }
    const pool_local_member * best = nullptr;
    for (auto & m : members) {
        if (m.tag != tag || m.busy_slots >= m.n_slots) {
            continue;
        }
        if (best == nullptr || member_better(m, *best, est_ctx)) {
            best = &m;
        }
    }
    return best ? best->name : "";
}

} // namespace pool
