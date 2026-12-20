#include "testing.h"
#include "pool/pool-tags.h"
#include "pool/pool-classes.h"

#include <algorithm>
#include <string>
#include <vector>

// the alias table is the spec (DESIGN-identity-classes.md, audit M1): the
// expected rung sets below are what the pool must advertise for these aliases

static std::string joined(const std::vector<std::string> & v) {
    std::vector<std::string> s(v);
    std::sort(s.begin(), s.end());
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        if (i) {
            out += "|";
        }
        out += s[i];
    }
    return out;
}

static std::string joined_of(std::initializer_list<std::string> tags) {
    return joined(std::vector<std::string>(tags));
}

static void test_fleet_models(testing & t) {
    // the live fleet: Qwen3.8-27B-Q4_K_M, 27.3B params, text input only
    {
        const auto got = pool::derive_pool_tags("Qwen3.8-27B-Q4_K_M", 27320697856, "Q4_K - Medium", false);
        t.assert_equal("27B rungs", joined_of({
                "pool-text",
                "pool-text-md",
                "pool-text-qwen",
                "pool-text-qwen-md",
                "pool-text-qwen3.8",
                "pool-text-qwen3.8-md",
                "pool-text-qwen3.8-27b",
                "pool-text-qwen3.8-27b-q4",
            }),
            joined(got));
    }
    // Qwen-Drive-1.0-4B-Q5_K_M, 4.2B params, image input -> both queues
    {
        const auto got = pool::derive_pool_tags("Qwen-Drive-1.0-4B-Q5_K_M", 4205751296, "Q5_K - Medium", true);
        t.assert_true("4B: dual modality (16 rungs)", got.size() == 16);
        t.assert_true("4B: image-text rung",
            std::find(got.begin(), got.end(), "pool-image-text-qwen-drive-1.0-4b-q5") != got.end());
        t.assert_true("4B: text rung",
            std::find(got.begin(), got.end(), "pool-text-qwen-drive-1.0-4b-q5") != got.end());
        t.assert_true("4B: xs band from 4.2B",
            std::find(got.begin(), got.end(), "pool-text-xs") != got.end());
    }
    // gemma: the MoE "A4B" token must not be read as the size; "4" is the generation
    {
        const auto got = pool::derive_pool_tags("gemma-4-26B-A4B-it-UD-Q6_K", 0, "Q6_K - Medium", false);
        t.assert_equal("gemma rungs", joined_of({
                "pool-text",
                "pool-text-md",
                "pool-text-gemma",
                "pool-text-gemma-md",
                "pool-text-gemma4",
                "pool-text-gemma4-md",
                "pool-text-gemma4-26b",
                "pool-text-gemma4-26b-q6",
            }),
            joined(got));
    }
}

static void test_edge_cases(testing & t) {
    // no quant token: no quant rung
    {
        const auto got = pool::derive_pool_tags("Llama-3.3-70B-Instruct", 70000000000, "", false);
        t.assert_equal("llama rungs", joined_of({
                "pool-text",
                "pool-text-lg",
                "pool-text-llama",
                "pool-text-llama-lg",
                "pool-text-llama3.3",
                "pool-text-llama3.3-lg",
                "pool-text-llama3.3-70b",
            }),
            joined(got));
    }
    // no size token: no generation rung, band still from the parameter count
    {
        const auto got = pool::derive_pool_tags("my-custom", 12000000000, "", false);
        t.assert_equal("unnamed rungs", joined_of({
                "pool-text",
                "pool-text-sm",
                "pool-text-my",
                "pool-text-my-sm",
            }),
            joined(got));
    }
    // no alias at all: only the physical rungs
    {
        const auto got = pool::derive_pool_tags("", 35000000000, "Q4_K - Medium", false);
        t.assert_equal("aliasless rungs", joined_of({ "pool-text", "pool-text-md" }), joined(got));
    }
    // owner decision 1: pool-text-qwen-md must cover 27B and a future 35B
    {
        const auto a = pool::derive_pool_tags("Qwen3.8-27B-Q4_K_M", 27320697856, "Q4_K - Medium", false);
        const auto b = pool::derive_pool_tags("Qwen3.8-35B-Q4_K_M", 35000000000, "Q4_K - Medium", false);
        t.assert_true("band rung shared: 27B",
            std::find(a.begin(), a.end(), "pool-text-qwen-md") != a.end());
        t.assert_true("band rung shared: 35B",
            std::find(b.begin(), b.end(), "pool-text-qwen-md") != b.end());
        t.assert_true("35B own rung",
            std::find(b.begin(), b.end(), "pool-text-qwen3.8-35b") != b.end());
    }
    // the quant fallback comes from the file type when the alias has no quant token
    {
        const auto got = pool::derive_pool_tags("Qwen3.8-27B", 27320697856, "Q4_K - Medium", false);
        t.assert_true("ftype quant fallback",
            std::find(got.begin(), got.end(), "pool-text-qwen3.8-27b-q4") != got.end());
    }
    // no n_params: the band falls back to the size number
    {
        const auto got = pool::derive_pool_tags("Qwen3.8-27B-Q4_K_M", 0, "", false);
        t.assert_true("size-number band",
            std::find(got.begin(), got.end(), "pool-text-qwen3.8-md") != got.end());
    }
}

static void test_selection(testing & t) {
    pool::pool_local_member small; small.footprint = 3000000000; small.n_ctx = 32768;
    pool::pool_local_member big;   big.footprint   = 16800000000; big.n_ctx = 262144;
    pool::pool_local_member unknown; unknown.footprint = 0;      unknown.n_ctx = 262144;
    t.assert_true("small beats big", pool::member_better(small, big, 1024));
    t.assert_true("big does not beat small", !pool::member_better(big, small, 1024));
    t.assert_true("known beats unknown", pool::member_better(small, unknown, 1024));
    t.assert_true("unknown loses to known", !pool::member_better(unknown, small, 1024));
    // equal footprints: most headroom over the estimate wins
    pool::pool_local_member a; a.footprint = 5; a.n_ctx = 1024;
    pool::pool_local_member b; b.footprint = 5; b.n_ctx = 8192;
    t.assert_true("tie: headroom decides", pool::member_better(b, a, 512));
}

// WS-28: the session priority must not perturb the continuity key or the
// request id. the strip is byte-faithful, so a body carrying a priority hashes
// identically to the same body without one, whatever position the key is in.
static void test_priority_strip(testing & t) {
    const std::string base =
        R"({"model":"m","messages":[{"role":"user","content":"hi"}],"stream":false})";
    // the same body with the priority key moved to each position
    const std::string pri_first =
        R"({"priority":-100,"model":"m","messages":[{"role":"user","content":"hi"}],"stream":false})";
    const std::string pri_mid =
        R"({"model":"m","messages":[{"role":"user","content":"hi"}],"priority":-100,"stream":false})";
    const std::string pri_last =
        R"({"model":"m","messages":[{"role":"user","content":"hi"}],"stream":false,"priority":-100})";
    const std::string pri_spaced =
        R"({"model":"m","messages":[{"role":"user","content":"hi"}],"priority": -100,"stream":false})";

    // the regression (PA-QW F2): identical hashes whether or not priority is
    // present, in any position, with or without whitespace after the colon
    t.assert_equal("conv_key: priority first", pool::pool_conv_key(pri_first), pool::pool_conv_key(base));
    t.assert_equal("conv_key: priority middle", pool::pool_conv_key(pri_mid), pool::pool_conv_key(base));
    t.assert_equal("conv_key: priority last", pool::pool_conv_key(pri_last), pool::pool_conv_key(base));
    t.assert_equal("conv_key: priority spaced", pool::pool_conv_key(pri_spaced), pool::pool_conv_key(base));
    t.assert_equal("request_id: priority first", pool::pool_request_id(pri_first), pool::pool_request_id(base));
    t.assert_equal("request_id: priority middle", pool::pool_request_id(pri_mid), pool::pool_request_id(base));
    t.assert_equal("request_id: priority last", pool::pool_request_id(pri_last), pool::pool_request_id(base));
    t.assert_equal("request_id: priority spaced", pool::pool_request_id(pri_spaced), pool::pool_request_id(base));

    // priority first with a space after the following comma: the forward-comma
    // branch must drop that whitespace too (PA-B-ROT-1, guards the F6 fix)
    const std::string pri_first_comma_spaced =
        R"({"priority":-100, "model":"m","messages":[{"role":"user","content":"hi"}],"stream":false})";
    t.assert_equal("conv_key: priority first comma-spaced", pool::pool_conv_key(pri_first_comma_spaced), pool::pool_conv_key(base));
    t.assert_equal("request_id: priority first comma-spaced", pool::pool_request_id(pri_first_comma_spaced), pool::pool_request_id(base));

    // the strip is targeted, not a blanket: a genuinely different body still
    // hashes differently
    const std::string other =
        R"({"model":"n","messages":[{"role":"user","content":"hi"}],"stream":false})";
    t.assert_true("different body -> different conv_key", pool::pool_conv_key(pri_first) != pool::pool_conv_key(other));

    // a nested "priority" (inside a message) is message content, not the
    // session key: it must NOT be stripped
    const std::string nested =
        R"({"model":"m","messages":[{"role":"user","content":"hi","priority":-100}]})";
    const std::string nested_bare =
        R"({"model":"m","messages":[{"role":"user","content":"hi"}]})";
    t.assert_true("nested priority not stripped", pool::pool_conv_key(nested) != pool::pool_conv_key(nested_bare));

    // a non-integer priority is out of contract and left alone
    const std::string frac = R"({"model":"m","priority":3.5,"messages":[]})";
    const std::string frac_bare = R"({"model":"m","messages":[]})";
    t.assert_true("non-integer priority not stripped", pool::pool_conv_key(frac) != pool::pool_conv_key(frac_bare));

    // a bare '-' with no digits is not a clean integer either: not stripped
    // (the PA-B-COR F1 regression: it used to satisfy the empty-value check)
    t.assert_true("bare minus not stripped",
        pool::pool_conv_key(R"({"priority":-,"model":"m"})") != pool::pool_conv_key(R"({"model":"m"})"));

    // "priority" as a string value is not a key (not followed by ':'). when it
    // precedes the real key, only the key is stripped and the value survives
    const std::string strval_before_key = R"({"note":"priority","priority":-100})";
    const std::string strval_only = R"({"note":"priority"})";
    t.assert_equal("string-value priority preserved, key stripped",
        pool::pool_conv_key(strval_before_key), pool::pool_conv_key(strval_only));

    // sole key: priority is the only member; the fall-through drops the token
    t.assert_equal("conv_key: sole priority", pool::pool_conv_key(R"({"priority":-100})"), pool::pool_conv_key("{}"));
    t.assert_equal("request_id: sole priority", pool::pool_request_id(R"({"priority":-100})"), pool::pool_request_id("{}"));
}

int main() {
    testing t(std::cout);
    t.verbose = true;

    t.test("identity rungs: the fleet", test_fleet_models);
    t.test("identity rungs: edge cases", test_edge_cases);
    t.test("fastest-first selection", test_selection);
    t.test("WS-28 priority strip", test_priority_strip);

    return t.summary();
}
