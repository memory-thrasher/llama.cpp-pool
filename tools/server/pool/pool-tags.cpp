#include "pool-tags.h"

#include <algorithm>
#include <cctype>
#include <regex>

namespace pool {

namespace {

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

std::vector<std::string> split_dash(const std::string & s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == '-') {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) {
        out.push_back(cur);
    }
    return out;
}

std::string join_dash(const std::vector<std::string> & parts) {
    std::string out;
    for (size_t i = 0; i < parts.size(); i++) {
        if (i) {
            out += "-";
        }
        out += parts[i];
    }
    return out;
}

// size band of a parameter count in billions; the bounds are shared with the
// coordinator's classes catalog (xs < 10 < sm < 25 < md < 60 < lg < 250 <
// xl < 1500 < 2xl)
std::string band_of_billion(double b) {
    if (b < 10)   return "xs";
    if (b < 25)   return "sm";
    if (b < 60)   return "md";
    if (b < 250)  return "lg";
    if (b < 1500) return "xl";
    return "2xl";
}

// the identity a model's alias carries; the conservative parts (gen/quant)
// are only taken when the size token anchors them
struct identity {
    std::string family;
    std::string gen;    // "" when not derivable
    std::string size;   // "27b" / ""
    std::string band;   // "xs".."2xl" / ""
    std::string quant;  // "q4" / "f16" / ""
};

identity parse_identity(const std::string & alias, uint64_t n_params) {
    identity id;
    if (n_params > 0) {
        id.band = band_of_billion((double) n_params / 1e9);
    }
    auto tokens = split_dash(alias);
    if (tokens.empty()) {
        return id;
    }

    // the first token is the family, optionally with the generation glued
    // after the first digit: "Qwen3.8" -> family qwen, generation 3.8 (the
    // generation may itself contain dots; the digit is the boundary)
    const std::string first = to_lower(tokens[0]);
    size_t digit = first.size();
    for (size_t i = 0; i < first.size(); i++) {
        if (std::isdigit((unsigned char) first[i])) {
            digit = i;
            break;
        }
    }
    id.family = first.substr(0, digit);
    const std::string gen_prefix = digit < first.size() ? first.substr(digit) : "";
    if (id.family.empty()) {
        return id; // the band (from the parameter count) already stands
    }

    // size token: the first <N>B (27B, 4.2B). "A4B" (MoE active params) starts
    // with a letter and must not match
    static const std::regex re_size(R"regex(^(\d+(?:\.\d+)?)[Bb]$)regex");
    std::smatch ms;
    size_t size_idx = 0;
    for (size_t i = 1; i < tokens.size(); i++) {
        if (std::regex_match(tokens[i], ms, re_size)) {
            size_idx = i;
            id.size = ms[1].str() + "b";
            break;
        }
    }
    if (!id.size.empty()) {
        for (auto & c : id.size) {
            c = (char) std::tolower((unsigned char) c);
        }
    }

    if (size_idx) {
        std::vector<std::string> gen_tokens;
        if (!gen_prefix.empty()) {
            gen_tokens.push_back(gen_prefix);
        }
        for (size_t i = 1; i < size_idx; i++) {
            gen_tokens.push_back(to_lower(tokens[i]));
        }
        id.gen = join_dash(gen_tokens);

        // quant token after the size: Q4_K_M, IQ2_XXS, ... -> the coarse family
        static const std::regex re_q(R"regex(^I?Q(\d))regex");
        for (size_t i = size_idx + 1; i < tokens.size(); i++) {
            std::smatch mq;
            if (std::regex_search(tokens[i], mq, re_q)) {
                id.quant = "q" + mq[1].str();
                break;
            }
        }
        if (id.quant.empty()) {
            for (size_t i = size_idx + 1; i < tokens.size(); i++) {
                const std::string t = to_lower(tokens[i]);
                if (t == "f16")  { id.quant = "f16";  break; }
                if (t == "bf16") { id.quant = "bf16"; break; }
                if (t == "f32")  { id.quant = "f32";  break; }
            }
        }
        // band from the size number when the parameter count is unknown
        if (n_params == 0) {
            try {
                id.band = band_of_billion(std::stod(ms[1].str()));
            } catch (const std::exception &) {
                // malformed number: no band
            }
        }
    }
    return id;
}

} // namespace

std::vector<std::string> derive_pool_tags(
        const std::string & alias,
        uint64_t n_params,
        const std::string & ftype,
        bool image_input) {
    identity id = parse_identity(alias, n_params);

    // quant fallback from the child's file type: "Q4_K - Medium" -> q4
    if (id.quant.empty() && !ftype.empty()) {
        const std::string first = ftype.substr(0, ftype.find(' '));
        static const std::regex re_q(R"regex(^I?Q(\d))regex");
        std::smatch mq;
        if (std::regex_search(first, mq, re_q)) {
            id.quant = "q" + mq[1].str();
        } else {
            const std::string f = to_lower(first);
            if (f == "f16")  { id.quant = "f16"; }
            if (f == "bf16") { id.quant = "bf16"; }
            if (f == "f32")  { id.quant = "f32"; }
        }
    }

    // the family-generation segment: a digit-leading generation glues to the
    // family (qwen3.8, gemma4), otherwise it is dash-joined (qwen-drive-1.0)
    std::string seg = id.family;
    if (!id.gen.empty()) {
        seg += (!std::isdigit((unsigned char) id.gen[0]) ? "-" : "") + id.gen;
    }

    // modality: text always; image-text added (not replaced) when the model
    // natively takes image input, so a vision model sits in both queues
    std::vector<std::string> modalities = { "text" };
    if (image_input) {
        modalities.push_back("image-text");
    }

    std::vector<std::string> out;
    for (const auto & mod : modalities) {
        std::vector<std::string> rungs;
        rungs.push_back(""); // pool-<modality>
        if (!id.band.empty()) {
            rungs.push_back(id.band);
        }
        if (!id.family.empty()) {
            rungs.push_back(id.family);
            if (!id.band.empty()) {
                rungs.push_back(id.family + "-" + id.band);
            }
            if (seg != id.family) {
                rungs.push_back(seg);
                if (!id.band.empty()) {
                    rungs.push_back(seg + "-" + id.band);
                }
                if (!id.size.empty()) {
                    rungs.push_back(seg + "-" + id.size);
                    if (!id.quant.empty()) {
                        rungs.push_back(seg + "-" + id.size + "-" + id.quant);
                    }
                }
            }
        }
        for (const auto & rung : rungs) {
            out.push_back("pool-" + mod + (rung.empty() ? "" : "-" + rung));
        }
    }
    return out;
}

} // namespace pool
