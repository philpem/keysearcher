/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Standalone CUDA diagnostic command. Candidate-source parsing, presentation
 * and expensive regression commands live here rather than in the worker.
 */
#include "internal.hpp"
#include "diagnostic_cli.hpp"

#include <cerrno>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace keysearcher::cuda {
namespace {
Target diagnostic_target = kHistoricalTarget;

class CandidateSource {
public:
    virtual ~CandidateSource() {}
    virtual bool next(uint8_t key[7]) = 0;
    virtual uint64_t total() const { return 0; }   /* 0 means unknown */
    virtual uint64_t skipped() const { return 0; }
};

/* Enumerate every seven-byte palindrome exactly once.  The independent
 * bytes occupy key positions 0 through 3 in little-endian counter order;
 * positions 4 through 6 mirror positions 2 through 0. */
class PalindromeSource : public CandidateSource {
public:
    bool next(uint8_t key[7]) override
    {
        if (index_ >= total())
            return false;

        uint32_t value = (uint32_t)index_++;
        key[0] = (uint8_t)(value >> 0);
        key[1] = (uint8_t)(value >> 8);
        key[2] = (uint8_t)(value >> 16);
        key[3] = (uint8_t)(value >> 24);
        key[4] = key[2];
        key[5] = key[1];
        key[6] = key[0];
        return true;
    }

    uint64_t total() const override { return UINT64_C(1) << 32; }

private:
    uint64_t index_ = 0;
};

static void add_charset(std::vector<uint8_t> &dst, const char *s)
{
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        dst.push_back(*p);
}

static void add_range(std::vector<uint8_t> &dst, int first, int last)
{
    for (int c = first; c <= last; c++)
        dst.push_back((uint8_t)c);
}

/* Parse a mask such as "ABC?d?d?d?d" into exactly seven byte positions.
 * Supported tokens:
 *   ?l lowercase, ?u uppercase, ?d digit, ?a lower+digit,
 *   ?A upper+digit, ?m mixed alnum, ?h lower hex, ?H upper hex,
 *   ?p printable ASCII, ?s symbols, ?b any byte, ?? literal '?',
 *   \xNN one byte, \\ literal backslash.
 * Literal characters are copied as single bytes. */
class MaskSource : public CandidateSource {
public:
    explicit MaskSource(const char *pattern)
    {
        build_positions(pattern);
        total_ = 1;
        for (size_t i = 0; i < positions_.size(); i++) {
            uint64_t n = positions_[i].size();
            if (total_ > UINT64_MAX / n)
                throw std::runtime_error("mask keyspace overflows 64 bits");
            total_ *= n;
        }
    }

    bool next(uint8_t key[7]) override
    {
        if (index_ >= total_)
            return false;

        uint64_t v = index_++;
        for (int p = 6; p >= 0; p--) {
            const std::vector<uint8_t> &pos = positions_[(size_t)p];
            key[p] = pos[(size_t)(v % pos.size())];
            v /= pos.size();
        }
        return true;
    }

    uint64_t total() const override { return total_; }

    const std::vector<std::vector<uint8_t>> &positions() const
    {
        return positions_;
    }

private:
    std::vector<std::vector<uint8_t>> positions_;
    uint64_t total_ = 0;
    uint64_t index_ = 0;

    void append_literal(uint8_t c)
    {
        if (positions_.size() >= 7)
            throw std::runtime_error("mask produces more than seven bytes");
        positions_.push_back(std::vector<uint8_t>(1, c));
    }

    void append_charset(const std::vector<uint8_t> &chars)
    {
        if (positions_.size() >= 7)
            throw std::runtime_error("mask produces more than seven bytes");
        if (chars.empty())
            throw std::runtime_error("empty mask character set");
        positions_.push_back(chars);
    }

    void build_positions(const char *pattern)
    {
        for (const char *p = pattern; *p; p++) {
            if (*p != '?' && *p != '\\') {
                append_literal((uint8_t)*p);
                continue;
            }

            if (*p == '\\') {
                if (p[1] == '\\' || p[1] == '?') {
                    append_literal((uint8_t)p[1]);
                    p++;
                    continue;
                }
                if (p[1] != 'x' || !isxdigit((unsigned char)p[2]) ||
                    !isxdigit((unsigned char)p[3]))
                    throw std::runtime_error(
                        "mask escape must be \\\\, \\? or \\xNN");
                char hex[3] = {p[2], p[3], 0};
                append_literal((uint8_t)strtoul(hex, NULL, 16));
                p += 3;
                continue;
            }

            /* *p == '?' */
            char token = p[1];
            if (token == 0)
                throw std::runtime_error("mask ends with a lone '?'");
            std::vector<uint8_t> chars;
            switch (token) {
            case '?':
                append_literal('?');
                break;
            case 'l':
                add_charset(chars, "abcdefghijklmnopqrstuvwxyz");
                append_charset(chars);
                break;
            case 'u':
                add_charset(chars, "ABCDEFGHIJKLMNOPQRSTUVWXYZ");
                append_charset(chars);
                break;
            case 'd':
                add_charset(chars, "0123456789");
                append_charset(chars);
                break;
            case 'a':
                add_charset(chars, "abcdefghijklmnopqrstuvwxyz0123456789");
                append_charset(chars);
                break;
            case 'A':
                add_charset(chars, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789");
                append_charset(chars);
                break;
            case 'm':
                add_charset(chars,
                    "abcdefghijklmnopqrstuvwxyz"
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    "0123456789");
                append_charset(chars);
                break;
            case 'h':
                add_charset(chars, "0123456789abcdef");
                append_charset(chars);
                break;
            case 'H':
                add_charset(chars, "0123456789ABCDEF");
                append_charset(chars);
                break;
            case 'p':
                add_range(chars, 0x20, 0x7E);
                append_charset(chars);
                break;
            case 's':
                add_range(chars, 0x20, 0x2F);
                add_range(chars, 0x3A, 0x40);
                add_range(chars, 0x5B, 0x60);
                add_range(chars, 0x7B, 0x7E);
                append_charset(chars);
                break;
            case 'b':
                add_range(chars, 0x00, 0xFF);
                append_charset(chars);
                break;
            default:
                throw std::runtime_error(
                    "unknown mask token ?" + std::string(1, token));
            }
            p++;
        }

        if (positions_.size() != 7)
            throw std::runtime_error("mask must produce exactly seven bytes");
    }
};

static bool parse_hex_key(const std::string &line, uint8_t key[7])
{
    std::string s;
    for (size_t i = 0; i < line.size(); i++) {
        unsigned char c = (unsigned char)line[i];
        if (isspace(c) || c == ':' || c == '-')
            continue;
        s.push_back((char)c);
    }
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
        s.erase(0, 2);
    if (s.size() != 14)
        return false;

    for (std::size_t i = 0; i < 7; ++i) {
        const std::size_t digit_offset = i * 2;
        if (!isxdigit((unsigned char)s[digit_offset]) ||
            !isxdigit((unsigned char)s[digit_offset + 1]))
            return false;
        char hex[3] = {s[digit_offset], s[digit_offset + 1], 0};
        key[i] = (uint8_t)strtoul(hex, NULL, 16);
    }
    return true;
}

/* Read either raw seven-byte lines or hexadecimal lines.  Raw mode is for
 * generated password lists; hex mode is for arbitrary binary keys. */
class DictionarySource : public CandidateSource {
public:
    DictionarySource(const char *path, bool hex)
        : in_(path, std::ios::binary), hex_(hex)
    {
        if (!in_)
            throw std::runtime_error(std::string("cannot open ") + path);
    }

    bool next(uint8_t key[7]) override
    {
        std::string line;
        while (std::getline(in_, line)) {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();

            if (hex_) {
                if (parse_hex_key(line, key))
                    return true;
                skipped_++;
                continue;
            }

            if (line.size() == 7) {
                memcpy(key, line.data(), 7);
                return true;
            }
            skipped_++;
        }
        return false;
    }

    uint64_t skipped() const override { return skipped_; }

private:
    std::ifstream in_;
    bool hex_;
    uint64_t skipped_ = 0;
};

void print_key(const std::uint8_t key[7])
{
    for (int index = 0; index < 7; ++index) std::printf("%02X ", key[index]);
    std::putchar('"');
    for (int index = 0; index < 7; ++index)
        std::putchar(std::isprint(key[index]) ? key[index] : '.');
    std::putchar('"');
}

int search_source(CandidateSource& source, std::uint64_t limit,
                  const char* label, int show)
{
    constexpr std::size_t kChunkCapacity = 1U << 22;
    std::vector<std::uint8_t> host_keys(kChunkCapacity * 8);
    std::uint8_t key[7];
    std::uint64_t tested = 0;
    if (show > 0) {
        for (int index = 0; index < show && source.next(key); ++index) {
            print_key(key);
            std::printf("  #%llu\n", static_cast<unsigned long long>(index));
        }
        return 0;
    }
    const auto start = std::chrono::steady_clock::now();
    KeyChunkMatch match;
    while (limit == 0 || tested < limit) {
        std::size_t wanted = kChunkCapacity;
        if (limit != 0 && limit - tested < wanted)
            wanted = static_cast<std::size_t>(limit - tested);
        std::size_t count = 0;
        while (count < wanted && source.next(key)) {
            std::memcpy(&host_keys[count * 8], key, 7);
            host_keys[count * 8 + 7] = 0;
            ++count;
        }
        if (count == 0) break;
        match = search_key_chunk(host_keys.data(), count, tested,
                                 diagnostic_target);
        tested += count;
        if (match.found) break;
    }
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    std::printf("%s: %llu tested in %.3f s (%.0f candidates/s)\n", label,
                static_cast<unsigned long long>(tested), seconds,
                seconds > 0.0 ? static_cast<double>(tested) / seconds : 0.0);
    if (match.found) {
        std::printf("MATCH at index %llu (0x%llx): ",
                    static_cast<unsigned long long>(match.index),
                    static_cast<unsigned long long>(match.index));
        print_key(match.key);
        std::printf("\n");
    } else {
        std::printf("no match\n");
    }
    if (source.skipped() != 0)
        std::fprintf(stderr, "skipped %llu invalid dictionary lines\n",
                     static_cast<unsigned long long>(source.skipped()));
    return match.found ? 0 : 1;
}

static uint64_t parse_u64(const char *text, const char *description)
{
    if (text[0] == '\0' || text[0] == '-')
        throw std::runtime_error(std::string("bad ") + description);

    errno = 0;
    char *end = NULL;
    unsigned long long value = strtoull(text, &end, 0);
    if (errno == ERANGE || end == text || *end != '\0')
        throw std::runtime_error(std::string("bad ") + description);
    return (uint64_t)value;
}

static unsigned parse_hex_digit(char value)
{
    if (value >= '0' && value <= '9')
        return (unsigned)(value - '0');
    if (value >= 'a' && value <= 'f')
        return (unsigned)(value - 'a' + 10);
    if (value >= 'A' && value <= 'F')
        return (unsigned)(value - 'A' + 10);
    throw std::runtime_error("target must contain exactly 16 hexadecimal digits");
}

static void parse_target(const char *text)
{
    if (strlen(text) != 16)
        throw std::runtime_error("target must contain exactly 16 hexadecimal digits");
    for (unsigned byte = 0; byte < diagnostic_target.size(); byte++) {
        diagnostic_target[byte] = (uint8_t)(
            (parse_hex_digit(text[byte * 2]) << 4) |
            parse_hex_digit(text[byte * 2 + 1]));
    }
}

static void parse_limit_show(int argc, char **argv, int first,
                             uint64_t *limit, int *show)
{
    for (int i = first; i < argc; i++) {
        if (strcmp(argv[i], "--limit") == 0 && i + 1 < argc) {
            *limit = parse_u64(argv[++i], "--limit value");
        } else if (strcmp(argv[i], "--target") == 0 && i + 1 < argc) {
            parse_target(argv[++i]);
        } else if (strcmp(argv[i], "--show") == 0 && i + 1 < argc) {
            errno = 0;
            char *end = NULL;
            long value = strtol(argv[++i], &end, 0);
            if (errno == ERANGE || end == argv[i] || *end ||
                value < 0 || value > INT_MAX)
                throw std::runtime_error("bad --show value");
            *show = (int)value;
        } else {
            throw std::runtime_error("unknown option " + std::string(argv[i]));
        }
    }
}

int run_cuda_fibre_cli_impl(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s --test k0..k6 | --bench N | --search START N\n"
                "       %s --fibre-bench N | --scalar-fibre-bench N\n"
                "       %s --fibre-validate N [START]\n"
                "       %s --bitslice-fibre-validate N\n"
                "       %s --fibre-search START_GROUP GROUPS [--limit N] "
                "[--target HEX16]\n"
                "       %s --scalar-fibre-search START_GROUP GROUPS "
                "[--limit N] [--target HEX16]\n"
                "       %s --keys FILE | --hex-keys FILE\n"
                "       %s --mask PATTERN [--limit N] [--show N]\n"
                "       %s --fibre-mask PATTERN [--limit N]\n"
                "       %s --scalar-fibre-mask PATTERN [--limit N]\n"
                "       %s --palindrome [--limit N] [--show N]\n",
                argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0],
                argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }

    initialize_cuda_context(0);

    if (strcmp(argv[1], "--test") == 0 && argc == 9) {
        std::uint8_t key[7];
        std::uint8_t output[8];
        for (int index = 0; index < 7; ++index) {
            key[index] = static_cast<std::uint8_t>(
                std::strtoul(argv[2 + index], nullptr, 16));
        }
        transform_key(key, output);
        for (int index = 0; index < 8; ++index) {
            std::printf("%02X%c", output[index], index == 7 ? '\n' : ' ');
        }
        return 0;
    }

    if (strcmp(argv[1], "--mask") == 0) {
        if (argc < 3) {
            fprintf(stderr, "usage: %s --mask PATTERN [--limit N] [--show N]\n",
                    argv[0]);
            return 2;
        }
        uint64_t limit = 0;
        int show = 0;
        try {
            MaskSource source(argv[2]);
            parse_limit_show(argc, argv, 3, &limit, &show);
            return search_source(source, limit, "mask", show);
        } catch (const std::exception &e) {
            fprintf(stderr, "mask: %s\n", e.what());
            return 2;
        }
    }

    if (strcmp(argv[1], "--fibre-mask") == 0 ||
        strcmp(argv[1], "--scalar-fibre-mask") == 0) {
        FibreKernel kernel = strcmp(argv[1], "--fibre-mask") == 0
            ? FibreKernel::word_bitsliced : FibreKernel::scalar;
        if (argc < 3) {
            fprintf(stderr, "usage: %s %s PATTERN [--limit N]\n",
                    argv[0], argv[1]);
            return 2;
        }
        uint64_t limit = 0;
        int show = 0;
        try {
            MaskSource source(argv[2]);
            parse_limit_show(argc, argv, 3, &limit, &show);
            if (show != 0)
                throw std::runtime_error("--show is not supported in fibre order");
            FibreDomain domain = build_fibre_domain(source.positions());
            const SearchResult result = search_fibres(
                                 domain, 0, domain.group_count, limit,
                                 diagnostic_target,
                                 kernel == FibreKernel::word_bitsliced
                                     ? "fibre-mask" : "scalar-fibre-mask",
                                 kernel, SearchOutput::progress);
            return result.candidates_found != 0 ? 0 : 1;
        } catch (const std::exception &e) {
            fprintf(stderr, "%s: %s\n", argv[1] + 2, e.what());
            return 2;
        }
    }

    if (strcmp(argv[1], "--palindrome") == 0) {
        uint64_t limit = 0;
        int show = 0;
        try {
            PalindromeSource source;
            parse_limit_show(argc, argv, 2, &limit, &show);
            return search_source(source, limit, "palindrome", show);
        } catch (const std::exception &e) {
            fprintf(stderr, "palindrome: %s\n", e.what());
            return 2;
        }
    }

    if (strcmp(argv[1], "--keys") == 0 ||
        strcmp(argv[1], "--hex-keys") == 0) {
        if (argc < 3) {
            fprintf(stderr, "usage: %s %s FILE [--limit N] [--show N]\n",
                    argv[0], argv[1]);
            return 2;
        }
        bool hex = strcmp(argv[1], "--hex-keys") == 0;
        uint64_t limit = 0;
        int show = 0;
        try {
            DictionarySource source(argv[2], hex);
            parse_limit_show(argc, argv, 3, &limit, &show);
            return search_source(source, limit,
                                 hex ? "hex-keys" : "keys", show);
        } catch (const std::exception &e) {
            fprintf(stderr, "dictionary: %s\n", e.what());
            return 2;
        }
    }

    if ((std::strcmp(argv[1], "--bench") == 0 && argc == 3) ||
        (std::strcmp(argv[1], "--search") == 0 && argc == 4)) {
        const bool benchmark = std::strcmp(argv[1], "--bench") == 0;
        const std::uint64_t start = benchmark
            ? 0 : std::strtoull(argv[2], nullptr, 0);
        const std::uint64_t count = std::strtoull(
            argv[benchmark ? 2 : 3], nullptr, 0);
        return search_counter(start, count, diagnostic_target);
    }

    if (strcmp(argv[1], "--fibre-validate") == 0 &&
        (argc == 3 || argc == 4)) {
        try {
            uint64_t count = parse_u64(argv[2], "fibre validation count");
            uint64_t start = argc == 4
                ? parse_u64(argv[3], "fibre validation start") : 0;
            if (count == 0)
                throw std::runtime_error(
                    "fibre validation count must be non-zero");
            if (start >= (UINT64_C(1) << 56) ||
                count > (UINT64_C(1) << 56) - start)
                throw std::runtime_error(
                    "fibre validation range exceeds 56 bits");
            return validate_scalar_fibres(start, count);
        } catch (const std::exception &e) {
            fprintf(stderr, "fibre-validate: %s\n", e.what());
            return 2;
        }
    }

    if (strcmp(argv[1], "--bitslice-fibre-validate") == 0 && argc == 3) {
        try {
            uint64_t count = parse_u64(
                argv[2], "bitslice fibre validation count");
            return validate_bitsliced_fibres(count);
        } catch (const std::exception &e) {
            fprintf(stderr, "bitslice-fibre-validate: %s\n", e.what());
            return 2;
        }
    }

    if ((strcmp(argv[1], "--fibre-bench") == 0 ||
         strcmp(argv[1], "--scalar-fibre-bench") == 0) && argc == 3) {
        FibreKernel kernel = strcmp(argv[1], "--fibre-bench") == 0
            ? FibreKernel::word_bitsliced : FibreKernel::scalar;
        try {
            uint64_t count = parse_u64(argv[2], "fibre benchmark count");
            if (count == 0)
                throw std::runtime_error(
                    "fibre benchmark count must be non-zero");
            FibreDomain domain = build_fibre_domain(full_byte_positions());
            uint64_t first_group = canonical_group_number(255, 255, 255, 0);
            (void)search_fibres(domain, first_group,
                                 domain.group_count - first_group, count,
                                 diagnostic_target,
                                 kernel == FibreKernel::word_bitsliced
                                     ? "fibre-bench" : "scalar-fibre-bench",
                                 kernel, SearchOutput::progress);
            return 0;
        } catch (const std::exception &e) {
            fprintf(stderr, "%s: %s\n", argv[1] + 2, e.what());
            return 2;
        }
    }

    if (strcmp(argv[1], "--fibre-search") == 0 ||
        strcmp(argv[1], "--scalar-fibre-search") == 0) {
        FibreKernel kernel = strcmp(argv[1], "--fibre-search") == 0
            ? FibreKernel::word_bitsliced : FibreKernel::scalar;
        if (argc < 4) {
            fprintf(stderr,
                    "usage: %s --fibre-search START_GROUP GROUPS [--limit N] "
                    "[--target HEX16]\n",
                    argv[0]);
            return 2;
        }
        uint64_t limit = 0;
        int show = 0;
        try {
            uint64_t first_group =
                parse_u64(argv[2], "first fibre group");
            uint64_t group_count =
                parse_u64(argv[3], "fibre group count");
            parse_limit_show(argc, argv, 4, &limit, &show);
            if (show != 0)
                throw std::runtime_error("--show is not supported in fibre order");
            FibreDomain domain = build_fibre_domain(full_byte_positions());
            const SearchResult result = search_fibres(
                                 domain, first_group, group_count, limit,
                                 diagnostic_target,
                                 kernel == FibreKernel::word_bitsliced
                                     ? "fibre-search" : "scalar-fibre-search",
                                 kernel, SearchOutput::progress);
            return result.candidates_found != 0 ? 0 : 1;
        } catch (const std::exception &e) {
            fprintf(stderr, "%s: %s\n", argv[1] + 2, e.what());
            return 2;
        }
    }

    fprintf(stderr, "bad arguments\n");
    return 2;
}

}  // namespace
}  // namespace keysearcher::cuda

int keysearcher::run_cuda_fibre_cli(int argc, char** argv)
{
    return cuda::run_cuda_fibre_cli_impl(argc, argv);
}
