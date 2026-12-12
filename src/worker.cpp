/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Linux CPU worker for the CMD05 control plane. It owns a durable anonymous
 * identity, performs a representative benchmark, leases one work unit at a time,
 * reports candidates immediately and submits immutable completion evidence.
 * Network requests are outbound HTTPS (or local HTTP for development) and use
 * bounded response buffers with strict status and response-field checks.
 */
#include <keysearcher/cpu_search.hpp>

#include <curl/curl.h>
#include <fcntl.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

constexpr std::size_t kMaximumResponseBytes = 64U * 1024U;

struct Identity {
    std::string node_id;
    std::string executor_id;
    std::string credential;
};

struct HttpResponse {
    long status;
    std::string body;
};

struct Assignment {
    std::string id;
    std::uint64_t first_group;
    std::uint64_t end_group;
    std::uint64_t candidate_count;
    std::uint64_t heartbeat_interval_seconds;
    keysearcher::cmd05::Output target;
};

void secure_random(void* destination, std::size_t size)
{
    auto* bytes = static_cast<unsigned char*>(destination);
    std::size_t offset = 0;
    while (offset < size) {
        const ssize_t received = getrandom(bytes + offset, size - offset, 0);
        if (received < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("getrandom failed: ") +
                                     std::strerror(errno));
        }
        offset += static_cast<std::size_t>(received);
    }
}

std::string uuid_v4()
{
    std::array<unsigned char, 16> bytes{};
    secure_random(bytes.data(), bytes.size());
    bytes[6] = static_cast<unsigned char>((bytes[6] & 0x0FU) | 0x40U);
    bytes[8] = static_cast<unsigned char>((bytes[8] & 0x3FU) | 0x80U);
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (std::size_t index = 0; index < bytes.size(); ++index) {
        if (index == 4U || index == 6U || index == 8U || index == 10U) {
            output << '-';
        }
        output << std::setw(2) << static_cast<unsigned>(bytes[index]);
    }
    return output.str();
}

std::string base64url_credential()
{
    constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    std::array<unsigned char, 32> input{};
    secure_random(input.data(), input.size());
    std::string output;
    output.reserve(43);
    std::uint32_t accumulator = 0;
    unsigned bits = 0;
    for (const unsigned char byte : input) {
        accumulator = static_cast<std::uint32_t>((accumulator << 8U) | byte);
        bits += 8U;
        while (bits >= 6U) {
            bits -= 6U;
            output.push_back(alphabet[(accumulator >> bits) & 0x3FU]);
        }
    }
    if (bits != 0U) {
        output.push_back(alphabet[(accumulator << (6U - bits)) & 0x3FU]);
    }
    return output;
}

bool looks_like_uuid(std::string_view value)
{
    if (value.size() != 36U) {
        return false;
    }
    for (std::size_t index = 0; index < value.size(); ++index) {
        const bool separator =
            index == 8U || index == 13U || index == 18U || index == 23U;
        if ((separator && value[index] != '-') ||
            (!separator && std::isxdigit(static_cast<unsigned char>(value[index])) == 0)) {
            return false;
        }
    }
    return true;
}

Identity load_or_create_identity(const std::filesystem::path& path)
{
    if (std::filesystem::exists(path)) {
        struct stat metadata {};
        if (lstat(path.c_str(), &metadata) != 0) {
            throw std::runtime_error("cannot inspect identity file " +
                                     path.string() + ": " + std::strerror(errno));
        }
        if (!S_ISREG(metadata.st_mode) || (metadata.st_mode & 0077) != 0) {
            throw std::runtime_error(
                "identity file must be a regular file accessible only by its owner: " +
                path.string());
        }
        std::ifstream input(path);
        Identity identity;
        if (!std::getline(input, identity.node_id) ||
            !std::getline(input, identity.executor_id) ||
            !std::getline(input, identity.credential)) {
            throw std::runtime_error("identity file is incomplete: " + path.string());
        }
        if (!looks_like_uuid(identity.node_id) ||
            !looks_like_uuid(identity.executor_id) ||
            identity.credential.size() != 43U) {
            throw std::runtime_error("identity file contains invalid fields: " +
                                     path.string());
        }
        return identity;
    }

    const Identity identity{uuid_v4(), uuid_v4(), base64url_credential()};
    const std::string serialized = identity.node_id + "\n" + identity.executor_id +
                                   "\n" + identity.credential + "\n";
    const int descriptor = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW,
                                S_IRUSR | S_IWUSR);
    if (descriptor < 0) {
        throw std::runtime_error("cannot create identity file " + path.string() +
                                 ": " + std::strerror(errno));
    }
    std::size_t offset = 0;
    while (offset < serialized.size()) {
        const ssize_t written =
            write(descriptor, serialized.data() + offset, serialized.size() - offset);
        if (written < 0 && errno == EINTR) {
            continue;
        }
        if (written <= 0) {
            close(descriptor);
            throw std::runtime_error("cannot write identity file " + path.string());
        }
        offset += static_cast<std::size_t>(written);
    }
    if (close(descriptor) != 0) {
        throw std::runtime_error("cannot close identity file " + path.string());
    }
    return identity;
}

std::size_t append_response(char* data, std::size_t item_size, std::size_t count,
                            void* context)
{
    if (item_size != 0U && count > kMaximumResponseBytes / item_size) {
        return 0;
    }
    const std::size_t size = item_size * count;
    auto& body = *static_cast<std::string*>(context);
    if (size > kMaximumResponseBytes - body.size()) {
        return 0;
    }
    body.append(data, size);
    return size;
}

class CurlRuntime {
public:
    CurlRuntime()
    {
        const CURLcode result = curl_global_init(CURL_GLOBAL_DEFAULT);
        if (result != CURLE_OK) {
            throw std::runtime_error(std::string("curl initialization failed: ") +
                                     curl_easy_strerror(result));
        }
    }

    ~CurlRuntime()
    {
        curl_global_cleanup();
    }

    CurlRuntime(const CurlRuntime&) = delete;
    CurlRuntime& operator=(const CurlRuntime&) = delete;
};

class CurlHandle {
public:
    CurlHandle() : handle_(curl_easy_init())
    {
        if (handle_ == nullptr) {
            throw std::runtime_error("curl_easy_init failed");
        }
    }

    ~CurlHandle()
    {
        curl_easy_cleanup(handle_);
    }

    CURL* get() const
    {
        return handle_;
    }

    CurlHandle(const CurlHandle&) = delete;
    CurlHandle& operator=(const CurlHandle&) = delete;

private:
    CURL* handle_;
};

class HeaderList {
public:
    ~HeaderList()
    {
        curl_slist_free_all(headers_);
    }

    void append(const std::string& value)
    {
        curl_slist* extended = curl_slist_append(headers_, value.c_str());
        if (extended == nullptr) {
            throw std::runtime_error("cannot allocate HTTP request headers");
        }
        headers_ = extended;
    }

    curl_slist* get() const
    {
        return headers_;
    }

    HeaderList(const HeaderList&) = delete;
    HeaderList& operator=(const HeaderList&) = delete;
    HeaderList() = default;

private:
    curl_slist* headers_ = nullptr;
};

class HttpClient {
public:
    HttpClient(std::string server, Identity identity)
        : server_(std::move(server)), identity_(std::move(identity))
    {
        while (!server_.empty() && server_.back() == '/') {
            server_.pop_back();
        }
        const bool secure = server_.rfind("https://", 0) == 0;
        const bool local = server_.rfind("http://127.0.0.1", 0) == 0 ||
                           server_.rfind("http://localhost", 0) == 0;
        if (!secure && !local) {
            throw std::invalid_argument(
                "server must use HTTPS; plain HTTP is allowed only for localhost");
        }
    }

    HttpResponse post(std::string_view path, std::string_view body,
                      bool authenticate = true) const
    {
        return request(path, body, "POST", authenticate);
    }

    HttpResponse put(std::string_view path, std::string_view body) const
    {
        return request(path, body, "PUT", true);
    }

private:
    HttpResponse request(std::string_view path, std::string_view body,
                         const char* method, bool authenticate) const
    {
        CurlHandle handle;
        CURL* native_handle = handle.get();
        std::string response_body;
        HeaderList headers;
        headers.append("Content-Type: application/json");
        const std::string idempotency = "Idempotency-Key: " + uuid_v4();
        headers.append(idempotency);
        std::string authorization;
        if (authenticate) {
            authorization = "Authorization: Bearer " + identity_.credential;
            headers.append(authorization);
        }
        const std::string url = server_ + std::string(path);
        curl_easy_setopt(native_handle, CURLOPT_URL, url.c_str());
        curl_easy_setopt(native_handle, CURLOPT_CUSTOMREQUEST, method);
        curl_easy_setopt(native_handle, CURLOPT_HTTPHEADER, headers.get());
        curl_easy_setopt(native_handle, CURLOPT_POSTFIELDS, body.data());
        curl_easy_setopt(native_handle, CURLOPT_POSTFIELDSIZE_LARGE,
                         static_cast<curl_off_t>(body.size()));
        curl_easy_setopt(native_handle, CURLOPT_WRITEFUNCTION, append_response);
        curl_easy_setopt(native_handle, CURLOPT_WRITEDATA, &response_body);
        curl_easy_setopt(native_handle, CURLOPT_USERAGENT, "keysearcher/0.1");
        curl_easy_setopt(native_handle, CURLOPT_TIMEOUT, 30L);
        curl_easy_setopt(native_handle, CURLOPT_CONNECTTIMEOUT, 10L);
        curl_easy_setopt(native_handle, CURLOPT_NOSIGNAL, 1L);
        const CURLcode result = curl_easy_perform(native_handle);
        long status = 0;
        curl_easy_getinfo(native_handle, CURLINFO_RESPONSE_CODE, &status);
        if (result != CURLE_OK) {
            throw std::runtime_error(std::string("HTTP request failed: ") +
                                     curl_easy_strerror(result));
        }
        return {status, std::move(response_body)};
    }

    std::string server_;
    Identity identity_;
};

std::size_t json_value_position(const std::string& json, std::string_view field)
{
    const std::string marker = "\"" + std::string(field) + "\"";
    const std::size_t name = json.find(marker);
    if (name == std::string::npos) {
        throw std::runtime_error("server response omits field: " + std::string(field));
    }
    const std::size_t colon = json.find(':', name + marker.size());
    if (colon == std::string::npos) {
        throw std::runtime_error("server response has malformed field: " +
                                 std::string(field));
    }
    const std::size_t value = json.find_first_not_of(" \t\r\n", colon + 1U);
    if (value == std::string::npos) {
        throw std::runtime_error("server response has empty field: " +
                                 std::string(field));
    }
    return value;
}

std::string json_string(const std::string& json, std::string_view field)
{
    const std::size_t value = json_value_position(json, field);
    if (json[value] != '"') {
        throw std::runtime_error("server response field is not a string: " +
                                 std::string(field));
    }
    const std::size_t end = json.find('"', value + 1U);
    if (end == std::string::npos || json.find('\\', value + 1U) < end) {
        throw std::runtime_error("server response string requires unsupported escaping");
    }
    return json.substr(value + 1U, end - value - 1U);
}

std::uint64_t json_unsigned(const std::string& json, std::string_view field)
{
    std::size_t position = json_value_position(json, field);
    if (json[position] < '0' || json[position] > '9') {
        throw std::runtime_error("server response field is not unsigned: " +
                                 std::string(field));
    }
    std::uint64_t result = 0;
    while (position < json.size() && json[position] >= '0' && json[position] <= '9') {
        const unsigned digit = static_cast<unsigned>(json[position] - '0');
        if (result > (std::numeric_limits<std::uint64_t>::max() - digit) / 10U) {
            throw std::runtime_error("server response integer overflow");
        }
        result = result * 10U + digit;
        ++position;
    }
    return result;
}

unsigned hex_digit(char value)
{
    if (value >= '0' && value <= '9') {
        return static_cast<unsigned>(value - '0');
    }
    if (value >= 'a' && value <= 'f') {
        return static_cast<unsigned>(value - 'a' + 10);
    }
    throw std::runtime_error("server target contains non-lowercase hexadecimal");
}

keysearcher::cmd05::Output parse_target(const std::string& text)
{
    if (text.size() != 16U) {
        throw std::runtime_error("server target is not eight bytes");
    }
    keysearcher::cmd05::Output output{};
    for (std::size_t index = 0; index < output.size(); ++index) {
        output[index] = static_cast<std::uint8_t>(
            (hex_digit(text[index * 2U]) << 4U) | hex_digit(text[index * 2U + 1U]));
    }
    return output;
}

std::string hex_key(const keysearcher::cmd05::Key& key)
{
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (const std::uint8_t byte : key) {
        output << std::setw(2) << static_cast<unsigned>(byte);
    }
    return output.str();
}

void require_status(const HttpResponse& response, long first, long second = -1)
{
    if (response.status != first && response.status != second) {
        throw std::runtime_error("server returned HTTP " +
                                 std::to_string(response.status) + ": " +
                                 response.body);
    }
}

class Worker {
public:
    Worker(std::string server, Identity identity)
        : identity_(std::move(identity)), http_(std::move(server), identity_)
    {
    }

    void register_worker()
    {
        const std::string registration = "{\"node_id\":\"" + identity_.node_id +
                                         "\",\"credential\":\"" +
                                         identity_.credential + "\"}";
        require_status(http_.post("/api/worker/v1/nodes", registration, false), 200,
                       201);
        const std::string executor_path = "/api/worker/v1/nodes/" + identity_.node_id +
                                          "/executors/" + identity_.executor_id;
        require_status(http_.put(executor_path,
                                 "{\"backend_kind\":\"cpu\","
                                 "\"worker_version\":\"0.1.0\"}"),
                       200, 201);
    }

    bool run_once()
    {
        const std::uint64_t rate = keysearcher::benchmark_cpu();
        const std::string executor_path = "/api/worker/v1/nodes/" + identity_.node_id +
                                          "/executors/" + identity_.executor_id;
        require_status(http_.post(executor_path + "/benchmark",
                                  "{\"candidates_per_second\":" +
                                      std::to_string(rate) + "}"),
                       200);
        const HttpResponse work = http_.post(executor_path + "/work", "{}");
        require_status(work, 200, 201);
        if (work.status == 200) {
            std::cout << "No work is currently available.\n";
            return false;
        }
        Assignment assignment{
            json_string(work.body, "assignment_id"),
            json_unsigned(work.body, "first_group"),
            json_unsigned(work.body, "end_group"),
            json_unsigned(work.body, "candidate_count"),
            json_unsigned(work.body, "heartbeat_interval_seconds"),
            parse_target(json_string(work.body, "target")),
        };
        if (assignment.first_group >= assignment.end_group ||
            keysearcher::cmd05::candidate_count(assignment.first_group,
                                                assignment.end_group) !=
                assignment.candidate_count) {
            throw std::runtime_error("server supplied an inconsistent work unit");
        }

        current_assignment_ = &assignment;
        next_heartbeat_ = std::chrono::steady_clock::now();
        const auto start = std::chrono::steady_clock::now();
        const keysearcher::SearchResult result = keysearcher::search_cpu(
            assignment.first_group, assignment.end_group, assignment.target,
            std::bind(&Worker::report_candidate, this, std::placeholders::_1),
            std::bind(&Worker::report_progress, this, std::placeholders::_1));
        const auto elapsed = std::chrono::steady_clock::now() - start;
        current_assignment_ = nullptr;
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    elapsed)
                                    .count();
        const std::string outcome =
            result.candidates_found == 0U ? "not_found" : "candidate_reported";
        const std::string completion =
            "{\"outcome\":\"" + outcome + "\",\"candidates_tested\":" +
            std::to_string(result.candidates_tested) + ",\"elapsed_ms\":" +
            std::to_string(elapsed_ms == 0 ? 1 : elapsed_ms) + "}";
        require_status(http_.post(assignment_path(assignment) + "/completion",
                                  completion),
                       200, 201);
        std::cout << "Completed " << result.candidates_tested << " candidates and found "
                  << result.candidates_found << ".\n";
        return true;
    }

private:
    std::string assignment_path(const Assignment& assignment) const
    {
        return "/api/worker/v1/nodes/" + identity_.node_id + "/assignments/" +
               assignment.id;
    }

    void report_candidate(const keysearcher::cmd05::Key& key)
    {
        const HttpResponse response =
            http_.post(assignment_path(*current_assignment_) + "/candidates",
                       "{\"candidate\":\"" + hex_key(key) + "\"}");
        require_status(response, 201);
        std::cout << "Reported candidate " << hex_key(key) << ".\n";
    }

    void report_progress(std::uint64_t groups_completed)
    {
        const auto now = std::chrono::steady_clock::now();
        if (now < next_heartbeat_) {
            return;
        }
        const std::string body = "{\"groups_completed\":" +
                                 std::to_string(groups_completed) + "}";
        require_status(http_.post(assignment_path(*current_assignment_) + "/heartbeat",
                                  body),
                       200);
        next_heartbeat_ = now + std::chrono::seconds(
                                    current_assignment_->heartbeat_interval_seconds);
    }

    Identity identity_;
    HttpClient http_;
    const Assignment* current_assignment_ = nullptr;
    std::chrono::steady_clock::time_point next_heartbeat_{};
};

struct Options {
    std::string server;
    std::filesystem::path identity_path;
    bool register_only = false;
};

Options parse_options(int argc, char** argv)
{
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if ((argument == "--server" || argument == "--identity") && index + 1 < argc) {
            const std::string value = argv[++index];
            if (argument == "--server") {
                options.server = value;
            } else {
                options.identity_path = value;
            }
        } else if (argument == "--register-only") {
            options.register_only = true;
        } else {
            throw std::invalid_argument("unknown or incomplete argument: " + argument);
        }
    }
    if (options.server.empty() || options.identity_path.empty()) {
        throw std::invalid_argument(
            "usage: keysearcher_worker --server URL --identity FILE [--register-only]");
    }
    return options;
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        const Options options = parse_options(argc, argv);
        const Identity identity = load_or_create_identity(options.identity_path);
        const CurlRuntime curl_runtime;
        Worker worker(options.server, identity);
        worker.register_worker();
        std::cout << "Node " << identity.node_id << ", executor " << identity.executor_id
                  << " registered.\n";
        if (!options.register_only) {
            worker.run_once();
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "keysearcher_worker: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
