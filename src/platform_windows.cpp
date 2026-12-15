/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Win32 worker services. State directories receive a protected owner-only ACL;
 * all SQLite databases, journals and node credentials created below them inherit
 * that boundary.
 */
#include "platform.hpp"

#include "windows_security.hpp"

#include <bcrypt.h>
#include <intrin.h>
#include <windows.h>

#include <array>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace keysearcher::platform {

namespace {

volatile LONG shutdown_signal_count = 0;
volatile LONG internal_shutdown_request = 0;

BOOL WINAPI handle_console_control(DWORD control_type)
{
    /* Console close and operating-system shutdown events impose short external
     * deadlines and cannot provide the drain guarantee. Leave those events to
     * the default handler instead of falsely acknowledging them as graceful. */
    if (control_type != CTRL_C_EVENT && control_type != CTRL_BREAK_EVENT) {
        return FALSE;
    }

    const LONG previous = InterlockedCompareExchange(&shutdown_signal_count, 1, 0);
    if (previous == 0) {
        constexpr char message[] =
            "\r\nShutdown requested; finishing current work. Signal again to abandon it.\r\n";
        DWORD written = 0U;
        (void)WriteFile(GetStdHandle(STD_ERROR_HANDLE), message,
                        static_cast<DWORD>(sizeof(message) - 1U), &written,
                        nullptr);
    } else {
        InterlockedExchange(&shutdown_signal_count, 2);
        constexpr char message[] =
            "\r\nSecond shutdown request received; abandoning current work safely.\r\n";
        DWORD written = 0U;
        (void)WriteFile(GetStdHandle(STD_ERROR_HANDLE), message,
                        static_cast<DWORD>(sizeof(message) - 1U), &written,
                        nullptr);
    }
    return TRUE;
}

}  // namespace

std::string cpu_model_name()
{
    int maximum_registers[4]{};
    __cpuid(maximum_registers, static_cast<int>(0x80000000U));
    if (static_cast<unsigned>(maximum_registers[0]) >= 0x80000004U) {
        std::array<int, 12U> words{};
        for (unsigned index = 0U; index < 3U; ++index) {
            __cpuid(words.data() + index * 4U,
                    static_cast<int>(0x80000002U + index));
        }
        const char* text = reinterpret_cast<const char*>(words.data());
        std::string model(text, words.size() * sizeof(int));
        const std::size_t terminator = model.find('\0');
        if (terminator != std::string::npos) {
            model.resize(terminator);
        }
        return model;
    }
    return "Host CPU";
}

void install_shutdown_handlers()
{
    if (SetConsoleCtrlHandler(handle_console_control, TRUE) == FALSE) {
        throw std::runtime_error(
            "cannot install console shutdown handler: " +
            windows_security::error_message(GetLastError()));
    }
}

ShutdownRequest shutdown_request() noexcept
{
    const LONG signal_count =
        InterlockedCompareExchange(&shutdown_signal_count, 0, 0);
    const LONG internal_count =
        InterlockedCompareExchange(&internal_shutdown_request, 0, 0);
    if (signal_count >= 2 || internal_count >= 2) {
        return ShutdownRequest::abandon;
    }
    if (signal_count == 1 || internal_count == 1) {
        return ShutdownRequest::drain;
    }
    return ShutdownRequest::none;
}

void request_shutdown(ShutdownRequest request) noexcept
{
    const LONG requested = static_cast<LONG>(request);
    LONG current = InterlockedCompareExchange(
        &internal_shutdown_request, 0, 0);
    while (current < requested) {
        const LONG observed = InterlockedCompareExchange(
            &internal_shutdown_request, requested, current);
        if (observed == current) {
            return;
        }
        current = observed;
    }
}

void secure_random(void* destination, std::size_t size)
{
    if (size > static_cast<std::size_t>(std::numeric_limits<ULONG>::max())) {
        throw std::length_error("secure random request exceeds Win32 limit");
    }
    const NTSTATUS status = BCryptGenRandom(
        nullptr, static_cast<PUCHAR>(destination), static_cast<ULONG>(size),
        BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    if (status < 0) {
        throw std::runtime_error("BCryptGenRandom failed with NTSTATUS " +
                                 std::to_string(status));
    }
}

void apply_cpu_priority(bool idle_priority)
{
    if (idle_priority &&
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE) == FALSE) {
        throw std::runtime_error("cannot set idle CPU priority: " +
                                 windows_security::error_message(GetLastError()));
    }
}

void prepare_private_state_directory(const std::filesystem::path& path)
{
    if (!path.parent_path().empty()) {
        std::error_code directory_error;
        std::filesystem::create_directories(path.parent_path(), directory_error);
        if (directory_error) {
            throw std::runtime_error(
                "cannot create parent of worker state directory " +
                path.string() + ": " + directory_error.message());
        }
    }
    windows_security::OwnerOnlySecurityAttributes security(true);
    if (CreateDirectoryW(path.c_str(), security.get()) == FALSE) {
        const DWORD error = GetLastError();
        if (error != ERROR_ALREADY_EXISTS) {
            throw std::runtime_error("cannot create worker state directory " +
                                     path.string() + ": " +
                                     windows_security::error_message(error));
        }
    }
    const DWORD attributes = GetFileAttributesW(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES ||
        (attributes & FILE_ATTRIBUTE_DIRECTORY) == 0U ||
        (attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0U) {
        throw std::runtime_error(
            "worker state path must be a non-reparse directory: " + path.string());
    }
    windows_security::protect_owner_only(path, true);
}

bool requires_private_state_directory()
{
    /* SQLite creates journals through its own Win32 VFS. Requiring the state
     * directory lets one protected ACL cover the database and every sidecar,
     * including the interval between sidecar creation and first access. */
    return true;
}

bool cpu_supports_avx2()
{
    int registers[4]{};
    __cpuid(registers, 1);
    constexpr int kOsxsave = 1 << 27;
    constexpr int kAvx = 1 << 28;
    if ((registers[2] & (kOsxsave | kAvx)) != (kOsxsave | kAvx) ||
        (_xgetbv(0) & 0x6U) != 0x6U) {
        return false;
    }
    __cpuidex(registers, 7, 0);
    constexpr int kAvx2 = 1 << 5;
    return (registers[1] & kAvx2) != 0;
}

DiagnosticSystemInformation diagnostic_system_information()
{
    OSVERSIONINFOW version{};
    version.dwOSVersionInfoSize = sizeof(version);
    using RtlGetVersionFunction = LONG(WINAPI*)(OSVERSIONINFOW*);
    const HMODULE module = GetModuleHandleW(L"ntdll.dll");
    const auto function = module == nullptr
        ? nullptr
        : reinterpret_cast<RtlGetVersionFunction>(
              GetProcAddress(module, "RtlGetVersion"));
    if (function == nullptr || function(&version) != 0) {
        throw std::runtime_error("cannot read the Windows kernel version");
    }
    std::ostringstream kernel;
    kernel << version.dwMajorVersion << '.' << version.dwMinorVersion << '.'
           << version.dwBuildNumber;
#if defined(_M_X64)
    constexpr const char* architecture = "x86_64";
#elif defined(_M_ARM64)
    constexpr const char* architecture = "arm64";
#else
    constexpr const char* architecture = "unknown";
#endif
    return DiagnosticSystemInformation{
        "Windows", kernel.str(), architecture,
        "Windows loader " + kernel.str()};
}

std::filesystem::path default_state_directory()
{
    const DWORD required = GetEnvironmentVariableW(L"LOCALAPPDATA", nullptr, 0U);
    if (required == 0U) {
        throw std::runtime_error(
            "cannot choose a default state directory: LOCALAPPDATA is not set; "
            "specify --state-dir");
    }
    std::wstring value(required, L'\0');
    const DWORD copied =
        GetEnvironmentVariableW(L"LOCALAPPDATA", value.data(), required);
    if (copied == 0U || copied >= required) {
        throw std::runtime_error(
            "cannot read LOCALAPPDATA while choosing the default state directory");
    }
    value.resize(copied);
    const std::filesystem::path base(value);
    if (!base.is_absolute()) {
        throw std::runtime_error(
            "cannot choose a default state directory: LOCALAPPDATA is not "
            "absolute; specify --state-dir");
    }
    return base / L"Keysearcher";
}

CpuTopology available_cpu_topology()
{
    const unsigned logical_processors =
        static_cast<unsigned>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
    DWORD bytes = 0U;
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes) !=
            FALSE ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        return CpuTopology{logical_processors, 0U};
    }
    const std::size_t entry_size =
        sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX);
    const std::size_t entry_count =
        (static_cast<std::size_t>(bytes) + entry_size - 1U) / entry_size;
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX> buffer(entry_count);
    auto* information = buffer.data();
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, information,
                                         &bytes) == FALSE) {
        return CpuTopology{logical_processors, 0U};
    }

    unsigned physical_cores = 0U;
    DWORD offset = 0U;
    while (offset < bytes) {
        const auto* entry =
            reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                reinterpret_cast<const unsigned char*>(buffer.data()) + offset);
        if (entry->Size == 0U || entry->Size > bytes - offset) {
            return CpuTopology{logical_processors, 0U};
        }
        ++physical_cores;
        offset += entry->Size;
    }
    return CpuTopology{logical_processors, physical_cores};
}

void write_private_file_exclusive(const std::filesystem::path& path,
                                  const std::string& contents)
{
    windows_security::OwnerOnlySecurityAttributes security;
    const HANDLE handle = CreateFileW(
        path.c_str(), GENERIC_WRITE, 0, security.get(), CREATE_NEW,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("cannot create diagnostic bundle " +
                                 path.string() + ": " +
                                 windows_security::error_message(GetLastError()));
    }
    try {
        if (contents.size() >
            static_cast<std::size_t>(std::numeric_limits<DWORD>::max())) {
            throw std::length_error("diagnostic bundle exceeds Win32 limit");
        }
        DWORD written = 0U;
        const DWORD expected = static_cast<DWORD>(contents.size());
        if (WriteFile(handle, contents.data(), expected, &written, nullptr) ==
            FALSE) {
            throw std::runtime_error("cannot write diagnostic bundle " +
                                     path.string() + ": " +
                                     windows_security::error_message(
                                         GetLastError()));
        }
        if (written != expected) {
            throw std::runtime_error(
                "short write while creating diagnostic bundle " +
                path.string());
        }
        if (FlushFileBuffers(handle) == FALSE) {
            throw std::runtime_error("cannot sync diagnostic bundle " +
                                     path.string() + ": " +
                                     windows_security::error_message(
                                         GetLastError()));
        }
    } catch (...) {
        CloseHandle(handle);
        DeleteFileW(path.c_str());
        throw;
    }
    if (CloseHandle(handle) == FALSE) {
        DeleteFileW(path.c_str());
        throw std::runtime_error("cannot close diagnostic bundle " +
                                 path.string() + ": " +
                                 windows_security::error_message(GetLastError()));
    }
}

}  // namespace keysearcher::platform
