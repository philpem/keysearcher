/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Factory for explicitly configured CMD05 FPGA UART executors. Device paths
 * are never discovered automatically because an arbitrary serial device must
 * not be probed with the keysearcher protocol.
 */
#ifndef KEYSEARCHER_FPGA_BACKEND_HPP
#define KEYSEARCHER_FPGA_BACKEND_HPP

#include <keysearcher/search_backend.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace keysearcher {

// The UART protocol carries the active-tile mask in one byte. Images may
// expose fewer tiles, but host configuration must never exceed this wire limit.
inline constexpr std::size_t kMaximumFpgaTileCount = 8U;

inline constexpr std::uint8_t kFpgaTelemetrySampleValid = 0x01U;
inline constexpr std::uint8_t kFpgaTelemetryJtagBusy = 0x02U;
inline constexpr std::uint8_t kFpgaTelemetryJtagLocked = 0x04U;
inline constexpr std::uint8_t kFpgaTelemetryJtagModified = 0x08U;
inline constexpr std::uint8_t kFpgaTelemetryDrpTimeout = 0x10U;
inline constexpr std::uint8_t kFpgaTelemetryKnownStatus = 0x1FU;

struct FpgaTelemetry {
    // Status bits describe sample validity and FPGA-side JTAG/DRP conditions.
    // Raw values are the exact left-aligned 10-bit System Monitor registers;
    // converted values are advisory and are not used to control searching.
    std::uint8_t status;
    std::uint16_t temperature_raw;
    std::uint16_t vccint_raw;
    std::uint16_t vccaux_raw;
    std::uint32_t sample_counter;
    double temperature_celsius;
    double vccint_volts;
    double vccaux_volts;
};

class FpgaBackend : public SearchBackend {
public:
    // Older qualified images have no telemetry endpoint. A supported image
    // returns its latest advisory System Monitor snapshot without changing
    // search state or treating sensor status as a correctness decision.
    virtual std::optional<FpgaTelemetry> telemetry() const = 0;
};

// A configured tile limit controls the active-mask population without changing
// the image-reported descriptor count used to frame each UART transaction.
std::unique_ptr<FpgaBackend> make_fpga_uart_backend(
    std::string operator_name, std::string device_path,
    std::optional<std::size_t> maximum_active_tiles = std::nullopt);

}  // namespace keysearcher

#endif
