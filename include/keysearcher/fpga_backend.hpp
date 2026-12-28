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

// Information-response feature bits. The original protocol-v2 baseline uses
// bits 0..4; later protocol revisions append optional capabilities without
// changing the meaning of earlier bits.
inline constexpr std::uint32_t kFpgaFeatureRuntimeTarget = 0x00000001U;
inline constexpr std::uint32_t kFpgaFeatureCrcProtection = 0x00000002U;
inline constexpr std::uint32_t kFpgaFeatureActiveTileMask = 0x00000004U;
inline constexpr std::uint32_t kFpgaFeatureTileMatchBitmap = 0x00000008U;
inline constexpr std::uint32_t kFpgaFeatureSequenceNumbers = 0x00000010U;
inline constexpr std::uint32_t kFpgaFeatureTelemetry = 0x00000020U;
inline constexpr std::uint32_t kFpgaFeatureMatchBatch = 0x00000040U;
inline constexpr std::uint32_t kFpgaBaseRequiredFeatures =
    kFpgaFeatureRuntimeTarget | kFpgaFeatureCrcProtection |
    kFpgaFeatureActiveTileMask | kFpgaFeatureTileMatchBitmap |
    kFpgaFeatureSequenceNumbers;
inline constexpr std::uint32_t kFpgaKnownFeatures =
    kFpgaBaseRequiredFeatures | kFpgaFeatureTelemetry |
    kFpgaFeatureMatchBatch;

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

struct FpgaCapabilities {
    std::uint8_t protocol_version;
    // The build identifier is an opaque identity for the complete image. Its
    // hexadecimal digit groups have no defined protocol-level meaning.
    std::uint32_t build_id;
    std::uint8_t physical_tile_count;
    std::size_t active_tile_limit;
    std::uint16_t lane_count;
    std::uint32_t slow_clock_hz;
    std::uint32_t fast_clock_hz;
    std::uint32_t features;
};

// Return stable human-readable names in ascending bit order, retaining any
// unknown bits as a hexadecimal value for forward-compatible diagnostics.
std::string describe_fpga_features(std::uint32_t features);

class FpgaBackend : public SearchBackend {
public:
    virtual FpgaCapabilities capabilities() const noexcept = 0;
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
