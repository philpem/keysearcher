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

#include <memory>
#include <string>

namespace keysearcher {

std::unique_ptr<SearchBackend> make_fpga_uart_backend(
    std::string operator_name, std::string device_path);

}  // namespace keysearcher

#endif
