/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Three-input LOP3 networks for the six CMD $05 S-box truth tables.
 *
 * Each function is an exact SAT-synthesised network of three-input Boolean
 * operations. Reduced Shannon decompositions supplied the initial size bounds;
 * the exact searches were free to choose arbitrary intermediate functions.
 * S-box 5 has independent output and feedback networks; searching the two
 * functions separately produced fewer operations than the previous joint
 * representation.
 *
 * Input numbering matches the S-box truth-table index: input0 is the least
 * significant index bit. Each assignment below is one native lop3.b32.
 */

#pragma once

__device__ __forceinline__ uint32_t bitslice_sbox1(
        uint32_t input0, uint32_t input1, uint32_t input2,
        uint32_t input3, uint32_t input4, uint32_t input5)
{
    uint32_t node0 = bitslice_lop3<0xC6>(input4, input2, input0);
    uint32_t node1 = bitslice_lop3<0x16>(input5, input4, input2);
    uint32_t node2 = bitslice_lop3<0x58>(node0, input5, input0);
    uint32_t node3 = bitslice_lop3<0x24>(node1, node0, input5);
    uint32_t node4 = bitslice_lop3<0x5E>(node3, node1, input1);
    uint32_t node5 = bitslice_lop3<0xFC>(node4, node2, input1);
    uint32_t node6 = bitslice_lop3<0xA6>(node5, node2, node0);
    uint32_t node7 = bitslice_lop3<0xC2>(node6, input3, input1);
    uint32_t node8 = bitslice_lop3<0x78>(node7, node3, input1);
    uint32_t node9 = bitslice_lop3<0xAC>(node8, input3, input2);
    uint32_t node10 = bitslice_lop3<0x96>(node9, node5, input5);
    return node10;
}

__device__ __forceinline__ uint32_t bitslice_sbox2(
        uint32_t input0, uint32_t input1, uint32_t input2,
        uint32_t input3, uint32_t input4, uint32_t input5)
{
    uint32_t node0 = bitslice_lop3<0x96>(input5, input3, input0);
    uint32_t node1 = bitslice_lop3<0xD0>(node0, input3, input1);
    uint32_t node2 = bitslice_lop3<0x36>(node1, input5, input4);
    uint32_t node3 = bitslice_lop3<0x7A>(node2, node1, input1);
    uint32_t node4 = bitslice_lop3<0x66>(node3, input4, input2);
    uint32_t node5 = bitslice_lop3<0xD4>(node4, input3, input2);
    uint32_t node6 = bitslice_lop3<0x6A>(node4, node2, input5);
    uint32_t node7 = bitslice_lop3<0x7C>(node6, node0, input1);
    uint32_t node8 = bitslice_lop3<0x98>(node7, node5, input5);
    uint32_t node9 = bitslice_lop3<0xCA>(node8, node0, input3);
    uint32_t node10 = bitslice_lop3<0x4E>(node9, node3, input4);
    uint32_t node11 = bitslice_lop3<0x2E>(node10, node5, node4);
    uint32_t node12 = bitslice_lop3<0x79>(node11, node7, input1);
    return node12;
}

__device__ __forceinline__ uint32_t bitslice_sbox3(
        uint32_t input0, uint32_t input1, uint32_t input2,
        uint32_t input3, uint32_t input4, uint32_t input5)
{
    uint32_t node0 = bitslice_lop3<0x3A>(input4, input1, input0);
    uint32_t node1 = bitslice_lop3<0x6C>(input5, input3, input0);
    uint32_t node2 = bitslice_lop3<0x70>(node0, input3, input1);
    uint32_t node3 = bitslice_lop3<0x96>(node0, input4, input2);
    uint32_t node4 = bitslice_lop3<0x50>(node0, input5, input2);
    uint32_t node5 = bitslice_lop3<0x2C>(node2, input1, input0);
    uint32_t node6 = bitslice_lop3<0x3E>(node4, input4, input3);
    uint32_t node7 = bitslice_lop3<0xC2>(node4, input5, input3);
    uint32_t node8 = bitslice_lop3<0x20>(node5, input3, input0);
    uint32_t node9 = bitslice_lop3<0x92>(node6, node5, node1);
    uint32_t node10 = bitslice_lop3<0x86>(node9, input5, input0);
    uint32_t node11 = bitslice_lop3<0x7C>(node10, node3, input2);
    uint32_t node12 = bitslice_lop3<0xE1>(node11, node8, node7);
    return node12;
}

__device__ __forceinline__ uint32_t bitslice_sbox4(
        uint32_t input0, uint32_t input1, uint32_t input2,
        uint32_t input3, uint32_t input4, uint32_t input5)
{
    uint32_t node0 = bitslice_lop3<0x96>(input3, input2, input1);
    uint32_t node1 = bitslice_lop3<0x6E>(node0, input4, input0);
    uint32_t node2 = bitslice_lop3<0x92>(node1, node0, input5);
    uint32_t node3 = bitslice_lop3<0xC4>(node2, input4, input3);
    uint32_t node4 = bitslice_lop3<0x86>(node3, node2, input5);
    uint32_t node5 = bitslice_lop3<0xD2>(node4, input1, input0);
    uint32_t node6 = bitslice_lop3<0x66>(node5, node0, input4);
    uint32_t node7 = bitslice_lop3<0x58>(node5, node1, input4);
    uint32_t node8 = bitslice_lop3<0x14>(node5, node2, input0);
    uint32_t node9 = bitslice_lop3<0xD8>(node6, input5, input1);
    uint32_t node10 = bitslice_lop3<0x58>(node7, input3, input2);
    uint32_t node11 = bitslice_lop3<0x49>(node10, node9, node8);
    return node11;
}

__device__ __forceinline__ void bitslice_sbox5(
        uint32_t input0, uint32_t input1, uint32_t input2,
        uint32_t input3, uint32_t input4, uint32_t input5,
        uint32_t *output, uint32_t *feedback)
{
    uint32_t output_node0 = bitslice_lop3<0x0E>(input5, input2, input0);
    uint32_t output_node1 = bitslice_lop3<0xA8>(output_node0, input3, input0);
    uint32_t output_node2 = bitslice_lop3<0x3A>(output_node1, input4, input1);
    uint32_t output_node3 = bitslice_lop3<0x1A>(output_node2, output_node0, input3);
    uint32_t output_node4 = bitslice_lop3<0xC2>(output_node2, output_node0, input3);
    uint32_t output_node5 = bitslice_lop3<0x66>(output_node3, input4, input2);
    uint32_t output_node6 = bitslice_lop3<0xA6>(output_node3, input5, input2);
    uint32_t output_node7 = bitslice_lop3<0x16>(output_node4, input1, input0);
    uint32_t output_node8 = bitslice_lop3<0x28>(output_node6, output_node4, input0);
    uint32_t output_node9 = bitslice_lop3<0x56>(output_node8, output_node5, input0);
    uint32_t output_node10 = bitslice_lop3<0xC2>(output_node9, input5, input1);
    uint32_t output_node11 = bitslice_lop3<0x1A>(output_node10, output_node8, output_node7);
    uint32_t output_node12 = bitslice_lop3<0x87>(output_node11, output_node6, output_node3);

    uint32_t feedback_node0 = bitslice_lop3<0x16>(input3, input1, input0);
    uint32_t feedback_node1 = bitslice_lop3<0x64>(input3, input2, input1);
    uint32_t feedback_node2 = bitslice_lop3<0x34>(input4, input2, input1);
    uint32_t feedback_node3 = bitslice_lop3<0xBE>(input4, input3, input1);
    uint32_t feedback_node4 = bitslice_lop3<0x96>(input5, input1, input0);
    uint32_t feedback_node5 = bitslice_lop3<0x86>(input5, input4, input2);
    uint32_t feedback_node6 = bitslice_lop3<0x24>(feedback_node3, input5, input4);
    uint32_t feedback_node7 = bitslice_lop3<0x16>(feedback_node4, feedback_node2, input2);
    uint32_t feedback_node8 = bitslice_lop3<0x9E>(feedback_node6, feedback_node4, input2);
    uint32_t feedback_node9 = bitslice_lop3<0x06>(feedback_node7, feedback_node1, input0);
    uint32_t feedback_node10 = bitslice_lop3<0x44>(feedback_node7, feedback_node5, feedback_node0);
    uint32_t feedback_node11 = bitslice_lop3<0xC6>(feedback_node10, feedback_node9, feedback_node8);

    *output = output_node12;
    *feedback = feedback_node11;
}
