/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Generated native three-input Boolean (LOP3) networks for CMD05 S-boxes 1..5.
 * Selected when Primitive::kTernaryIsNative is true (NVIDIA CUDA), where every
 * ternary<TruthTable> maps to a single LOP3.B32 instruction regardless of the
 * truth table. Portable providers without uniform-cost arbitrary ternary logic
 * retain bitslice_sbox_networks.inc.
 *
 * Gate counts (including the two input-select muxes on S1..S4):
 *   S1: 10 LOP3 (2 selects + 8 LUT3, down from 12)
 *   S2: 11 LOP3 (2 selects + 9 LUT3, down from 14)
 *   S3: 11 LOP3 (2 selects + 9 LUT3, down from 15)
 *   S4: 11 LOP3 (2 selects + 9 LUT3, down from 14)
 *   S5 (joint output + feedback): 16 LOP3 (down from 13 + 12 = 25)
 *   Total: 59 LOP3 per NLF clock (down from 80).
 *
 * Exhaustive truth-table checks in tests/gpu_bitslice_tests.cpp verify all
 * 1,024 raw-input combinations for S1..S4 and all 64 combinations for both
 * outputs of joint S5.
 */

/* S-box 1: truth table 0xDE21F58480BF0B76ULL (src/nlf.cpp).
 * 2 input-select muxes (0xCA) + 8 three-input LUT gates = 10 LOP3 total. */
KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_composite_sbox1(
        Word input0, Word input1_select, Word input1_one, Word input1_zero,
        Word input2, Word input3,
        Word input4_select, Word input4_one, Word input4_zero, Word input5)
{
    Word input1 = ternary<0xCA>(input1_select, input1_one, input1_zero);
    Word input4 = ternary<0xCA>(input4_select, input4_one, input4_zero);
    Word node0 = ternary<0xA1>(input0, input1, input2);
    Word node1 = ternary<0x92>(input1, input2, input0);
    Word node2 = ternary<0xAC>(node0, input5, node1);
    Word node3 = ternary<0xD6>(input5, node0, input0);
    Word node4 = ternary<0xE4>(node2, node3, input4);
    Word node5 = ternary<0xD3>(input4, node3, input1);
    Word node6 = ternary<0x72>(node1, node2, node5);
    Word node7 = ternary<0xE4>(node4, node6, input3);
    return node7;
}

/* S-box 2: truth table 0x4E8D36B867946279ULL (src/nlf.cpp).
 * 2 input-select muxes (0xCA) + 9 three-input LUT gates = 11 LOP3 total. */
KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_composite_sbox2(
        Word input0, Word input1_select, Word input1_one, Word input1_zero,
        Word input2, Word input3,
        Word input4_select, Word input4_one, Word input4_zero, Word input5)
{
    Word input1 = ternary<0xCA>(input1_select, input1_one, input1_zero);
    Word input4 = ternary<0xCA>(input4_select, input4_one, input4_zero);
    Word node0 = ternary<0xE1>(input4, input5, input1);
    Word node1 = ternary<0x69>(input1, input5, input2);
    Word node2 = ternary<0xE2>(input1, node0, node1);
    Word node3 = ternary<0x97>(node2, input2, node0);
    Word node4 = ternary<0xB0>(input0, input5, node3);
    Word node5 = ternary<0x72>(node2, input1, node4);
    Word node6 = ternary<0x01>(node1, input4, input0);
    Word node7 = ternary<0x1E>(node3, node5, node6);
    Word node8 = ternary<0xCA>(input3, node5, node7);
    return node8;
}

/* S-box 3: truth table 0xD089BE5A3DCB5027ULL (src/nlf.cpp).
 * 2 input-select muxes (0xCA) + 9 three-input LUT gates = 11 LOP3 total. */
KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_composite_sbox3(
        Word input0, Word input1_select, Word input1_one, Word input1_zero,
        Word input2, Word input3,
        Word input4_select, Word input4_one, Word input4_zero, Word input5)
{
    Word input1 = ternary<0xCA>(input1_select, input1_one, input1_zero);
    Word input4 = ternary<0xCA>(input4_select, input4_one, input4_zero);
    Word node0 = ternary<0x42>(input5, input3, input0);
    Word node1 = ternary<0xB5>(input3, input0, input2);
    Word node2 = ternary<0xAC>(input4, node0, node1);
    Word node3 = ternary<0x49>(input3, input2, input0);
    Word node4 = ternary<0x52>(input5, node2, node3);
    Word node5 = ternary<0x46>(input4, node2, node4);
    Word node6 = ternary<0xD6>(node0, input3, input2);
    Word node7 = ternary<0x6C>(input4, node4, node6);
    Word node8 = ternary<0xD8>(node5, node7, input1);
    return node8;
}

/* S-box 4: truth table 0xC731CE5272B806CFULL (src/nlf.cpp).
 * 2 input-select muxes (0xCA) + 9 three-input LUT gates = 11 LOP3 total. */
KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_composite_sbox4(
        Word input0, Word input1_select, Word input1_one, Word input1_zero,
        Word input2, Word input3,
        Word input4_select, Word input4_one, Word input4_zero, Word input5)
{
    Word input1 = ternary<0xCA>(input1_select, input1_one, input1_zero);
    Word input4 = ternary<0xCA>(input4_select, input4_one, input4_zero);
    Word node0 = ternary<0x97>(input3, input5, input1);
    Word node1 = ternary<0xA8>(input1, input4, node0);
    Word node2 = ternary<0xE3>(input2, input4, node1);
    Word node3 = ternary<0xDA>(input5, node1, node2);
    Word node4 = ternary<0xBD>(input4, input1, input3);
    Word node5 = ternary<0x88>(node0, node3, node4);
    Word node6 = ternary<0x4F>(node1, input3, node2);
    Word node7 = ternary<0x56>(input1, input2, node6);
    Word node8 = ternary<0xD8>(node5, node7, input0);
    return node8;
}

/* S-box 5 (joint two-output network):
 *   output:   0xBF7CC80120916E7FULL (src/nlf.cpp) -> node15
 *   feedback: 0x89F16F487662067EULL (src/nlf.cpp) -> node14
 * Co-synthesised over shared inputs (fb_b, q3, q2, q1, q0, fb_a) into 16 LOP3
 * gates total (sharing intermediate sub-expressions across both cones). */
KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_composite_sbox5(
        Word input0, Word input1, Word input2,
        Word input3, Word input4, Word input5,
        KEYSEARCHER_GPU_PRIVATE Word *output,
        KEYSEARCHER_GPU_PRIVATE Word *feedback)
{
    Word node0 = ternary<0x1E>(input0, input5, input4);
    Word node1 = ternary<0xE9>(input2, input4, input0);
    Word node2 = ternary<0x4D>(input3, node0, node1);
    Word node3 = ternary<0x91>(input2, input3, input0);
    Word node4 = ternary<0x97>(input2, input0, input5);
    Word node5 = ternary<0xB7>(input3, node4, input5);
    Word node6 = ternary<0xB8>(input5, input3, node0);
    Word node7 = ternary<0x62>(input3, input4, node6);
    Word node8 = ternary<0x2C>(input5, node2, node5);
    Word node9 = ternary<0x66>(input0, node7, node5);
    Word node10 = ternary<0xC6>(node2, node9, input0);
    Word node11 = ternary<0x76>(node10, node9, node0);
    Word node12 = ternary<0x96>(node3, node4, node11);
    Word node13 = ternary<0x60>(input1, node1, node6);
    Word node14 = ternary<0x96>(input4, node8, node13);
    Word node15 = ternary<0xE4>(node12, node10, input1);
    *output = node15;
    *feedback = node14;
}
