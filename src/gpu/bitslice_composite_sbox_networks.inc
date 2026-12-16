/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Generated three-input Boolean networks for CMD05 S-boxes 1 and 2 with the
 * selects feeding S-box inputs 1 and 4 absorbed into each network. The raw
 * input names preserve the select, selected-one and selected-zero roles so
 * callers do not materialize either selected value separately.
 *
 * Berkeley ABC resubstitution reduced the combined S-box 1 and 2 paths from
 * 13 and 15 ternary operations to 12 and 14 respectively. The less regular
 * node expressions are retained because each assignment maps directly to one
 * native three-input Boolean instruction on NVIDIA GPUs.
 *
 * Input numbering otherwise matches the S-box truth-table index. Each
 * assignment is one provider ternary operation; exhaustive truth-table tests
 * cover all 1,024 combinations of the ten raw inputs.
 */

KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_composite_sbox1(
        Word input0, Word input1_select, Word input1_one, Word input1_zero,
        Word input2, Word input3,
        Word input4_select, Word input4_one, Word input4_zero, Word input5)
{
    Word node0 = ternary<0xD8>(input1_zero, input1_one, input1_select);
    Word node1 = ternary<0xD8>(input4_zero, input4_one, input4_select);
    Word node2 = ternary<0xA6>(node1, input0, input2);
    Word node3 = ternary<0x16>(input5, node1, input2);
    Word node4 = ternary<0x42>(node3, input5, node2);
    Word node5 = ternary<0x76>(node3, node4, node0);
    Word node6 = ternary<0x66>(node2, input0, node2);
    Word node7 = ternary<0xEE>(node5, node6, node5);
    Word node8 = ternary<0x98>(node0, input3, node2);
    Word node9 = ternary<0x6A>(node4, node0, node8);
    Word node10 = ternary<0xD8>(input3, input2, node9);
    Word node11 = ternary<0x96>(node10, node7, input5);
    return node11;
}

KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_composite_sbox2(
        Word input0, Word input1_select, Word input1_one, Word input1_zero,
        Word input2, Word input3,
        Word input4_select, Word input4_one, Word input4_zero, Word input5)
{
    Word node0 = ternary<0xD8>(input1_zero, input1_one, input1_select);
    Word node1 = ternary<0xD8>(input4_zero, input4_one, input4_select);
    Word node2 = ternary<0x96>(input5, input3, input0);
    Word node3 = ternary<0x88>(node2, input3, node2);
    Word node4 = ternary<0x56>(node3, node1, input5);
    Word node5 = ternary<0x6E>(node3, node4, node0);
    Word node6 = ternary<0x66>(node1, input2, node1);
    Word node7 = ternary<0xB2>(node6, input2, input3);
    Word node8 = ternary<0x6A>(node6, node4, input5);
    Word node9 = ternary<0x6E>(node0, node2, node8);
    Word node10 = ternary<0xE4>(input3, node2, input0);
    Word node11 = ternary<0x72>(node5, node10, node1);
    Word node12 = ternary<0x72>(node6, node11, node7);
    Word node13 = ternary<0x79>(node12, node9, node0);
    return node13;
}
