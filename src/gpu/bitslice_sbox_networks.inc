/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Provider-neutral three-input Boolean networks for the six CMD05 substitution-box truth
 * tables. This generated straight-line code is separate from cipher
 * orchestration because its intermediate nodes have no domain meaning.
 *
 * Input numbering matches the S-box truth-table index: input0 is the least
 * significant index bit. The primitive policy evaluates each three-input truth table.
 */

KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_sbox1(
        Word input0, Word input1, Word input2,
        Word input3, Word input4, Word input5)
{
    Word node0 = ternary<0xC6>(input4, input2, input0);
    Word node1 = ternary<0x16>(input5, input4, input2);
    Word node2 = ternary<0x58>(node0, input5, input0);
    Word node3 = ternary<0x24>(node1, node0, input5);
    Word node4 = ternary<0x5E>(node3, node1, input1);
    Word node5 = ternary<0xFC>(node4, node2, input1);
    Word node6 = ternary<0xA6>(node5, node2, node0);
    Word node7 = ternary<0xC2>(node6, input3, input1);
    Word node8 = ternary<0x78>(node7, node3, input1);
    Word node9 = ternary<0xAC>(node8, input3, input2);
    Word node10 = ternary<0x96>(node9, node5, input5);
    return node10;
}

KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_sbox2(
        Word input0, Word input1, Word input2,
        Word input3, Word input4, Word input5)
{
    Word node0 = ternary<0x96>(input5, input3, input0);
    Word node1 = ternary<0xD0>(node0, input3, input1);
    Word node2 = ternary<0x36>(node1, input5, input4);
    Word node3 = ternary<0x7A>(node2, node1, input1);
    Word node4 = ternary<0x66>(node3, input4, input2);
    Word node5 = ternary<0xD4>(node4, input3, input2);
    Word node6 = ternary<0x6A>(node4, node2, input5);
    Word node7 = ternary<0x7C>(node6, node0, input1);
    Word node8 = ternary<0x98>(node7, node5, input5);
    Word node9 = ternary<0xCA>(node8, node0, input3);
    Word node10 = ternary<0x4E>(node9, node3, input4);
    Word node11 = ternary<0x2E>(node10, node5, node4);
    Word node12 = ternary<0x79>(node11, node7, input1);
    return node12;
}

KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_sbox3(
        Word input0, Word input1, Word input2,
        Word input3, Word input4, Word input5)
{
    Word node0 = ternary<0x3A>(input4, input1, input0);
    Word node1 = ternary<0x6C>(input5, input3, input0);
    Word node2 = ternary<0x70>(node0, input3, input1);
    Word node3 = ternary<0x96>(node0, input4, input2);
    Word node4 = ternary<0x50>(node0, input5, input2);
    Word node5 = ternary<0x2C>(node2, input1, input0);
    Word node6 = ternary<0x3E>(node4, input4, input3);
    Word node7 = ternary<0xC2>(node4, input5, input3);
    Word node8 = ternary<0x20>(node5, input3, input0);
    Word node9 = ternary<0x92>(node6, node5, node1);
    Word node10 = ternary<0x86>(node9, input5, input0);
    Word node11 = ternary<0x7C>(node10, node3, input2);
    Word node12 = ternary<0xE1>(node11, node8, node7);
    return node12;
}

KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_sbox4(
        Word input0, Word input1, Word input2,
        Word input3, Word input4, Word input5)
{
    Word node0 = ternary<0x96>(input3, input2, input1);
    Word node1 = ternary<0x6E>(node0, input4, input0);
    Word node2 = ternary<0x92>(node1, node0, input5);
    Word node3 = ternary<0xC4>(node2, input4, input3);
    Word node4 = ternary<0x86>(node3, node2, input5);
    Word node5 = ternary<0xD2>(node4, input1, input0);
    Word node6 = ternary<0x66>(node5, node0, input4);
    Word node7 = ternary<0x58>(node5, node1, input4);
    Word node8 = ternary<0x14>(node5, node2, input0);
    Word node9 = ternary<0xD8>(node6, input5, input1);
    Word node10 = ternary<0x58>(node7, input3, input2);
    Word node11 = ternary<0x49>(node10, node9, node8);
    return node11;
}

KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_sbox5(
        Word input0, Word input1, Word input2,
        Word input3, Word input4, Word input5,
        KEYSEARCHER_GPU_PRIVATE Word *output,
        KEYSEARCHER_GPU_PRIVATE Word *feedback)
{
    Word output_node0 = ternary<0x0E>(input5, input2, input0);
    Word output_node1 = ternary<0xA8>(output_node0, input3, input0);
    Word output_node2 = ternary<0x3A>(output_node1, input4, input1);
    Word output_node3 = ternary<0x1A>(output_node2, output_node0, input3);
    Word output_node4 = ternary<0xC2>(output_node2, output_node0, input3);
    Word output_node5 = ternary<0x66>(output_node3, input4, input2);
    Word output_node6 = ternary<0xA6>(output_node3, input5, input2);
    Word output_node7 = ternary<0x16>(output_node4, input1, input0);
    Word output_node8 = ternary<0x28>(output_node6, output_node4, input0);
    Word output_node9 = ternary<0x56>(output_node8, output_node5, input0);
    Word output_node10 = ternary<0xC2>(output_node9, input5, input1);
    Word output_node11 = ternary<0x1A>(output_node10, output_node8, output_node7);
    Word output_node12 = ternary<0x87>(output_node11, output_node6, output_node3);

    Word feedback_node0 = ternary<0x16>(input3, input1, input0);
    Word feedback_node1 = ternary<0x64>(input3, input2, input1);
    Word feedback_node2 = ternary<0x34>(input4, input2, input1);
    Word feedback_node3 = ternary<0xBE>(input4, input3, input1);
    Word feedback_node4 = ternary<0x96>(input5, input1, input0);
    Word feedback_node5 = ternary<0x86>(input5, input4, input2);
    Word feedback_node6 = ternary<0x24>(feedback_node3, input5, input4);
    Word feedback_node7 = ternary<0x16>(feedback_node4, feedback_node2, input2);
    Word feedback_node8 = ternary<0x9E>(feedback_node6, feedback_node4, input2);
    Word feedback_node9 = ternary<0x06>(feedback_node7, feedback_node1, input0);
    Word feedback_node10 = ternary<0x44>(feedback_node7, feedback_node5, feedback_node0);
    Word feedback_node11 = ternary<0xC6>(feedback_node10, feedback_node9, feedback_node8);

    *output = output_node12;
    *feedback = feedback_node11;
}
