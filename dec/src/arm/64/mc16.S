/*
 * Copyright © 2018, VideoLAN and dav1d authors
 * Copyright © 2018, Janne Grunau
 * Copyright © 2020, Martin Storsjo
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 *    list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
 * ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "src/arm/asm.S"
#include "util.S"

// This has got the same signature as the put_bilin functions,
// and assumes that x9 is set to (clz(w)-24).
function put_16bpc_neon
        movrel          x10, put_16bpc_tbl
        ldrsw           x9, [x10, x9, lsl #2]
        add             x10, x10, x9
        br              x10

20:
        AARCH64_VALID_JUMP_TARGET
2:
        ld1r            {v0.4s},   [x2], x3
        ld1r            {v1.4s},   [x2], x3
        subs            w5,  w5,  #2
        st1             {v0.s}[0], [x0], x1
        st1             {v1.s}[0], [x0], x1
        b.gt            2b
        ret
40:
        AARCH64_VALID_JUMP_TARGET
4:
        ld1             {v0.4h}, [x2], x3
        ld1             {v1.4h}, [x2], x3
        subs            w5,  w5,  #2
        st1             {v0.4h}, [x0], x1
        st1             {v1.4h}, [x0], x1
        b.gt            4b
        ret
80:
        AARCH64_VALID_JUMP_TARGET
        add             x8,  x0,  x1
        lsl             x1,  x1,  #1
        add             x9,  x2,  x3
        lsl             x3,  x3,  #1
8:
        ld1             {v0.8h}, [x2], x3
        ld1             {v1.8h}, [x9], x3
        subs            w5,  w5,  #2
        st1             {v0.8h}, [x0], x1
        st1             {v1.8h}, [x8], x1
        b.gt            8b
        ret
160:
        AARCH64_VALID_JUMP_TARGET
16:
        ldp             x6,  x7,  [x2]
        ldp             x8,  x9,  [x2, #16]
        stp             x6,  x7,  [x0]
        subs            w5,  w5,  #1
        stp             x8,  x9,  [x0, #16]
        add             x2,  x2,  x3
        add             x0,  x0,  x1
        b.gt            16b
        ret
320:
        AARCH64_VALID_JUMP_TARGET
32:
        ldp             x6,  x7,  [x2]
        ldp             x8,  x9,  [x2, #16]
        stp             x6,  x7,  [x0]
        ldp             x10, x11, [x2, #32]
        stp             x8,  x9,  [x0, #16]
        subs            w5,  w5,  #1
        ldp             x12, x13, [x2, #48]
        stp             x10, x11, [x0, #32]
        stp             x12, x13, [x0, #48]
        add             x2,  x2,  x3
        add             x0,  x0,  x1
        b.gt            32b
        ret
640:
        AARCH64_VALID_JUMP_TARGET
64:
        ldp             q0,  q1,  [x2]
        ldp             q2,  q3,  [x2, #32]
        stp             q0,  q1,  [x0]
        ldp             q4,  q5,  [x2, #64]
        stp             q2,  q3,  [x0, #32]
        ldp             q6,  q7,  [x2, #96]
        subs            w5,  w5,  #1
        stp             q4,  q5,  [x0, #64]
        stp             q6,  q7,  [x0, #96]
        add             x2,  x2,  x3
        add             x0,  x0,  x1
        b.gt            64b
        ret
1280:
        AARCH64_VALID_JUMP_TARGET
128:
        ldp             q0,  q1,  [x2]
        ldp             q2,  q3,  [x2, #32]
        stp             q0,  q1,  [x0]
        ldp             q4,  q5,  [x2, #64]
        stp             q2,  q3,  [x0, #32]
        ldp             q6,  q7,  [x2, #96]
        subs            w5,  w5,  #1
        stp             q4,  q5,  [x0, #64]
        ldp             q16, q17, [x2, #128]
        stp             q6,  q7,  [x0, #96]
        ldp             q18, q19, [x2, #160]
        stp             q16, q17, [x0, #128]
        ldp             q20, q21, [x2, #192]
        stp             q18, q19, [x0, #160]
        ldp             q22, q23, [x2, #224]
        stp             q20, q21, [x0, #192]
        stp             q22, q23, [x0, #224]
        add             x2,  x2,  x3
        add             x0,  x0,  x1
        b.gt            128b
        ret
endfunc

jumptable put_16bpc_tbl
        .word 1280b - put_16bpc_tbl
        .word 640b  - put_16bpc_tbl
        .word 320b  - put_16bpc_tbl
        .word 160b  - put_16bpc_tbl
        .word 80b   - put_16bpc_tbl
        .word 40b   - put_16bpc_tbl
        .word 20b   - put_16bpc_tbl
endjumptable


function put_bilin_16bpc_neon, export=1
        ldr             w8,  [sp]
        dup             v1.8h,   w6
        dup             v3.8h,   w7
        mov             w10, #16
        sub             w9,  w10, w6
        sub             w10, w10, w7
        dup             v0.8h,   w9
        dup             v2.8h,   w10

        clz             w8,   w8       // bitdepth_max
        clz             w9,  w4
        sub             w8,   w8,  #18 // intermediate_bits = clz(bitdepth_max) - 18
        mov             w11, #4
        sub             w9,  w9,  #24
        sub             w11, w11, w8  // 4 - intermediate_bits
        add             w12, w8, #4   // 4 + intermediate_bits
        cbnz            w6, L(put_bilin_h)
        cbnz            w7, L(put_bilin_v)
        b               put_16bpc_neon

L(put_bilin_h):
        cbnz            w7, L(put_bilin_hv)

        movrel          x10, put_bilin_h_tbl
        dup             v31.8h,  w11      // 4 - intermediate_bits
        ldrsw           x9,  [x10, x9, lsl #2]
        neg             v31.8h,  v31.8h   // -(4-intermediate_bits)
        dup             v30.8h,  w8   // intermediate_bits
        add             x10, x10, x9
        neg             v30.8h,  v30.8h   // -intermediate_bits
        br              x10

20:     // 2xN h
        AARCH64_VALID_JUMP_TARGET
        add             x9,  x0,  x1
        add             x10,  x2,  x3
        lsl             x1,  x1,  #1
        lsl             x3,  x3,  #1
2:
        ld1             {v4.4h},  [x2], x3
        ld1             {v6.4h},  [x10], x3
        ext             v5.8b,   v4.8b,   v4.8b,   #2
        ext             v7.8b,   v6.8b,   v6.8b,   #2
        trn1            v4.2s,   v4.2s,   v6.2s
        trn1            v5.2s,   v5.2s,   v7.2s
        subs            w5,  w5,  #2
        mul             v4.4h,   v4.4h,   v0.4h
        mla             v4.4h,   v5.4h,   v1.4h
        urshl           v4.4h,   v4.4h,   v31.4h
        urshl           v4.4h,   v4.4h,   v30.4h
        st1             {v4.s}[0], [x0], x1
        st1             {v4.s}[1], [x9], x1
        b.gt            2b
        ret

40:     // 4xN h
        AARCH64_VALID_JUMP_TARGET
        add             x9,  x0,  x1
        add             x10,  x2,  x3
        lsl             x1,  x1,  #1
        lsl             x3,  x3,  #1
4:
        ld1             {v4.8h}, [x2], x3
        ld1             {v6.8h}, [x10], x3
        ext             v5.16b,  v4.16b,  v4.16b,  #2
        ext             v7.16b,  v6.16b,  v6.16b,  #2
        trn1            v4.2d,   v4.2d,   v6.2d
        trn1            v5.2d,   v5.2d,   v7.2d
        subs            w5,  w5,  #2
        mul             v4.8h,   v4.8h,   v0.8h
        mla             v4.8h,   v5.8h,   v1.8h
        urshl           v4.8h,   v4.8h,   v31.8h
        urshl           v4.8h,   v4.8h,   v30.8h
        st1             {v4.8b},   [x0], x1
        st1             {v4.d}[1], [x9], x1
        b.gt            4b
        ret

80:     // 8xN h
        AARCH64_VALID_JUMP_TARGET
        add             x9,  x0,  x1
        add             x10,  x2,  x3
        lsl             x1,  x1,  #1
        lsl             x3,  x3,  #1
8:
        ldr             h5,  [x2, #16]
        ldr             h7,  [x10, #16]
        ld1             {v4.8h}, [x2], x3
        ld1             {v6.8h}, [x10], x3
        ext             v5.16b,  v4.16b,  v5.16b,  #2
        ext             v7.16b,  v6.16b,  v7.16b,  #2
        subs            w5,  w5,  #2
        mul             v4.8h,   v4.8h,   v0.8h
        mla             v4.8h,   v5.8h,   v1.8h
        mul             v6.8h,   v6.8h,   v0.8h
        mla             v6.8h,   v7.8h,   v1.8h
        urshl           v4.8h,   v4.8h,   v31.8h
        urshl           v6.8h,   v6.8h,   v31.8h
        urshl           v4.8h,   v4.8h,   v30.8h
        urshl           v6.8h,   v6.8h,   v30.8h
        st1             {v4.8h}, [x0], x1
        st1             {v6.8h}, [x9], x1
        b.gt            8b
        ret
160:
320:
640:
1280:   // 16xN, 32xN, ... h
        AARCH64_VALID_JUMP_TARGET
        add             x9,  x0,  x1
        add             x10,  x2,  x3
        lsl             x3,  x3,  #1

        sub             x3,  x3,  w4, uxtw #1
        sub             x3,  x3,  #16
        lsl             x1,  x1,  #1
        sub             x1,  x1,  w4, uxtw #1
161:
        ld1             {v16.8h},  [x2], #16
        ld1             {v21.8h},  [x10], #16
        mov             w6, w4

16:
        ld1             {v17.8h, v18.8h},  [x2], #32
        ld1             {v22.8h, v23.8h},  [x10], #32
        ext             v19.16b, v16.16b, v17.16b, #2
        ext             v20.16b, v17.16b, v18.16b, #2
        ext             v24.16b, v21.16b, v22.16b, #2
        ext             v25.16b, v22.16b, v23.16b, #2
        mul             v16.8h,  v16.8h,  v0.8h
        mla             v16.8h,  v19.8h,  v1.8h
        mul             v17.8h,  v17.8h,  v0.8h
        mla             v17.8h,  v20.8h,  v1.8h
        mul             v21.8h,  v21.8h,  v0.8h
        mla             v21.8h,  v24.8h,  v1.8h
        mul             v22.8h,  v22.8h,  v0.8h
        mla             v22.8h,  v25.8h,  v1.8h
        urshl           v16.8h,  v16.8h,  v31.8h
        urshl           v17.8h,  v17.8h,  v31.8h
        urshl           v21.8h,  v21.8h,  v31.8h
        urshl           v22.8h,  v22.8h,  v31.8h
        subs            w6, w6, #16
        urshl           v16.8h,  v16.8h,  v30.8h
        urshl           v17.8h,  v17.8h,  v30.8h
        urshl           v21.8h,  v21.8h,  v30.8h
        urshl           v22.8h,  v22.8h,  v30.8h
        st1             {v16.8h, v17.8h}, [x0], #32
        st1             {v21.8h, v22.8h}, [x9], #32
        b.le            9f

        mov             v16.16b, v18.16b
        mov             v21.16b, v23.16b
        b               16b

9:
        add             x0,  x0,  x1
        add             x9,  x9,  x1
        add             x2,  x2,  x3
        add             x10,  x10,  x3

        subs            w5,  w5,  #2
        b.gt            161b
        ret
endfunc

jumptable put_bilin_h_tbl
        .word 1280b - put_bilin_h_tbl
        .word 640b  - put_bilin_h_tbl
        .word 320b  - put_bilin_h_tbl
        .word 160b  - put_bilin_h_tbl
        .word 80b   - put_bilin_h_tbl
        .word 40b   - put_bilin_h_tbl
        .word 20b   - put_bilin_h_tbl
endjumptable


function L(put_bilin_v)
        cmp             w5,  #4
        movrel          x10, put_bilin_v_tbl
        ldrsw           x9,  [x10, x9, lsl #2]
        add             x10, x10, x9
        br              x10

20:     // 2xN v
        AARCH64_VALID_JUMP_TARGET
        cmp             w5,  #2
        add             x9,  x0,  x1
        add             x10,  x2,  x3
        lsl             x3,  x3,  #1
        lsl             x1,  x1,  #1

        // 2x2 v
        ld1r            {v16.4s}, [x2], x3
        b.gt            24f
22:
        ld1r            {v17.4s}, [x10], x3
        ld1r            {v18.4s}, [x2], x3
        trn1            v16.2s,  v16.2s,  v17.2s
        trn1            v17.2s,  v17.2s,  v18.2s
        mul             v4.4h,   v16.4h,  v2.4h
        mla             v4.4h,   v17.4h,  v3.4h
        urshr           v4.8h,   v4.8h,   #4
        str             s4,        [x0]
        st1             {v4.s}[1], [x9]
        ret
24:     // 2x4, 2x6, 2x8, ... v
        ld1r            {v17.4s}, [x10], x3
        ld1r            {v18.4s}, [x2], x3
        ld1r            {v19.4s}, [x10], x3
        ld1r            {v20.4s}, [x2], x3
        sub             w5,  w5,  #4
        trn1            v16.2s,  v16.2s,  v17.2s
        trn1            v17.2s,  v17.2s,  v18.2s
        trn1            v18.2s,  v18.2s,  v19.2s
        trn1            v19.2s,  v19.2s,  v20.2s
        trn1            v16.2d,  v16.2d,  v18.2d
        trn1            v17.2d,  v17.2d,  v19.2d
        mul             v4.8h,   v16.8h,  v2.8h
        mla             v4.8h,   v17.8h,  v3.8h
        cmp             w5,  #2
        urshr           v4.8h,   v4.8h,   #4
        st1             {v4.s}[0], [x0], x1
        st1             {v4.s}[1], [x9], x1
        st1             {v4.s}[2], [x0], x1
        st1             {v4.s}[3], [x9], x1
        b.lt            0f
        mov             v16.8b,  v20.8b
        b.eq            22b
        b               24b
0:
        ret

40:     // 4xN v
        AARCH64_VALID_JUMP_TARGET
        add             x9,  x0,  x1
        add             x10,  x2,  x3
        lsl             x3,  x3,  #1
        lsl             x1,  x1,  #1
        ld1             {v16.4h}, [x2], x3
4:
        ld1             {v17.4h}, [x10], x3
        ld1             {v18.4h}, [x2], x3
        trn1            v16.2d,  v16.2d,  v17.2d
        trn1            v17.2d,  v17.2d,  v18.2d
        mul             v4.8h,   v16.8h,  v2.8h
        mla             v4.8h,   v17.8h,  v3.8h
        subs            w5,  w5,  #2
        urshr           v4.8h,   v4.8h,   #4
        st1             {v4.8b},   [x0], x1
        st1             {v4.d}[1], [x9], x1
        b.le            0f
        mov             v16.8b,  v18.8b
        b               4b
0:
        ret

80:     // 8xN v
        AARCH64_VALID_JUMP_TARGET
        add             x9,  x0,  x1
        add             x10,  x2,  x3
        lsl             x3,  x3,  #1
        lsl             x1,  x1,  #1
        ld1             {v16.8h}, [x2], x3
8:
        ld1             {v17.8h}, [x10], x3
        ld1             {v18.8h}, [x2], x3
        mul             v4.8h,   v16.8h,  v2.8h
        mla             v4.8h,   v17.8h,  v3.8h
        mul             v5.8h,   v17.8h,  v2.8h
        mla             v5.8h,   v18.8h,  v3.8h
        subs            w5,  w5,  #2
        urshr           v4.8h,   v4.8h,   #4
        urshr           v5.8h,   v5.8h,   #4
        st1             {v4.8h}, [x0], x1
        st1             {v5.8h}, [x9], x1
        b.le            0f
        mov             v16.16b, v18.16b
        b               8b
0:
        ret

160:    // 16xN, 32xN, ...
320:
640:
1280:
        AARCH64_VALID_JUMP_TARGET
        mov             w7, w5
1:
        add             x9, x0, x1
        add             x10, x2, x3
        lsl             x3, x3, #1
        lsl             x1, x1, #1

        ld1             {v16.8h, v17.8h}, [x2], x3
2:
        ld1             {v18.8h, v19.8h}, [x10], x3
        ld1             {v20.8h, v21.8h}, [x2], x3
        mul             v4.8h,   v16.8h,  v2.8h
        mla             v4.8h,   v18.8h,  v3.8h
        mul             v5.8h,   v17.8h,  v2.8h
        mla             v5.8h,   v19.8h,  v3.8h
        mul             v6.8h,   v18.8h,  v2.8h
        mla             v6.8h,   v20.8h,  v3.8h
        mul             v7.8h,   v19.8h,  v2.8h
        mla             v7.8h,   v21.8h,  v3.8h
        subs            w5,  w5,  #2
        urshr           v4.8h,   v4.8h,   #4
        urshr           v5.8h,   v5.8h,   #4
        urshr           v6.8h,   v6.8h,   #4
        urshr           v7.8h,   v7.8h,   #4
        st1             {v4.8h, v5.8h}, [x0], x1
        st1             {v6.8h, v7.8h}, [x9], x1
        b.le            9f
        mov             v16.16b, v20.16b
        mov             v17.16b, v21.16b
        b               2b
9:
        subs            w4,  w4,  #16
        b.le            0f
        asr             x3, x3, #1
        asr             x1, x1, #1
        msub            x2, x3, x7, x2
        msub            x0, x1, x7, x0
        sub             x2, x2, x3, lsl #1
        mov             w5,  w7
        add             x2, x2, #32
        add             x0, x0, #32
        b               1b
0:
        ret
endfunc

jumptable put_bilin_v_tbl
        .word 1280b - put_bilin_v_tbl
        .word 640b  - put_bilin_v_tbl
        .word 320b  - put_bilin_v_tbl
        .word 160b  - put_bilin_v_tbl
        .word 80b   - put_bilin_v_tbl
        .word 40b   - put_bilin_v_tbl
        .word 20b   - put_bilin_v_tbl
endjumptable

function L(put_bilin_hv)
        movrel          x10, put_bilin_hv_tbl
        dup             v31.8h,  w11      // 4 - intermediate_bits
        ldrsw           x9,  [x10, x9, lsl #2]
        neg             v31.8h,  v31.8h   // -(4-intermediate_bits)
        dup             v30.4s,  w12      // 4 + intermediate_bits
        add             x10, x10, x9
        neg             v30.4s,  v30.4s   // -(4+intermediate_bits)
        br              x10

20:     // 2xN hv
        AARCH64_VALID_JUMP_TARGET
        add             x10, x2, x3
        add             x9, x0, x1
        lsl             x3, x3, #1
        lsl             x1, x1, #1

        ld1             {v20.4h},  [x2], x3
        ext             v21.8b,  v20.8b,  v20.8b,  #2
        mul             v16.4h,  v20.4h,  v0.4h
        mla             v16.4h,  v21.4h,  v1.4h
        urshl           v16.4h,  v16.4h,  v31.4h

2:
        ld1             {v22.4h},  [x10], x3
        ld1             {v24.4h},  [x2], x3
        ext             v23.8b,  v22.8b,  v22.8b,  #2
        ext             v25.8b,  v24.8b,  v24.8b,  #2
        trn1            v22.2s,  v22.2s,  v24.2s
        trn1            v23.2s,  v23.2s,  v25.2s
        mul             v17.4h,  v22.4h,  v0.4h
        mla             v17.4h,  v23.4h,  v1.4h
        urshl           v17.4h,  v17.4h,  v31.4h

        trn1            v16.2s,  v16.2s,  v17.2s

        umull           v4.4s,   v16.4h,  v2.4h
        umlal           v4.4s,   v17.4h,  v3.4h
        urshl           v4.4s,   v4.4s,   v30.4s
        xtn             v4.4h,   v4.4s
        subs            w5,  w5,  #2
        st1             {v4.s}[0], [x0], x1
        st1             {v4.s}[1], [x9], x1
        b.le            0f
        trn2            v16.2s,  v17.2s,  v17.2s
        b               2b
0:
        ret

40:     // 4xN hv
        AARCH64_VALID_JUMP_TARGET
        add             x10, x2, x3
        add             x9, x0, x1
        lsl             x3, x3, #1
        lsl             x1, x1, #1

        ld1             {v20.8h},  [x2], x3
        ext             v21.16b, v20.16b, v20.16b, #2
        mul             v16.4h,  v20.4h,  v0.4h
        mla             v16.4h,  v21.4h,  v1.4h
        urshl           v16.4h,  v16.4h,  v31.4h

4:
        ld1             {v22.8h},  [x10], x3
        ld1             {v24.8h},  [x2], x3
        ext             v23.16b, v22.16b, v22.16b, #2
        ext             v25.16b, v24.16b, v24.16b, #2
        trn1            v22.2d,  v22.2d,  v24.2d
        trn1            v23.2d,  v23.2d,  v25.2d
        mul             v17.8h,  v22.8h,  v0.8h
        mla             v17.8h,  v23.8h,  v1.8h
        urshl           v17.8h,  v17.8h,  v31.8h

        trn1            v16.2d,  v16.2d,  v17.2d

        umull           v4.4s,   v16.4h,  v2.4h
        umlal           v4.4s,   v17.4h,  v3.4h
        umull2          v5.4s,   v16.8h,  v2.8h
        umlal2          v5.4s,   v17.8h,  v3.8h
        urshl           v4.4s,   v4.4s,   v30.4s
        urshl           v5.4s,   v5.4s,   v30.4s
        uzp1            v4.8h,   v4.8h,   v5.8h  // Same as xtn, xtn2
        subs            w5,  w5,  #2
        st1             {v4.8b},   [x0], x1
        st1             {v4.d}[1], [x9], x1
        b.le            0f
        trn2            v16.2d,  v17.2d,  v17.2d
        b               4b
0:
        ret

80:     // 8xN, 16xN, ... hv
160:
320:
640:
1280:
        AARCH64_VALID_JUMP_TARGET
        mov             w7, w5

1:
        add             x10, x2, x3
        add             x9, x0, x1
        lsl             x3, x3, #1
        lsl             x1, x1, #1

        ldr             h21, [x2, #16]
        ld1             {v20.8h},  [x2], x3
        ext             v21.16b, v20.16b, v21.16b, #2
        mul             v16.8h,  v20.8h,  v0.8h
        mla             v16.8h,  v21.8h,  v1.8h
        urshl           v16.8h,  v16.8h,  v31.8h

2:
        ldr             h23, [x10, #16]
        ld1             {v22.8h},  [x10], x3
        ldr             h25, [x2, #16]
        ld1             {v24.8h},  [x2], x3
        ext             v23.16b, v22.16b, v23.16b, #2
        ext             v25.16b, v24.16b, v25.16b, #2
        mul             v17.8h,  v22.8h,  v0.8h
        mla             v17.8h,  v23.8h,  v1.8h
        mul             v18.8h,  v24.8h,  v0.8h
        mla             v18.8h,  v25.8h,  v1.8h
        urshl           v17.8h,  v17.8h,  v31.8h
        urshl           v18.8h,  v18.8h,  v31.8h

        umull           v4.4s,   v16.4h,  v2.4h
        umlal           v4.4s,   v17.4h,  v3.4h
        umull2          v5.4s,   v16.8h,  v2.8h
        umlal2          v5.4s,   v17.8h,  v3.8h
        umull           v6.4s,   v17.4h,  v2.4h
        umlal           v6.4s,   v18.4h,  v3.4h
        umull2          v7.4s,   v17.8h,  v2.8h
        umlal2          v7.4s,   v18.8h,  v3.8h
        urshl           v4.4s,   v4.4s,   v30.4s
        urshl           v5.4s,   v5.4s,   v30.4s
        urshl           v6.4s,   v6.4s,   v30.4s
        urshl           v7.4s,   v7.4s,   v30.4s
        uzp1            v4.8h,   v4.8h,   v5.8h  // Same as xtn, xtn2
        uzp1            v5.8h,   v6.8h,   v7.8h  // Ditto
        subs            w5,  w5,  #2
        st1             {v4.8h}, [x0], x1
        st1             {v5.8h}, [x9], x1
        b.le            9f
        mov             v16.16b, v18.16b
        b               2b
9:
        subs            w4,  w4,  #8
        b.le            0f
        asr             x3,  x3,  #1
        asr             x1,  x1,  #1
        msub            x2,  x3,  x7,  x2
        msub            x0,  x1,  x7,  x0
        sub             x2,  x2,  x3,  lsl #1
        mov             w5,  w7
        add             x2,  x2,  #16
        add             x0,  x0,  #16
        b               1b
0:
        ret
endfunc

jumptable put_bilin_hv_tbl
        .word 1280b - put_bilin_hv_tbl
        .word 640b  - put_bilin_hv_tbl
        .word 320b  - put_bilin_hv_tbl
        .word 160b  - put_bilin_hv_tbl
        .word 80b   - put_bilin_hv_tbl
        .word 40b   - put_bilin_hv_tbl
        .word 20b   - put_bilin_hv_tbl
endjumptable


// void dav1d_emu_edge_16bpc_neon(
//         const intptr_t bw, const intptr_t bh,
//         const intptr_t iw, const intptr_t ih,
//         const intptr_t x, const intptr_t y,
//         pixel *dst, const ptrdiff_t dst_stride,
//         const pixel *ref, const ptrdiff_t ref_stride)
function emu_edge_16bpc_neon, export=1
        ldp             x8,  x9,  [sp]

        // ref += iclip(y, 0, ih - 1) * PXSTRIDE(ref_stride)
        // ref += iclip(x, 0, iw - 1)
        sub             x12, x3,  #1           // ih - 1
        cmp             x5,  x3
        sub             x13, x2,  #1           // iw - 1
        csel            x12, x12, x5,  ge      // min(y, ih - 1)
        cmp             x4,  x2
        bic             x12, x12, x12, asr #63 // max(min(y, ih - 1), 0)
        csel            x13, x13, x4,  ge      // min(x, iw - 1)
        bic             x13, x13, x13, asr #63 // max(min(x, iw - 1), 0)
        madd            x8,  x12, x9,  x8      // ref += iclip() * stride
        add             x8,  x8,  x13, lsl #1  // ref += iclip()

        // bottom_ext = iclip(y + bh - ih, 0, bh - 1)
        // top_ext = iclip(-y, 0, bh - 1)
        add             x10, x5,  x1           // y + bh
        neg             x5,  x5                // -y
        sub             x10, x10, x3           // y + bh - ih
        sub             x12, x1,  #1           // bh - 1
        cmp             x10, x1
        bic             x5,  x5,  x5,  asr #63 // max(-y, 0)
        csel            x10, x10, x12, lt      // min(y + bh - ih, bh-1)
        cmp             x5,  x1
        bic             x10, x10, x10, asr #63 // max(min(y + bh - ih, bh-1), 0)
        csel            x5,  x5,  x12, lt      // min(max(-y, 0), bh-1)

        // right_ext = iclip(x + bw - iw, 0, bw - 1)
        // left_ext = iclip(-x, 0, bw - 1)
        add             x11, x4,  x0           // x + bw
        neg             x4,  x4                // -x
        sub             x11, x11, x2           // x + bw - iw
        sub             x13, x0,  #1           // bw - 1
        cmp             x11, x0
        bic             x4,  x4,  x4,  asr #63 // max(-x, 0)
        csel            x11, x11, x13, lt      // min(x + bw - iw, bw-1)
        cmp             x4,  x0
        bic             x11, x11, x11, asr #63 // max(min(x + bw - iw, bw-1), 0)
        csel            x4,  x4,  x13, lt      // min(max(-x, 0), bw - 1)

        // center_h = bh - top_ext - bottom_ext
        // dst += top_ext * PXSTRIDE(dst_stride)
        // center_w = bw - left_ext - right_ext
        sub             x1,  x1,  x5           // bh - top_ext
        madd            x6,  x5,  x7,  x6
        sub             x2,  x0,  x4           // bw - left_ext
        sub             x1,  x1,  x10          // center_h = bh - top_ext - bottom_ext
        sub             x2,  x2,  x11          // center_w = bw - left_ext - right_ext

        mov             x14, x6                // backup of dst

.macro v_loop need_left, need_right
0:
.if \need_left
        ld1r            {v0.8h}, [x8]
        mov             x12, x6                // out = dst
        mov             x3,  x4
        mov             v1.16b,  v0.16b
1:
        subs            x3,  x3,  #16
        st1             {v0.8h, v1.8h}, [x12], #32
        b.gt            1b
.endif
        mov             x13, x8
        add             x12, x6,  x4, lsl #1   // out = dst + left_ext
        mov             x3,  x2
1:
        ld1             {v0.8h, v1.8h, v2.8h, v3.8h}, [x13], #64
        subs            x3,  x3,  #32
        st1             {v0.8h, v1.8h, v2.8h, v3.8h}, [x12], #64
        b.gt            1b
.if \need_right
        add             x3,  x8,  x2, lsl #1   // in + center_w
        sub             x3,  x3,  #2           // in + center_w - 1
        add             x12, x6,  x4, lsl #1   // dst + left_ext
        ld1r            {v0.8h}, [x3]
        add             x12, x12, x2, lsl #1   // out = dst + left_ext + center_w
        mov             x3,  x11
        mov             v1.16b,  v0.16b
1:
        subs            x3,  x3,  #16
        st1             {v0.8h, v1.8h}, [x12], #32
        b.gt            1b
.endif

        subs            x1,  x1,  #1           // center_h--
        add             x6,  x6,  x7
        add             x8,  x8,  x9
        b.gt            0b
.endm

        cbz             x4,  2f
        // need_left
        cbz             x11, 3f
        // need_left + need_right
        v_loop          1,   1
        b               5f

2:
        // !need_left
        cbz             x11, 4f
        // !need_left + need_right
        v_loop          0,   1
        b               5f

3:
        // need_left + !need_right
        v_loop          1,   0
        b               5f

4:
        // !need_left + !need_right
        v_loop          0,   0

5:

        cbz             x10, 3f
        // need_bottom
        sub             x8,  x6,  x7           // ref = dst - stride
        mov             x4,  x0
1:
        ld1             {v0.8h, v1.8h, v2.8h, v3.8h}, [x8], #64
        mov             x3,  x10
2:
        subs            x3,  x3,  #1
        st1             {v0.8h, v1.8h, v2.8h, v3.8h}, [x6], x7
        b.gt            2b
        msub            x6,  x7,  x10,  x6     // dst -= bottom_ext * stride
        subs            x4,  x4,  #32          // bw -= 32
        add             x6,  x6,  #64          // dst += 32
        b.gt            1b

3:
        cbz             x5,  3f
        // need_top
        msub            x6,  x7,  x5,  x14     // dst = stored_dst - top_ext * stride
1:
        ld1             {v0.8h, v1.8h, v2.8h, v3.8h}, [x14], #64
        mov             x3,  x5
2:
        subs            x3,  x3,  #1
        st1             {v0.8h, v1.8h, v2.8h, v3.8h}, [x6], x7
        b.gt            2b
        msub            x6,  x7,  x5,  x6      // dst -= top_ext * stride
        subs            x0,  x0,  #32          // bw -= 32
        add             x6,  x6,  #64          // dst += 32
        b.gt            1b

3:
        ret
endfunc
