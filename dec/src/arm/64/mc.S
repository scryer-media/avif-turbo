/*
 * Copyright © 2018, VideoLAN and dav1d authors
 * Copyright © 2018, Janne Grunau
 * Copyright © 2018, Martin Storsjo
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
// and assumes that x8 is set to (clz(w)-24).
function put_neon
        movrel          x9,  put_tbl
        ldrsw           x8,  [x9, x8, lsl #2]
        add             x9,  x9,  x8
        br              x9

20:
        AARCH64_VALID_JUMP_TARGET
2:
        ldrh            w9, [x2]
        ldrh            w10, [x2, x3]
        add             x2, x2, x3, lsl #1
        subs            w5, w5, #2
        strh            w9, [x0]
        strh            w10, [x0, x1]
        add             x0, x0, x1, lsl #1
        b.gt            2b
        ret
40:
        AARCH64_VALID_JUMP_TARGET
4:
        ldr             w9, [x2]
        ldr             w10, [x2, x3]
        add             x2, x2, x3, lsl #1
        subs            w5, w5, #2
        str             w9, [x0]
        str             w10, [x0, x1]
        add             x0, x0, x1, lsl #1
        b.gt            4b
        ret
80:
        AARCH64_VALID_JUMP_TARGET
8:
        ldr             x9, [x2]
        ldr             x10, [x2, x3]
        add             x2, x2, x3, lsl #1
        subs            w5, w5, #2
        str             x9, [x0]
        str             x10, [x0, x1]
        add             x0, x0, x1, lsl #1
        b.gt            8b
        ret
160:
        AARCH64_VALID_JUMP_TARGET
16:
        ldr             q0, [x2]
        ldr             q1, [x2, x3]
        add             x2, x2, x3, lsl #1
        subs            w5, w5, #2
        str             q0, [x0]
        str             q1, [x0, x1]
        add             x0, x0, x1, lsl #1
        b.gt            16b
        ret
320:
        AARCH64_VALID_JUMP_TARGET
32:
        ldp             q0, q1, [x2]
        add             x2, x2, x3
        stp             q0, q1, [x0]
        add             x0, x0, x1
        ldp             q2, q3, [x2]
        add             x2, x2, x3
        stp             q2, q3, [x0]
        subs            w5, w5, #2
        add             x0, x0, x1
        b.gt            32b
        ret
640:
        AARCH64_VALID_JUMP_TARGET
64:
        ldp             q0, q1, [x2]
        stp             q0, q1, [x0]
        ldp             q2, q3, [x2, #32]
        add             x2, x2, x3
        stp             q2, q3, [x0, #32]
        subs            w5, w5, #1
        add             x0, x0, x1
        b.gt            64b
        ret
1280:
        AARCH64_VALID_JUMP_TARGET
128:
        ldp             q0, q1, [x2]
        stp             q0, q1, [x0]
        ldp             q2, q3, [x2, #32]
        stp             q2, q3, [x0, #32]
        ldp             q4, q5, [x2, #64]
        stp             q4, q5, [x0, #64]
        ldp             q6, q7, [x2, #96]
        add             x2, x2, x3
        stp             q6, q7, [x0, #96]
        subs            w5, w5, #1
        add             x0, x0, x1
        b.gt            128b
        ret
endfunc

jumptable put_tbl
        .word 1280b - put_tbl
        .word 640b  - put_tbl
        .word 320b  - put_tbl
        .word 160b  - put_tbl
        .word 80b   - put_tbl
        .word 40b   - put_tbl
        .word 20b   - put_tbl
endjumptable


function put_bilin_8bpc_neon, export=1
        dup             v1.16b, w6
        dup             v3.16b, w7
        mov             w9,  #16
        sub             w8, w9, w6
        sub             w9, w9, w7
        dup             v0.16b, w8
        dup             v2.16b, w9

        clz             w8,  w4
        sub             w8,  w8,  #24
        cbnz            w6, L(put_bilin_h)
        cbnz            w7, L(put_bilin_v)
        b               put_neon

L(put_bilin_h):
        cbnz            w7, L(put_bilin_hv)

        movrel          x9,  put_bilin_h_tbl
        ldrsw           x8,  [x9, x8, lsl #2]
        add             x9,  x9,  x8
        br              x9

20:     // 2xN h
        AARCH64_VALID_JUMP_TARGET
        add             x8,  x0,  x1
        add             x9,  x2,  x3
        lsl             x1,  x1,  #1
        lsl             x3,  x3,  #1
2:
        ld1r            {v4.4s},  [x2], x3
        ld1r            {v6.4s},  [x9], x3
        ext             v5.8b,  v4.8b,  v4.8b, #1
        ext             v7.8b,  v6.8b,  v6.8b, #1
        trn1            v4.4h,  v4.4h,  v6.4h
        trn1            v5.4h,  v5.4h,  v7.4h
        subs            w5,  w5,  #2
        umull           v4.8h,  v4.8b,  v0.8b
        umlal           v4.8h,  v5.8b,  v1.8b
        uqrshrn         v4.8b,  v4.8h,  #4
        st1             {v4.h}[0], [x0], x1
        st1             {v4.h}[1], [x8], x1
        b.gt            2b
        ret

40:     // 4xN h
        AARCH64_VALID_JUMP_TARGET
        add             x8,  x0,  x1
        add             x9,  x2,  x3
        lsl             x1,  x1,  #1
        lsl             x3,  x3,  #1
4:
        ld1             {v4.8b}, [x2], x3
        ld1             {v6.8b}, [x9], x3
        ext             v5.8b,  v4.8b,  v4.8b, #1
        ext             v7.8b,  v6.8b,  v6.8b, #1
        trn1            v4.2s,  v4.2s,  v6.2s
        trn1            v5.2s,  v5.2s,  v7.2s
        subs            w5,  w5,  #2
        umull           v4.8h,  v4.8b,  v0.8b
        umlal           v4.8h,  v5.8b,  v1.8b
        uqrshrn         v4.8b,  v4.8h,  #4
        st1             {v4.s}[0], [x0], x1
        st1             {v4.s}[1], [x8], x1
        b.gt            4b
        ret

80:     // 8xN h
        AARCH64_VALID_JUMP_TARGET
        add             x8,  x0,  x1
        add             x9,  x2,  x3
        lsl             x1,  x1,  #1
        lsl             x3,  x3,  #1
8:
        ld1             {v4.16b}, [x2], x3
        ld1             {v6.16b}, [x9], x3
        ext             v5.16b, v4.16b, v4.16b, #1
        ext             v7.16b, v6.16b, v6.16b, #1
        subs            w5,  w5,  #2
        umull           v4.8h,  v4.8b,  v0.8b
        umull           v6.8h,  v6.8b,  v0.8b
        umlal           v4.8h,  v5.8b,  v1.8b
        umlal           v6.8h,  v7.8b,  v1.8b
        uqrshrn         v4.8b,  v4.8h,  #4
        uqrshrn         v6.8b,  v6.8h,  #4
        st1             {v4.8b}, [x0], x1
        st1             {v6.8b}, [x8], x1
        b.gt            8b
        ret
160:
320:
640:
1280:   // 16xN, 32xN, ... h
        AARCH64_VALID_JUMP_TARGET
        add             x8,  x0,  x1
        add             x9,  x2,  x3
        lsl             x3,  x3,  #1

        sub             x3,  x3,  w4, uxtw
        sub             x3,  x3,  #8
        lsl             x1,  x1,  #1
        sub             x1,  x1,  w4, uxtw
161:
        ld1             {v16.d}[1],  [x2], #8
        ld1             {v20.d}[1],  [x9], #8
        mov             w6, w4

16:
        ld1             {v18.16b},  [x2], #16
        ld1             {v22.16b},  [x9], #16
        ext             v17.16b, v16.16b, v18.16b, #8
        ext             v19.16b, v16.16b, v18.16b, #9
        ext             v21.16b, v20.16b, v22.16b, #8
        ext             v23.16b, v20.16b, v22.16b, #9
        umull           v16.8h,  v17.8b,  v0.8b
        umull2          v17.8h,  v17.16b, v0.16b
        umull           v20.8h,  v21.8b,  v0.8b
        umull2          v21.8h,  v21.16b, v0.16b
        umlal           v16.8h,  v19.8b,  v1.8b
        umlal2          v17.8h,  v19.16b, v1.16b
        umlal           v20.8h,  v23.8b,  v1.8b
        umlal2          v21.8h,  v23.16b, v1.16b
        subs            w6, w6, #16
        uqrshrn         v16.8b,  v16.8h, #4
        uqrshrn2        v16.16b, v17.8h, #4
        uqrshrn         v20.8b,  v20.8h, #4
        uqrshrn2        v20.16b, v21.8h, #4
        st1             {v16.16b}, [x0], #16
        st1             {v20.16b}, [x8], #16
        b.le            9f

        mov             v16.16b, v18.16b
        mov             v20.16b, v22.16b
        b               16b

9:
        add             x0,  x0,  x1
        add             x8,  x8,  x1
        add             x2,  x2,  x3
        add             x9,  x9,  x3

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
        movrel          x9,  put_bilin_v_tbl
        ldrsw           x8,  [x9, x8, lsl #2]
        add             x9,  x9,  x8
        br              x9

20:     // 2xN v
        AARCH64_VALID_JUMP_TARGET
        cmp             w5,  #2
        add             x8,  x0,  x1
        add             x9,  x2,  x3
        lsl             x3,  x3,  #1
        lsl             x1,  x1,  #1

        // 2x2 v
        ld1r            {v16.8h}, [x2], x3
        b.gt            24f
22:
        ld1r            {v17.8h}, [x9], x3
        ld1r            {v18.8h}, [x2], x3
        trn1            v16.4h, v16.4h, v17.4h
        trn1            v17.4h, v17.4h, v18.4h
        umull           v4.8h,  v16.8b,  v2.8b
        umlal           v4.8h,  v17.8b,  v3.8b
        uqrshrn         v4.8b,  v4.8h,  #4
        str             h4,        [x0]
        st1             {v4.h}[1], [x8]
        ret
24:     // 2x4, 2x6, 2x8, ... v
        ld1r            {v17.8h}, [x9], x3
        ld1r            {v18.8h}, [x2], x3
        ld1r            {v19.8h}, [x9], x3
        ld1r            {v20.8h}, [x2], x3
        sub             w5,  w5,  #4
        trn1            v16.4h, v16.4h, v17.4h
        trn1            v17.4h, v17.4h, v18.4h
        trn1            v18.4h, v18.4h, v19.4h
        trn1            v19.4h, v19.4h, v20.4h
        trn1            v16.2s, v16.2s, v18.2s
        trn1            v17.2s, v17.2s, v19.2s
        umull           v4.8h,  v16.8b,  v2.8b
        umlal           v4.8h,  v17.8b,  v3.8b
        cmp             w5,  #2
        uqrshrn         v4.8b,  v4.8h,  #4
        st1             {v4.h}[0], [x0], x1
        st1             {v4.h}[1], [x8], x1
        st1             {v4.h}[2], [x0], x1
        st1             {v4.h}[3], [x8], x1
        b.lt            0f
        mov             v16.8b, v20.8b
        b.eq            22b
        b               24b
0:
        ret

40:     // 4xN v
        AARCH64_VALID_JUMP_TARGET
        add             x8,  x0,  x1
        add             x9,  x2,  x3
        lsl             x3,  x3,  #1
        lsl             x1,  x1,  #1
        ld1r            {v16.4s}, [x2], x3
4:
        ld1r            {v17.4s}, [x9], x3
        ld1r            {v18.4s}, [x2], x3
        trn1            v16.2s, v16.2s, v17.2s
        trn1            v17.2s, v17.2s, v18.2s
        umull           v4.8h,  v16.8b,  v2.8b
        umlal           v4.8h,  v17.8b,  v3.8b
        subs            w5,  w5,  #2
        uqrshrn         v4.8b,  v4.8h,  #4
        st1             {v4.s}[0], [x0], x1
        st1             {v4.s}[1], [x8], x1
        b.le            0f
        mov             v16.8b, v18.8b
        b               4b
0:
        ret

80:     // 8xN v
        AARCH64_VALID_JUMP_TARGET
        add             x8,  x0,  x1
        add             x9,  x2,  x3
        lsl             x3,  x3,  #1
        lsl             x1,  x1,  #1
        ld1             {v16.8b}, [x2], x3
8:
        ld1             {v17.8b}, [x9], x3
        ld1             {v18.8b}, [x2], x3
        umull           v4.8h,  v16.8b,  v2.8b
        umull           v5.8h,  v17.8b,  v2.8b
        umlal           v4.8h,  v17.8b,  v3.8b
        umlal           v5.8h,  v18.8b,  v3.8b
        subs            w5,  w5,  #2
        uqrshrn         v4.8b,  v4.8h,  #4
        uqrshrn         v5.8b,  v5.8h,  #4
        st1             {v4.8b}, [x0], x1
        st1             {v5.8b}, [x8], x1
        b.le            0f
        mov             v16.8b, v18.8b
        b               8b
0:
        ret

160:    // 16xN, 32xN, ...
320:
640:
1280:
        AARCH64_VALID_JUMP_TARGET
        mov             w7,  w5
1:
        add             x8, x0, x1
        add             x9, x2, x3
        lsl             x3, x3, #1
        lsl             x1, x1, #1

        ld1             {v16.16b}, [x2], x3
2:
        ld1             {v17.16b}, [x9], x3
        ld1             {v18.16b}, [x2], x3
        umull           v4.8h,  v16.8b,  v2.8b
        umull2          v5.8h,  v16.16b, v2.16b
        umull           v6.8h,  v17.8b,  v2.8b
        umull2          v7.8h,  v17.16b, v2.16b
        umlal           v4.8h,  v17.8b,  v3.8b
        umlal2          v5.8h,  v17.16b, v3.16b
        umlal           v6.8h,  v18.8b,  v3.8b
        umlal2          v7.8h,  v18.16b, v3.16b
        subs            w5,  w5,  #2
        uqrshrn         v4.8b,  v4.8h,  #4
        uqrshrn2        v4.16b, v5.8h,  #4
        uqrshrn         v6.8b,  v6.8h,  #4
        uqrshrn2        v6.16b, v7.8h,  #4
        st1             {v4.16b}, [x0], x1
        st1             {v6.16b}, [x8], x1
        b.le            9f
        mov             v16.16b, v18.16b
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
        add             x2, x2, #16
        add             x0, x0, #16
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
        uxtl            v2.8h, v2.8b
        uxtl            v3.8h, v3.8b
        movrel          x9,  put_bilin_hv_tbl
        ldrsw           x8,  [x9, x8, lsl #2]
        add             x9,  x9,  x8
        br              x9

20:     // 2xN hv
        AARCH64_VALID_JUMP_TARGET
        add             x9, x2, x3
        add             x8, x0, x1
        lsl             x3, x3, #1
        lsl             x1, x1, #1

        ld1r            {v28.4s},  [x2], x3
        ext             v29.8b, v28.8b, v28.8b, #1
        umull           v16.8h, v28.8b, v0.8b
        umlal           v16.8h, v29.8b, v1.8b

2:
        ld1r            {v28.4s},  [x9], x3
        ld1r            {v30.4s},  [x2], x3
        ext             v29.8b, v28.8b, v28.8b, #1
        ext             v31.8b, v30.8b, v30.8b, #1
        trn1            v28.4h, v28.4h, v30.4h
        trn1            v29.4h, v29.4h, v31.4h
        umull           v17.8h, v28.8b, v0.8b
        umlal           v17.8h, v29.8b, v1.8b

        trn1            v16.2s, v16.2s, v17.2s

        mul             v4.4h,  v16.4h, v2.4h
        mla             v4.4h,  v17.4h, v3.4h
        uqrshrn         v4.8b,  v4.8h,  #8
        subs            w5,  w5,  #2
        st1             {v4.h}[0], [x0], x1
        st1             {v4.h}[1], [x8], x1
        b.le            0f
        trn2            v16.2s, v17.2s, v17.2s
        b               2b
0:
        ret

40:     // 4xN hv
        AARCH64_VALID_JUMP_TARGET
        add             x9, x2, x3
        add             x8, x0, x1
        lsl             x3, x3, #1
        lsl             x1, x1, #1

        ld1             {v28.8b},  [x2], x3
        ext             v29.8b, v28.8b, v28.8b, #1
        umull           v16.8h, v28.8b, v0.8b
        umlal           v16.8h, v29.8b, v1.8b

4:
        ld1             {v28.8b},  [x9], x3
        ld1             {v30.8b},  [x2], x3
        ext             v29.8b, v28.8b, v28.8b, #1
        ext             v31.8b, v30.8b, v30.8b, #1
        trn1            v28.2s, v28.2s, v30.2s
        trn1            v29.2s, v29.2s, v31.2s
        umull           v17.8h, v28.8b, v0.8b
        umlal           v17.8h, v29.8b, v1.8b

        trn1            v16.2d, v16.2d, v17.2d

        mul             v4.8h,  v16.8h, v2.8h
        mla             v4.8h,  v17.8h, v3.8h
        subs            w5,  w5,  #2
        uqrshrn         v4.8b,  v4.8h,  #8
        st1             {v4.s}[0], [x0], x1
        st1             {v4.s}[1], [x8], x1
        b.le            0f
        trn2            v16.2d, v17.2d, v17.2d
        b               4b
0:
        ret

80:     // 8xN, 16xN, ... hv
160:
320:
640:
1280:
        AARCH64_VALID_JUMP_TARGET
        mov             w7,  w5

1:
        add             x9, x2, x3
        add             x8, x0, x1
        lsl             x3, x3, #1
        lsl             x1, x1, #1

        ld1             {v28.16b},  [x2], x3
        ext             v29.16b, v28.16b, v28.16b, #1
        umull           v16.8h, v28.8b, v0.8b
        umlal           v16.8h, v29.8b, v1.8b

2:
        ld1             {v28.16b},  [x9], x3
        ld1             {v30.16b},  [x2], x3
        ext             v29.16b, v28.16b, v28.16b, #1
        ext             v31.16b, v30.16b, v30.16b, #1
        umull           v17.8h, v28.8b, v0.8b
        umlal           v17.8h, v29.8b, v1.8b
        umull           v18.8h, v30.8b, v0.8b
        umlal           v18.8h, v31.8b, v1.8b

        mul             v4.8h,  v16.8h, v2.8h
        mla             v4.8h,  v17.8h, v3.8h
        mul             v5.8h,  v17.8h, v2.8h
        mla             v5.8h,  v18.8h, v3.8h
        subs            w5,  w5,  #2
        uqrshrn         v4.8b,  v4.8h,  #8
        uqrshrn         v5.8b,  v5.8h,  #8
        st1             {v4.8b}, [x0], x1
        st1             {v5.8b}, [x8], x1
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
        add             x2,  x2,  #8
        add             x0,  x0,  #8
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


// void dav1d_emu_edge_8bpc_neon(
//         const intptr_t bw, const intptr_t bh,
//         const intptr_t iw, const intptr_t ih,
//         const intptr_t x, const intptr_t y,
//         pixel *dst, const ptrdiff_t dst_stride,
//         const pixel *ref, const ptrdiff_t ref_stride)
function emu_edge_8bpc_neon, export=1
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
        add             x8,  x8,  x13          // ref += iclip()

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
        ld1r            {v0.16b}, [x8]
        mov             x12, x6                // out = dst
        mov             x3,  x4
1:
        subs            x3,  x3,  #16
        st1             {v0.16b}, [x12], #16
        b.gt            1b
.endif
        mov             x13, x8
        add             x12, x6,  x4           // out = dst + left_ext
        mov             x3,  x2
1:
        ld1             {v0.16b, v1.16b}, [x13], #32
        subs            x3,  x3,  #32
        st1             {v0.16b, v1.16b}, [x12], #32
        b.gt            1b
.if \need_right
        add             x3,  x8,  x2           // in + center_w
        sub             x3,  x3,  #1           // in + center_w - 1
        add             x12, x6,  x4           // dst + left_ext
        ld1r            {v0.16b}, [x3]
        add             x12, x12, x2           // out = dst + left_ext + center_w
        mov             x3,  x11
1:
        subs            x3,  x3,  #16
        st1             {v0.16b}, [x12], #16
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
        ld1             {v0.16b, v1.16b}, [x8], #32
        mov             x3,  x10
2:
        subs            x3,  x3,  #1
        st1             {v0.16b, v1.16b}, [x6], x7
        b.gt            2b
        msub            x6,  x7,  x10,  x6     // dst -= bottom_ext * stride
        subs            x4,  x4,  #32          // bw -= 32
        add             x6,  x6,  #32          // dst += 32
        b.gt            1b

3:
        cbz             x5,  3f
        // need_top
        msub            x6,  x7,  x5,  x14     // dst = stored_dst - top_ext * stride
1:
        ld1             {v0.16b, v1.16b}, [x14], #32
        mov             x3,  x5
2:
        subs            x3,  x3,  #1
        st1             {v0.16b, v1.16b}, [x6], x7
        b.gt            2b
        msub            x6,  x7,  x5,  x6      // dst -= top_ext * stride
        subs            x0,  x0,  #32          // bw -= 32
        add             x6,  x6,  #32          // dst += 32
        b.gt            1b

3:
        ret
endfunc
