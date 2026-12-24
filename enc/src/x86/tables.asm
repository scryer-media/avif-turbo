; Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
;
; This source code is subject to the terms of the BSD 2 Clause License and
; the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
; was not distributed with this source code in the LICENSE file, you can
; obtain it at www.aomedia.org/license/software. If the Alliance for Open
; Media Patent License 1.0 was not distributed with this source code in the
; PATENTS file, you can obtain it at www.aomedia.org/license/patent.

; Copyright © 2018, VideoLAN and dav1d authors
; Copyright © 2018, Two Orioles, LLC
; All rights reserved.
;
; Redistribution and use in source and binary forms, with or without
; modification, are permitted provided that the following conditions are met:
;
; 1. Redistributions of source code must retain the above copyright notice, this
;    list of conditions and the following disclaimer.
;
; 2. Redistributions in binary form must reproduce the above copyright notice,
;    this list of conditions and the following disclaimer in the documentation
;    and/or other materials provided with the distribution.
;
; THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
; ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
; WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
; DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
; ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
; (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
; ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
; (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
; SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

%include "config.asm"
%include "ext/x86/x86inc.asm"

SECTION_RODATA 16

align 64, db 0
const filter_intra_taps, db  -6,  10,  -5,   2,  -3,   1,  -3,   1, ; 0
                         db  -4,   6,  -3,   2,  -3,   2,  -3,   1,
                         db   0,   0,  10,   0,   1,  10,   1,   2,
                         db   0,   0,   6,   0,   2,   6,   2,   2,
                         db   0,  12,   0,   9,   0,   7,  10,   5,
                         db   0,   2,   0,   2,   0,   2,   6,   3,
                         db   0,   0,   0,   0,   0,   0,   0,   0,
                         db  12,   0,   9,   0,   7,   0,   5,   0,
                         db -10,  16,  -6,   0,  -4,   0,  -2,   0, ; 1
                         db -10,  16,  -6,   0,  -4,   0,  -2,   0,
                         db   0,   0,  16,   0,   0,  16,   0,   0,
                         db   0,   0,  16,   0,   0,  16,   0,   0,
                         db   0,  10,   0,   6,   0,   4,  16,   2,
                         db   0,   0,   0,   0,   0,   0,  16,   0,
                         db   0,   0,   0,   0,   0,   0,   0,   0,
                         db  10,   0,   6,   0,   4,   0,   2,   0,
                         db  -8,   8,  -8,   0,  -8,   0,  -8,   0, ; 2
                         db  -4,   4,  -4,   0,  -4,   0,  -4,   0,
                         db   0,   0,   8,   0,   0,   8,   0,   0,
                         db   0,   0,   4,   0,   0,   4,   0,   0,
                         db   0,  16,   0,  16,   0,  16,   8,  16,
                         db   0,   0,   0,   0,   0,   0,   4,   0,
                         db   0,   0,   0,   0,   0,   0,   0,   0,
                         db  16,   0,  16,   0,  16,   0,  16,   0,
                         db  -2,   8,  -1,   3,  -1,   2,   0,   1, ; 3
                         db  -1,   4,  -1,   3,  -1,   2,  -1,   2,
                         db   0,   0,   8,   0,   3,   8,   2,   3,
                         db   0,   0,   4,   0,   3,   4,   2,   3,
                         db   0,  10,   0,   6,   0,   4,   8,   2,
                         db   0,   3,   0,   4,   0,   4,   4,   3,
                         db   0,   0,   0,   0,   0,   0,   0,   0,
                         db  10,   0,   6,   0,   4,   0,   3,   0,
                         db -12,  14, -10,   0,  -9,   0,  -8,   0, ; 4
                         db -10,  12,  -9,   1,  -8,   0,  -7,   0,
                         db   0,   0,  14,   0,   0,  14,   0,   0,
                         db   0,   0,  12,   0,   0,  12,   0,   1,
                         db   0,  14,   0,  12,   0,  11,  14,  10,
                         db   0,   0,   0,   0,   0,   1,  12,   1,
                         db   0,   0,   0,   0,   0,   0,   0,   0,
                         db  14,   0,  12,   0,  11,   0,   9,   0

; Values that are 0 will never be used
align 2, db 0
const dr_intra_derivative, dw       0,    ; Angles:
                           dw 1023, 0,    ;  3,  93, 183
                           dw  547,       ;  6,  96, 186
                           dw  372, 0, 0, ;  9,  99, 189
                           dw  273,       ; 14, 104, 194
                           dw  215, 0,    ; 17, 107, 197
                           dw  178,       ; 20, 110, 200
                           dw  151, 0,    ; 23, 113, 203 (113 & 203 are base angles)
                           dw  132,       ; 26, 116, 206
                           dw  116, 0,    ; 29, 119, 209
                           dw  102, 0,    ; 32, 122, 212
                           dw   90,       ; 36, 126, 216
                           dw   80, 0,    ; 39, 129, 219
                           dw   71,       ; 42, 132, 222
                           dw   64, 0,    ; 45, 135, 225 (45 & 135 are base angles)
                           dw   57,       ; 48, 138, 228
                           dw   51, 0,    ; 51, 141, 231
                           dw   45, 0,    ; 54, 144, 234
                           dw   40,       ; 58, 148, 238
                           dw   35, 0,    ; 61, 151, 241
                           dw   31,       ; 64, 154, 244
                           dw   27, 0,    ; 67, 157, 247 (67 & 157 are base angles)
                           dw   23,       ; 70, 160, 250
                           dw   19, 0,    ; 73, 163, 253
                           dw   15, 0,    ; 76, 166, 256
                           dw   11, 0,    ; 81, 171, 261
                           dw    7,       ; 84, 174, 264
                           dw    3        ; 87, 177, 267

align 64, db 0
const pb_0to63,  db  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15
                 db 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
                 db 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47
                 db 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
