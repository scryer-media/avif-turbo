#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{c_int, c_uint};
use std::hint::select_unpredictable;
use std::ops::{Deref, DerefMut, Range};
use std::{cmp, mem, ptr, slice};

use crate::attributes::clz;
use crate::cpu::CpuFlags;
use crate::data::Data;
use crate::intops::{inv_recenter, ulog2};

#[cfg(all(feature = "asm", target_feature = "sse2"))]
unsafe extern "C" {
    fn dav1d_msac_decode_bool_sse2(s: *mut MsacAsmContext, f: c_uint) -> c_uint;
    fn dav1d_msac_decode_bool_equi_sse2(s: *mut MsacAsmContext) -> c_uint;
    fn dav1d_msac_decode_bool_adapt_sse2(s: *mut MsacAsmContext, cdf: *mut u16) -> c_uint;
    fn dav1d_msac_decode_symbol_adapt16_sse2(
        s: &mut MsacAsmContext,
        cdf: *mut u16,
        n_symbols: usize,
        _cdf_len: usize,
    ) -> c_uint;
    fn dav1d_msac_decode_symbol_adapt8_sse2(
        s: *mut MsacAsmContext,
        cdf: *mut u16,
        n_symbols: usize,
    ) -> c_uint;
    fn dav1d_msac_decode_symbol_adapt4_sse2(
        s: *mut MsacAsmContext,
        cdf: *mut u16,
        n_symbols: usize,
    ) -> c_uint;
}

#[cfg(all(feature = "asm", target_arch = "x86_64"))]
unsafe extern "C" {
    fn dav1d_msac_decode_symbol_adapt16_avx2(
        s: &mut MsacAsmContext,
        cdf: *mut u16,
        n_symbols: usize,
        _cdf_len: usize,
    ) -> c_uint;
}

#[cfg(all(feature = "asm", target_feature = "neon"))]
unsafe extern "C" {
    fn dav1d_msac_decode_bool_neon(s: *mut MsacAsmContext, f: c_uint) -> c_uint;
    fn dav1d_msac_decode_bool_equi_neon(s: *mut MsacAsmContext) -> c_uint;
    fn dav1d_msac_decode_bool_adapt_neon(s: *mut MsacAsmContext, cdf: *mut u16) -> c_uint;
    fn dav1d_msac_decode_symbol_adapt16_neon(
        s: *mut MsacAsmContext,
        cdf: *mut u16,
        n_symbols: usize,
    ) -> c_uint;
    fn dav1d_msac_decode_symbol_adapt8_neon(
        s: *mut MsacAsmContext,
        cdf: *mut u16,
        n_symbols: usize,
    ) -> c_uint;
    fn dav1d_msac_decode_symbol_adapt4_neon(
        s: *mut MsacAsmContext,
        cdf: *mut u16,
        n_symbols: usize,
    ) -> c_uint;
}

pub struct Rav1dMsacDSPContext {
    symbol_adapt16: unsafe extern "C" fn(
        s: &mut MsacAsmContext,
        cdf: *mut u16,
        n_symbols: usize,
        _cdf_len: usize,
    ) -> c_uint,
}

impl Rav1dMsacDSPContext {
    pub const fn default() -> Self {
        Self {
            symbol_adapt16: rav1d_msac_decode_symbol_adapt_c,
        }
    }

    #[cfg(all(feature = "asm", target_arch = "x86_64"))]
    #[inline(always)]
    const fn init_x86(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::SSE2) {
            return self;
        }

        self.symbol_adapt16 = dav1d_msac_decode_symbol_adapt16_sse2;

        if !flags.contains(CpuFlags::AVX2) {
            return self;
        }

        self.symbol_adapt16 = dav1d_msac_decode_symbol_adapt16_avx2;

        self
    }

    #[cfg(all(feature = "asm", target_arch = "aarch64"))]
    #[inline(always)]
    const fn init_arm(self, _flags: CpuFlags) -> Self {
        self
    }

    #[inline(always)]
    const fn init(self, flags: CpuFlags) -> Self {
        #[cfg(feature = "asm")]
        {
            #[cfg(target_arch = "x86_64")]
            {
                return self.init_x86(flags);
            }
            #[cfg(target_arch = "aarch64")]
            {
                return self.init_arm(flags);
            }
        }

        #[allow(unreachable_code)] // Reachable on some #[cfg]s.
        {
            let _ = flags;
            self
        }
    }

    pub const fn new(flags: CpuFlags) -> Self {
        Self::default().init(flags)
    }
}

impl Default for Rav1dMsacDSPContext {
    fn default() -> Self {
        Self::default()
    }
}

/// 64 bits everywhere, also where a pointer has 32: refilling is what takes time,
/// and assembly, which knows the size, is only there for processors with 64 bits.
pub type EcWin = u64;

/// # Safety
///
/// [`Self`] must be the first field of [`MsacAsmContext`] for asm layout purposes,
/// and that [`MsacAsmContext`] must be a field of [`MsacContext`].
/// And [`Self::pos`] and [`Self::end`] must be either [`ptr::null`],
/// or [`Self::pos`] must point into (or the end of) [`MsacContext::data`],
/// and [`Self::end`] must point to the end of [`MsacContext::data`],
/// where [`MsacContext::data`] is part of the [`MsacContext`]
/// containing [`MsacAsmContext`] and thus also [`Self`].
#[repr(C)]
struct MsacAsmContextBuf {
    pos: *const u8,
    end: *const u8,
}

/// SAFETY: [`MsacAsmContextBuf`] is always contained in [`MsacAsmContext::buf`],
/// which is always contained in [`MsacContext::asm`], whose [`MsacContext::data`] field
/// is what is stored in [`MsacAsmContextBuf::pos`] and [`MsacAsmContextBuf::end`].
/// Since [`MsacContext::data`] is [`Send`], [`MsacAsmContextBuf`] is also [`Send`].
unsafe impl Send for MsacAsmContextBuf {}

/// SAFETY: [`MsacAsmContextBuf`] is always contained in [`MsacAsmContext::buf`],
/// which is always contained in [`MsacContext::asm`], whose [`MsacContext::data`] field
/// is what is stored in [`MsacAsmContextBuf::pos`] and [`MsacAsmContextBuf::end`].
/// Since [`MsacContext::data`] is [`Sync`], [`MsacAsmContextBuf`] is also [`Sync`].
unsafe impl Sync for MsacAsmContextBuf {}

impl Default for MsacAsmContextBuf {
    fn default() -> Self {
        Self {
            pos: ptr::null(),
            end: ptr::null(),
        }
    }
}

impl From<&[u8]> for MsacAsmContextBuf {
    fn from(value: &[u8]) -> Self {
        let Range { start, end } = value.as_ptr_range();
        Self { pos: start, end }
    }
}

/// The state of the symbol reader as the assembly knows it: a pointer to one is all it needs.
///
/// It changes the numbers, and it reads the data from [`MsacAsmContextBuf::pos`] on, which
/// it moves up to [`MsacAsmContextBuf::end`] and never past that. The data is there as long
/// as the [`MsacContext`] is, and nothing writes to it.
#[repr(C)]
pub struct MsacAsmContext {
    buf: MsacAsmContextBuf,
    pub dif: EcWin,
    pub rng: c_uint,
    pub cnt: c_int,
    allow_update_cdf: c_int,
    #[cfg(all(feature = "asm", target_arch = "x86_64"))]
    symbol_adapt16: unsafe extern "C" fn(
        s: &mut MsacAsmContext,
        cdf: *mut u16,
        n_symbols: usize,
        _cdf_len: usize,
    ) -> c_uint,
}

impl Default for MsacAsmContext {
    fn default() -> Self {
        Self {
            buf: Default::default(),
            dif: Default::default(),
            rng: Default::default(),
            cnt: Default::default(),
            allow_update_cdf: Default::default(),

            #[cfg(all(feature = "asm", target_arch = "x86_64"))]
            symbol_adapt16: Rav1dMsacDSPContext::default().symbol_adapt16,
        }
    }
}

impl MsacAsmContext {
    fn allow_update_cdf(&self) -> bool {
        self.allow_update_cdf != 0
    }
}

#[derive(Default)]
pub struct MsacContext<'a> {
    asm: MsacAsmContext,
    data: Option<Data<'a>>,
}

impl Deref for MsacContext<'_> {
    type Target = MsacAsmContext;

    fn deref(&self) -> &Self::Target {
        &self.asm
    }
}

impl DerefMut for MsacContext<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.asm
    }
}

impl MsacContext<'_> {
    fn data(&self) -> &[u8] {
        &**self.data.as_ref().unwrap()
    }

    fn buf_index(&self) -> usize {
        // We safely subtract instead of unsafely use `ptr::offset_from`
        // as asm sets `buf_pos`, so we don't need to rely on its safety,
        // and because codegen is no less optimal this way.
        self.buf.pos as usize - self.data().as_ptr() as usize
    }

    fn with_buf(&mut self, mut f: impl FnMut(&[u8]) -> &[u8]) {
        let data = &**self.data.as_ref().unwrap();
        let buf = &data[self.buf_index()..];
        let buf = f(buf);
        self.buf.pos = buf.as_ptr();
        // We don't actually need to set `self.buf_end` since it has not changed.
    }
}

/// Return value uses `n` bits.
#[inline]
pub fn rav1d_msac_decode_bools(s: &mut MsacContext, n: u8) -> c_uint {
    let mut v = 0;
    for _ in 0..n {
        v = v << 1 | rav1d_msac_decode_bool_equi(s) as c_uint;
    }
    v
}

#[inline]
pub fn rav1d_msac_decode_uniform(s: &mut MsacContext, n: c_uint) -> c_int {
    assert!(n > 0);
    let l = ulog2(n) as u8 + 1;
    assert!(l > 1);
    let m = (1 << l) - n;
    let v = rav1d_msac_decode_bools(s, l - 1);
    (if v < m {
        v
    } else {
        (v << 1) - m + rav1d_msac_decode_bool_equi(s) as c_uint
    }) as c_int
}

const EC_PROB_SHIFT: c_uint = 6;
const EC_MIN_PROB: c_uint = 4;
const _: () = assert!(EC_MIN_PROB <= (1 << EC_PROB_SHIFT) / 16);

const EC_WIN_SIZE: usize = mem::size_of::<EcWin>() << 3;

#[inline]
fn ctx_refill(s: &mut MsacContext) {
    let mut c = (EC_WIN_SIZE as c_int) - 24 - s.cnt;
    let mut dif = s.dif;
    s.with_buf(|mut buf| {
        loop {
            if buf.is_empty() {
                // set remaining bits to 1;
                dif |= !(!(0xff as EcWin) << c);
                break;
            }
            dif |= ((buf[0] ^ 0xff) as EcWin) << c;
            buf = &buf[1..];
            c -= 8;
            if c < 0 {
                break;
            }
        }
        buf
    });
    s.dif = dif;
    s.cnt = (EC_WIN_SIZE as c_int) - 24 - c;
}

#[inline]
fn ctx_norm(s: &mut MsacContext, dif: EcWin, rng: c_uint) {
    let d = 15 ^ (31 ^ clz(rng));
    let cnt = s.cnt;
    assert!(rng <= 65535);
    s.dif = dif << d;
    s.rng = rng << d;
    // This keeps falling while symbols are read past the end of the data.
    s.cnt = cnt.wrapping_sub(d);
    // unsigned compare avoids redundant refills at eob
    if (cnt as u32) < (d as u32) {
        ctx_refill(s);
    }
}

#[cfg_attr(
    all(feature = "asm", any(target_feature = "sse2", target_feature = "neon")),
    allow(dead_code)
)]
fn rav1d_msac_decode_bool_equi_rust(s: &mut MsacContext) -> bool {
    let r = s.rng;
    let mut dif = s.dif;
    assert!(dif >> (EC_WIN_SIZE - 16) < r as EcWin);
    let mut v = (r >> 8 << 7) + EC_MIN_PROB;
    let vw = (v as EcWin) << (EC_WIN_SIZE - 16);
    let ret = dif >= vw;
    dif -= (ret as EcWin) * vw;
    v = v.wrapping_add((ret as c_uint) * (r.wrapping_sub(2 * v)));
    ctx_norm(s, dif, v);
    !ret
}

#[cfg_attr(
    all(feature = "asm", any(target_feature = "sse2", target_feature = "neon")),
    allow(dead_code)
)]
fn rav1d_msac_decode_bool_rust(s: &mut MsacContext, f: c_uint) -> bool {
    let r = s.rng;
    let mut dif = s.dif;
    assert!(dif >> (EC_WIN_SIZE - 16) < r as EcWin);
    let mut v = ((r >> 8) * (f >> EC_PROB_SHIFT) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
    let vw = (v as EcWin) << (EC_WIN_SIZE - 16);
    let ret = dif >= vw;
    dif -= (ret as EcWin) * vw;
    v = v.wrapping_add((ret as c_uint) * (r.wrapping_sub(2 * v)));
    ctx_norm(s, dif, v);
    !ret
}

pub fn rav1d_msac_decode_subexp(s: &mut MsacContext, r#ref: c_uint, n: c_uint, mut k: u8) -> c_int {
    assert!(n >> k == 8);
    let mut a = 0;
    if rav1d_msac_decode_bool_equi(s) {
        if rav1d_msac_decode_bool_equi(s) {
            k += rav1d_msac_decode_bool_equi(s) as u8 + 1;
        }
        a = 1 << k;
    }
    let v = rav1d_msac_decode_bools(s, k) + a;
    (if r#ref * 2 <= n {
        inv_recenter(r#ref, v)
    } else {
        n - 1 - inv_recenter(n - 1 - r#ref, v)
    }) as c_int
}

/// Return value is in the range `0..=n_symbols`.
///
/// `n_symbols` is in the range `0..16`, so it is really a `u4`.
fn rav1d_msac_decode_symbol_adapt_rust(s: &mut MsacContext, cdf: &mut [u16], n_symbols: u8) -> u8 {
    let c = (s.dif >> (EC_WIN_SIZE - 16)) as c_uint;
    let r = s.rng >> 8;
    let mut u;
    let mut v = s.rng;
    let mut val = 0;
    assert!(n_symbols < 16);
    assert!(cdf[n_symbols as usize] <= 32);
    loop {
        u = v;
        v = r * ((cdf[val as usize] >> EC_PROB_SHIFT) as c_uint);
        v >>= 7 - EC_PROB_SHIFT;
        v += EC_MIN_PROB * ((n_symbols as c_uint) - val);
        if !(c < v) {
            break;
        }
        val += 1;
    }
    assert!(u <= s.rng);
    ctx_norm(
        s,
        s.dif.wrapping_sub((v as EcWin) << (EC_WIN_SIZE - 16)),
        u - v,
    );
    if s.allow_update_cdf() {
        let count = cdf[n_symbols as usize];
        let rate = 4 + (count >> 4) + (n_symbols > 2) as u16;
        let val = val as usize;
        for cdf in &mut cdf[..val] {
            *cdf += (1 << 15) - *cdf >> rate;
        }
        for cdf in &mut cdf[val..n_symbols as usize] {
            *cdf -= *cdf >> rate;
        }
        cdf[n_symbols as usize] = count + (count < 32) as u16;
    }
    debug_assert!(val <= n_symbols as _);
    val as u8
}

/// # Safety
///
/// Must be called through [`Rav1dMsacDSPContext::symbol_adapt16`]
/// in [`rav1d_msac_decode_symbol_adapt16`].
#[cfg_attr(not(all(feature = "asm", target_arch = "x86_64")), allow(dead_code))]
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn rav1d_msac_decode_symbol_adapt_c(
    s: &mut MsacAsmContext,
    cdf: *mut u16,
    n_symbols: usize,
    cdf_len: usize,
) -> c_uint {
    // SAFETY: In the `rav1d_msac_decode_symbol_adapt16` caller,
    // `&mut s.asm` is passed, so we can reverse this to get back `s`.
    // The `.sub` is safe since were are subtracting the offset of `asm` within `s`,
    // so that will stay in bounds of the `s: MsacContext` allocated object.
    let s = unsafe {
        &mut *ptr::from_mut(s)
            .sub(mem::offset_of!(MsacContext, asm))
            .cast::<MsacContext>()
    };

    // SAFETY: This is only called from [`dav1d_msac_decode_symbol_adapt16`],
    // where it comes from `cdf.len()`.
    let cdf = unsafe { slice::from_raw_parts_mut(cdf, cdf_len) };

    rav1d_msac_decode_symbol_adapt_rust(s, cdf, n_symbols as u8) as c_uint
}

#[cfg_attr(
    all(feature = "asm", any(target_feature = "sse2", target_feature = "neon")),
    allow(dead_code)
)]
fn rav1d_msac_decode_bool_adapt_rust(s: &mut MsacContext, cdf: &mut [u16; 2]) -> bool {
    let bit = rav1d_msac_decode_bool(s, cdf[0] as c_uint);
    if s.allow_update_cdf() {
        let count = cdf[1];
        let rate = 4 + (count >> 4);
        if bit {
            cdf[0] += (1 << 15) - cdf[0] >> rate;
        } else {
            cdf[0] -= cdf[0] >> rate;
        }
        cdf[1] = count + (count < 32) as u16;
    }
    bit
}

/// How many bits the window of a [`Reader`] has below [`Reader::rng`].
const READER_SHIFT: usize = EC_WIN_SIZE - 32;

/// The state of a [`MsacContext`] by value, for loops that read many symbols.
///
/// [`MsacContext`] is laid out for assembly, which loads it, moves it between
/// register files and stores it for each symbol. The next symbol waits for all of
/// that. Here the state stays in registers, and the methods are inlined into the
/// loop. They read the same symbols and change the CDFs in the same way.
#[derive(Clone, Copy)]
pub struct Reader<'b> {
    /// What is not in [`Self::dif`] yet.
    buf: &'b [u8],
    dif: EcWin,
    /// The range is in the upper 16 bits, and the others are 0,
    /// so that its leading zeros are the bits to renormalize by.
    rng: u32,
    cnt: c_int,
    allow_update_cdf: bool,
}

/// Where a [`Reader`] stopped, for [`MsacContext::resume`].
pub struct ReaderEnd {
    /// How many bytes are not read yet.
    left: usize,
    dif: EcWin,
    rng: u32,
    cnt: c_int,
}

/// A CDF of up to 3 symbols and its count, the first in the lowest 16 bits.
#[inline(always)]
fn load_cdf(cdf: &[u16; 4]) -> u64 {
    u64::from_le_bytes(zerocopy::transmute!(cdf.map(u16::to_le)))
}

#[inline(always)]
fn store_cdf(cdf: &mut [u16; 4], lanes: u64) {
    let lanes: [u16; 4] = zerocopy::transmute!(lanes.to_le_bytes());
    *cdf = lanes.map(u16::from_le);
}

/// The last bytes, fewer than a window has.
#[cold]
#[inline(never)]
fn refill_last(mut buf: &[u8], mut dif: EcWin, cnt: c_int) -> (&[u8], EcWin, c_int) {
    let mut c = (EC_WIN_SIZE as c_int) - 24 - cnt;
    loop {
        let Some((&byte, rest)) = buf.split_first() else {
            // set remaining bits to 1;
            dif |= !(!(0xff as EcWin) << c);
            break;
        };
        dif |= ((byte ^ 0xff) as EcWin) << c;
        buf = rest;
        c -= 8;
        if c < 0 {
            break;
        }
    }
    (buf, dif, (EC_WIN_SIZE as c_int) - 24 - c)
}

impl Reader<'_> {
    // Not a call in any codegen unit: the state would have to be in memory for it.
    #[inline(always)]
    pub fn end(self) -> ReaderEnd {
        ReaderEnd {
            left: self.buf.len(),
            dif: self.dif,
            rng: self.rng,
            cnt: self.cnt,
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        if let Some((window, _)) = self.buf.split_first_chunk::<{ mem::size_of::<EcWin>() }>() {
            // `cnt` was just made negative by at most 15,
            // so this is less than `EC_WIN_SIZE - 8`.
            let c = ((EC_WIN_SIZE as c_int) - 24 - self.cnt) as u32;
            let n = (c >> 3) + 1;
            // Bits of the byte after the `n` are read as well. They are not counted,
            // and the next refill sets the same bits again.
            let bits = !EcWin::from_be_bytes(*window);
            self.dif |= bits.wrapping_shr((EC_WIN_SIZE as u32 - 8).wrapping_sub(c));
            self.buf = &self.buf[cmp::min(n as usize, mem::size_of::<EcWin>())..];
            self.cnt += (n << 3) as c_int;
        } else {
            (self.buf, self.dif, self.cnt) = refill_last(self.buf, self.dif, self.cnt);
        }
    }

    /// `rng` is not 0 unless the CDF is broken.
    #[inline(always)]
    fn renormalize(&mut self, dif: EcWin, rng: u32) {
        let d = (rng | 1).leading_zeros();
        self.dif = dif.wrapping_shl(d);
        self.rng = rng.wrapping_shl(d);
        let cnt = self.cnt;
        // This keeps falling while symbols are read past the end of the data.
        self.cnt = cnt.wrapping_sub(d as c_int);
        // unsigned compare avoids redundant refills at eob
        if (cnt as u32) < d {
            self.refill();
        }
    }

    /// Reads a bit whose 0 has the part `v` of the range.
    #[inline(always)]
    fn split(&mut self, v: u32) -> bool {
        let rest = (self.dif >> READER_SHIFT) as u32 >= v;
        let dif = self.dif.wrapping_sub((v as EcWin) << READER_SHIFT);
        let dif = select_unpredictable(rest, dif, self.dif);
        let rng = select_unpredictable(rest, self.rng.wrapping_sub(v), v);
        self.renormalize(dif, rng);
        !rest
    }

    /// Like [`rav1d_msac_decode_bool_equi`].
    #[inline(always)]
    pub fn bool_equi(&mut self) -> bool {
        self.split((self.rng >> 24 << 23) + (EC_MIN_PROB << 16))
    }

    /// Like [`rav1d_msac_decode_bools`].
    #[inline(always)]
    pub fn bools(&mut self, n: u8) -> c_uint {
        let mut v = 0;
        for _ in 0..n {
            v = v << 1 | self.bool_equi() as c_uint;
        }
        v
    }

    /// Like [`rav1d_msac_decode_bool_adapt`].
    #[inline(always)]
    pub fn bool_adapt(&mut self, cdf: &mut [u16; 2]) -> bool {
        let [f, count] = *cdf;
        let bit = self.split(self.bound(f as u32, 1));
        if self.allow_update_cdf {
            let rate = (4 + (count >> 4)) & 15;
            let up = f.wrapping_add((1_u16 << 15).wrapping_sub(f) >> rate);
            let down = f - (f >> rate);
            *cdf = [
                select_unpredictable(bit, up, down),
                count + (count < 32) as u16,
            ];
        }
        bit
    }

    /// The part of the range from the symbol with the probability `f` on,
    /// with `after` symbols after it.
    #[inline(always)]
    fn bound(&self, f: u32, after: u32) -> u32 {
        // `f >> EC_PROB_SHIFT` has 10 bits and the range 8, so nothing is lost at the top.
        let scaled = (self.rng >> 24) * (f >> EC_PROB_SHIFT & 0x3ff);
        const { assert!(EC_PROB_SHIFT == 6) };
        (scaled << 15 & 0xffff_0000) + (after * EC_MIN_PROB << 16)
    }

    /// Reads one of 4 symbols, and returns it with the new CDF.
    #[inline(always)]
    fn symbol4_lanes(&mut self, cdf: u64) -> (u8, u64) {
        let c = (self.dif >> READER_SHIFT) as u32;
        let v = [
            self.bound(cdf as u16 as u32, 3),
            self.bound((cdf >> 16) as u16 as u32, 2),
            self.bound((cdf >> 32) as u16 as u32, 1),
        ];

        // The bounds fall, so two comparisons find the symbol: `high` is whether it is 2 or 3,
        // and `odd` whether it is 1 or 3. `u` is the bound before it, and `v` its own.
        let pick = |of: bool, a: u32, b: u32| select_unpredictable(of, a, b);
        let high = c < v[1];
        let split = pick(high, v[2], v[0]);
        let odd = c < split;
        let u = pick(odd, split, pick(high, v[1], self.rng));
        let v = pick(odd, pick(high, 0, v[1]), split);
        let symbol = 2 * high as u32 + odd as u32;

        self.renormalize(
            self.dif.wrapping_sub((v as EcWin) << READER_SHIFT),
            u.wrapping_sub(v),
        );

        let cdf = if self.allow_update_cdf {
            // All three probabilities at once. None is above `1 << 15`,
            // so no lane borrows from the next one or carries into it.
            const LANES: u64 = 0x0001_0001_0001;
            let probabilities = cdf & (0xffff * LANES);
            let count = (cdf >> 48) as u32;
            let rate = (5 + (count >> 4)) & 15;
            // The bits a lane has after the shift.
            let kept = (0xffff_u64 >> rate) * LANES;
            // The lanes before the symbol.
            let before = (1_u64 << (16 * symbol)) - 1;
            let up = (((1 << 15) * LANES).wrapping_sub(probabilities) >> rate) & kept & before;
            let down = (probabilities >> rate) & kept & !before;
            cdf.wrapping_add(up)
                .wrapping_sub(down)
                .wrapping_add(((count < 32) as u64) << 48)
        } else {
            cdf
        };
        (symbol as u8, cdf)
    }

    /// Like [`rav1d_msac_decode_symbol_adapt4`] with an `n_symbols` of 3.
    #[inline(always)]
    pub fn symbol4(&mut self, cdf: &mut [u16; 4]) -> u8 {
        let (symbol, lanes) = self.symbol4_lanes(load_cdf(cdf));
        store_cdf(cdf, lanes);
        symbol
    }

    /// Like [`rav1d_msac_decode_symbol_adapt4`] with an `n_symbols` of 2.
    #[inline(always)]
    pub fn symbol3(&mut self, cdf: &mut [u16; 4]) -> u8 {
        let [f0, f1, count, _] = *cdf;
        let c = (self.dif >> READER_SHIFT) as u32;
        let v = [self.bound(f0 as u32, 2), self.bound(f1 as u32, 1)];
        let pick = |of: bool, a: u32, b: u32| select_unpredictable(of, a, b);
        let (first, second) = (c < v[0], c < v[1]);
        let u = pick(second, v[1], pick(first, v[0], self.rng));
        let v = pick(second, 0, pick(first, v[1], v[0]));
        self.renormalize(
            self.dif.wrapping_sub((v as EcWin) << READER_SHIFT),
            u.wrapping_sub(v),
        );
        if self.allow_update_cdf {
            let rate = (4 + (count >> 4)) & 15;
            let adapt = |f: u16, before: bool| {
                let up = f.wrapping_add((1_u16 << 15).wrapping_sub(f) >> rate);
                select_unpredictable(before, up, f - (f >> rate))
            };
            cdf[0] = adapt(f0, first);
            cdf[1] = adapt(f1, second);
            cdf[2] = count + (count < 32) as u16;
        }
        first as u8 + second as u8
    }

    /// Like [`rav1d_msac_decode_symbol_adapt8`] with an `n_symbols` of `N - 1`:
    /// reads one of `N` symbols, 4 to 8.
    #[inline(always)]
    pub fn symbol<const N: usize>(&mut self, cdf: &mut [u16; 8]) -> u8 {
        const { assert!(4 <= N && N <= 8) };
        let c = (self.dif >> READER_SHIFT) as u32;
        // The bound before each symbol, and that after the last one.
        let mut bounds = [0; 9];
        bounds[0] = self.rng;
        let mut symbol = 0;
        for i in 1..N {
            bounds[i] = self.bound(cdf[i - 1] as u32, (N - i) as u32);
            symbol += (c < bounds[i]) as usize;
        }
        let [u, v] = [bounds[symbol], bounds[symbol + 1]];
        self.renormalize(
            self.dif.wrapping_sub((v as EcWin) << READER_SHIFT),
            u.wrapping_sub(v),
        );
        if self.allow_update_cdf {
            let count = cdf[N - 1];
            let rate = (5 + (count >> 4)) & 15;
            for (i, f) in cdf[..N - 1].iter_mut().enumerate() {
                let up = f.wrapping_add((1_u16 << 15).wrapping_sub(*f) >> rate);
                *f = select_unpredictable(i < symbol, up, *f - (*f >> rate));
            }
            cdf[N - 1] = count + (count < 32) as u16;
        }
        symbol as u8
    }

    /// Reads what a token of 3 or more is, up to 15, with as many as 4 symbols of `cdf`.
    #[inline(always)]
    pub fn hi_tok(&mut self, cdf: &mut [u16; 4]) -> u8 {
        let mut lanes = load_cdf(cdf);
        let mut tok = 3;
        for _ in 0..4 {
            let symbol;
            (symbol, lanes) = self.symbol4_lanes(lanes);
            tok += symbol;
            if symbol != 3 {
                break;
            }
        }
        store_cdf(cdf, lanes);
        tok
    }
}

impl MsacContext<'_> {
    /// The symbols from here on. [`Self::resume`] has to be called with where they end
    /// before `self` is read from again.
    #[inline(always)]
    pub fn reader(&self) -> Reader<'_> {
        Reader {
            buf: &self.data()[self.buf_index()..],
            dif: self.dif,
            rng: self.rng << 16,
            cnt: self.cnt,
            allow_update_cdf: self.allow_update_cdf(),
        }
    }

    #[inline(always)]
    pub fn resume(&mut self, end: ReaderEnd) {
        let data = self.data();
        let pos = data[data.len() - end.left..].as_ptr();
        self.buf.pos = pos;
        self.dif = end.dif;
        self.rng = end.rng >> 16;
        self.cnt = end.cnt;
    }
}

impl<'a> MsacContext<'a> {
    pub fn new(data: Data<'a>, disable_cdf_update_flag: bool, dsp: &Rav1dMsacDSPContext) -> Self {
        let asm = MsacAsmContext {
            buf: data.as_ref().into(),
            dif: 0,
            rng: 0x8000,
            cnt: -15,
            allow_update_cdf: (!disable_cdf_update_flag).into(),
            #[cfg(all(feature = "asm", target_arch = "x86_64"))]
            symbol_adapt16: dsp.symbol_adapt16,
        };
        let mut s = Self {
            asm,
            data: Some(data),
        };
        let _ = dsp.symbol_adapt16; // Silence unused warnings.
        ctx_refill(&mut s);
        s
    }
}

/// Return value is in the range `0..=n_symbols`.
///
/// `n_symbols` is in the range `0..4`.
#[inline(always)]
pub fn rav1d_msac_decode_symbol_adapt4(s: &mut MsacContext, cdf: &mut [u16], n_symbols: u8) -> u8 {
    debug_assert!(n_symbols < 4);
    // What the assembly loads and stores, whatever `n_symbols` is.
    debug_assert!(cdf.len() >= 4 && cdf.as_ptr().addr() % 2 == 0);
    let ret;
    #[cfg(all(feature = "asm", target_feature = "sse2"))]
    {
        // SAFETY: See [`MsacAsmContext`] for `s.asm`. `cdf` is borrowed for the call, and the
        // assembly reads and writes its first 4 elements, one of which is `cdf[n_symbols]`.
        // Every caller has as many, as asserted above.
        ret = unsafe {
            dav1d_msac_decode_symbol_adapt4_sse2(&mut s.asm, cdf.as_mut_ptr(), n_symbols as usize)
        };
    }
    #[cfg(all(feature = "asm", target_feature = "neon"))]
    {
        // SAFETY: See [`MsacAsmContext`] for `s.asm`. `cdf` is borrowed for the call, and the
        // assembly reads and writes its first 4 elements, one of which is `cdf[n_symbols]`.
        // Every caller has as many, as asserted above.
        ret = unsafe {
            dav1d_msac_decode_symbol_adapt4_neon(&mut s.asm, cdf.as_mut_ptr(), n_symbols as usize)
        };
    }
    #[cfg(not(all(feature = "asm", any(target_feature = "sse2", target_feature = "neon"))))]
    {
        ret = rav1d_msac_decode_symbol_adapt_rust(s, cdf, n_symbols);
    }
    debug_assert!(ret < 4);
    ret as u8 % 4
}

/// Return value is in the range `0..=n_symbols`.
///
/// `n_symbols` is in the range `0..8`.
#[inline(always)]
pub fn rav1d_msac_decode_symbol_adapt8(s: &mut MsacContext, cdf: &mut [u16], n_symbols: u8) -> u8 {
    debug_assert!(n_symbols < 8);
    // What the assembly loads and stores, whatever `n_symbols` is.
    debug_assert!(cdf.len() >= 8 && cdf.as_ptr().addr() % 16 == 0);
    let ret;
    #[cfg(all(feature = "asm", target_feature = "sse2"))]
    {
        // SAFETY: See [`MsacAsmContext`] for `s.asm`. `cdf` is borrowed for the call, and the
        // assembly reads and writes its first 8 elements, one of which is `cdf[n_symbols]`.
        // Every caller has as many, and starts them at a multiple of 16 bytes, as asserted above.
        ret = unsafe {
            dav1d_msac_decode_symbol_adapt8_sse2(&mut s.asm, cdf.as_mut_ptr(), n_symbols as usize)
        };
    }
    #[cfg(all(feature = "asm", target_feature = "neon"))]
    {
        // SAFETY: See [`MsacAsmContext`] for `s.asm`. `cdf` is borrowed for the call, and the
        // assembly reads and writes its first 8 elements, one of which is `cdf[n_symbols]`.
        // Every caller has as many, and starts them at a multiple of 16 bytes, as asserted above.
        ret = unsafe {
            dav1d_msac_decode_symbol_adapt8_neon(&mut s.asm, cdf.as_mut_ptr(), n_symbols as usize)
        };
    }
    #[cfg(not(all(feature = "asm", any(target_feature = "sse2", target_feature = "neon"))))]
    {
        ret = rav1d_msac_decode_symbol_adapt_rust(s, cdf, n_symbols);
    }
    debug_assert!(ret < 8);
    ret as u8 % 8
}

/// Return value is in the range `0..=n_symbols`.
///
/// `n_symbols` is in the range `0..16`.
#[inline(always)]
pub fn rav1d_msac_decode_symbol_adapt16(s: &mut MsacContext, cdf: &mut [u16], n_symbols: u8) -> u8 {
    debug_assert!(n_symbols < 16);
    // What the assembly loads and stores, whatever `n_symbols` is.
    debug_assert!(cdf.len() >= 16 && cdf.as_ptr().addr() % 32 == 0);
    let ret;
    #[cfg(all(feature = "asm", target_arch = "x86_64"))]
    {
        // SAFETY: See [`MsacAsmContext`] for `s.asm`. `cdf` is borrowed for the call, and the
        // assembly reads and writes its first 16 elements, one of which is `cdf[n_symbols]`.
        // Every caller has as many, and starts them at a multiple of 32 bytes, as asserted above.
        ret = unsafe {
            (s.symbol_adapt16)(&mut s.asm, cdf.as_mut_ptr(), n_symbols as usize, cdf.len())
        };
    }
    #[cfg(all(feature = "asm", target_feature = "neon"))]
    {
        // SAFETY: See [`MsacAsmContext`] for `s.asm`. `cdf` is borrowed for the call, and the
        // assembly reads and writes its first 16 elements, one of which is `cdf[n_symbols]`.
        // Every caller has as many, and starts them at a multiple of 32 bytes, as asserted above.
        ret = unsafe {
            dav1d_msac_decode_symbol_adapt16_neon(&mut s.asm, cdf.as_mut_ptr(), n_symbols as usize)
        };
    }
    #[cfg(not(all(feature = "asm", any(target_arch = "x86_64", target_feature = "neon"))))]
    {
        ret = rav1d_msac_decode_symbol_adapt_rust(s, cdf, n_symbols);
    }
    debug_assert!(ret < 16);
    ret as u8 % 16
}

pub fn rav1d_msac_decode_bool_adapt(s: &mut MsacContext, cdf: &mut [u16; 2]) -> bool {
    #[cfg(all(feature = "asm", target_feature = "sse2"))]
    {
        // SAFETY: See [`MsacAsmContext`] for `s.asm`. The assembly reads and writes the two
        // elements of `cdf`, which is borrowed for the call.
        unsafe { dav1d_msac_decode_bool_adapt_sse2(&mut s.asm, cdf.as_mut_ptr()) != 0 }
    }
    #[cfg(all(feature = "asm", target_feature = "neon"))]
    {
        // SAFETY: See [`MsacAsmContext`] for `s.asm`. The assembly reads and writes the two
        // elements of `cdf`, which is borrowed for the call.
        unsafe { dav1d_msac_decode_bool_adapt_neon(&mut s.asm, cdf.as_mut_ptr()) != 0 }
    }
    #[cfg(not(all(feature = "asm", any(target_feature = "sse2", target_feature = "neon"))))]
    {
        rav1d_msac_decode_bool_adapt_rust(s, cdf)
    }
}

pub fn rav1d_msac_decode_bool_equi(s: &mut MsacContext) -> bool {
    #[cfg(all(feature = "asm", target_feature = "sse2"))]
    {
        // SAFETY: See [`MsacAsmContext`].
        unsafe { dav1d_msac_decode_bool_equi_sse2(&mut s.asm) != 0 }
    }
    #[cfg(all(feature = "asm", target_feature = "neon"))]
    {
        // SAFETY: See [`MsacAsmContext`].
        unsafe { dav1d_msac_decode_bool_equi_neon(&mut s.asm) != 0 }
    }
    #[cfg(not(all(feature = "asm", any(target_feature = "sse2", target_feature = "neon"))))]
    {
        rav1d_msac_decode_bool_equi_rust(s)
    }
}

pub fn rav1d_msac_decode_bool(s: &mut MsacContext, f: c_uint) -> bool {
    #[cfg(all(feature = "asm", target_feature = "sse2"))]
    {
        // SAFETY: See [`MsacAsmContext`].
        unsafe { dav1d_msac_decode_bool_sse2(&mut s.asm, f) != 0 }
    }
    #[cfg(all(feature = "asm", target_feature = "neon"))]
    {
        // SAFETY: See [`MsacAsmContext`].
        unsafe { dav1d_msac_decode_bool_neon(&mut s.asm, f) != 0 }
    }
    #[cfg(not(all(feature = "asm", any(target_feature = "sse2", target_feature = "neon"))))]
    {
        rav1d_msac_decode_bool_rust(s, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::Align16;

    struct Random(u64);

    impl Random {
        fn next(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 32) as usize % n
        }
    }

    fn bytes(len: usize, random: &mut Random) -> Vec<u8> {
        (0..len)
            .map(|_| match random.next(4) {
                // Bytes that make likely and unlikely symbols follow each other.
                0 => 0,
                1 => 0xff,
                _ => random.next(256) as u8,
            })
            .collect()
    }

    /// Reads symbols of every kind through a [`Reader`] and through the functions
    /// for a [`MsacContext`], with the assembly there is, to past the end of the data.
    fn compare(disable_cdf_update: bool, data: &[u8], random: &mut Random) {
        let len = data.len();
        let dsp = Rav1dMsacDSPContext::new(crate::cpu::rav1d_get_cpu_flags());
        let start = || MsacContext::new(Data::from(data), disable_cdf_update, &dsp);
        let (mut expected, mut read) = (start(), start());

        let mut cdfs: Vec<[u16; 4]> = (0..8)
            .map(|_| {
                let mut f = [0; 3].map(|_| 1 + random.next((1 << 15) - 1) as u16);
                f.sort_unstable();
                [f[2], f[1], f[0], 0]
            })
            .collect();
        // The highest and the lowest there can be.
        cdfs.push([(1 << 15) - 1, (1 << 15) - 1, (1 << 15) - 1, 0]);
        cdfs.push([1, 1, 1, 0]);
        let mut read_cdfs = cdfs.clone();
        // Those with other counts of symbols have the count of uses in another place.
        let mut twos = vec![[20_000, 0], [100, 0], [32_700, 0]];
        let mut read_twos = twos.clone();
        // The fourth entry is not part of a CDF of 3 symbols. Assembly that works on whole
        // vectors changes it, and what is in it must not matter, so it starts out different.
        let mut threes = vec![[30_000, 9_000, 0, 0], [200, 100, 0, 0xffff]];
        let mut read_threes = vec![[30_000, 9_000, 0, 0x5555], [200, 100, 0, 0]];
        let defined = |cdfs: &[[u16; 4]]| -> Vec<[u16; 3]> {
            cdfs.iter().map(|&[a, b, count, _]| [a, b, count]).collect()
        };

        // With 5 to 8 symbols.
        let mut longer: Vec<(usize, Align16<[u16; 8]>)> = (0..16)
            .map(|i| {
                let n = 5 + i % 4;
                let mut f = [0; 8].map(|_| 1 + random.next((1 << 15) - 1) as u16);
                f[..n - 1].sort_unstable_by(|a, b| b.cmp(a));
                f[n - 1..].fill(0);
                (n, Align16(f))
            })
            .collect();
        let mut read_longer = longer.clone();
        // Assembly may change what is after the count here too.
        let used = |cdfs: &[(usize, Align16<[u16; 8]>)]| -> Vec<Vec<u16>> {
            cdfs.iter().map(|(n, f)| f.0[..*n].to_vec()).collect()
        };

        let mut calls = 0;
        while calls < len * 8 {
            let run = 1 + random.next(40);
            let mut reader = read.reader();
            for _ in 0..run {
                let which = random.next(1 << 16);
                let (want, got) = match random.next(7) {
                    0 => (
                        rav1d_msac_decode_bool_equi(&mut expected) as c_uint,
                        reader.bool_equi() as c_uint,
                    ),
                    1 => {
                        let n = (which % 9) as u8;
                        (rav1d_msac_decode_bools(&mut expected, n), reader.bools(n))
                    }
                    2 => {
                        let i = which % twos.len();
                        (
                            rav1d_msac_decode_bool_adapt(&mut expected, &mut twos[i]) as c_uint,
                            reader.bool_adapt(&mut read_twos[i]) as c_uint,
                        )
                    }
                    3 => {
                        let i = which % threes.len();
                        (
                            rav1d_msac_decode_symbol_adapt4(&mut expected, &mut threes[i], 2)
                                as c_uint,
                            reader.symbol3(&mut read_threes[i]) as c_uint,
                        )
                    }
                    5 => {
                        let i = which % longer.len();
                        let (n, f) = &mut longer[i];
                        let want =
                            rav1d_msac_decode_symbol_adapt8(&mut expected, &mut f.0, *n as u8 - 1);
                        let (_, Align16(f)) = &mut read_longer[i];
                        let got = match *n {
                            5 => reader.symbol::<5>(f),
                            6 => reader.symbol::<6>(f),
                            7 => reader.symbol::<7>(f),
                            _ => reader.symbol::<8>(f),
                        };
                        (want as c_uint, got as c_uint)
                    }
                    4 => {
                        let i = which % cdfs.len();
                        let mut tok = 3;
                        for _ in 0..4 {
                            let symbol =
                                rav1d_msac_decode_symbol_adapt4(&mut expected, &mut cdfs[i], 3);
                            tok += symbol as c_uint;
                            if symbol != 3 {
                                break;
                            }
                        }
                        (tok, reader.hi_tok(&mut read_cdfs[i]) as c_uint)
                    }
                    _ => {
                        let i = which % cdfs.len();
                        (
                            rav1d_msac_decode_symbol_adapt4(&mut expected, &mut cdfs[i], 3)
                                as c_uint,
                            reader.symbol4(&mut read_cdfs[i]) as c_uint,
                        )
                    }
                };
                assert_eq!(expected.cnt, reader.cnt);
                // The decoder refuses data that was read this far past its end,
                // and what follows depends on the assembly.
                if reader.cnt <= -15 {
                    return;
                }
                assert_eq!(want, got);
            }
            let end = reader.end();
            read.resume(end);
            assert_eq!(expected.rng, read.rng);
            assert_eq!((&cdfs, &twos), (&read_cdfs, &read_twos));
            assert_eq!(defined(&threes), defined(&read_threes));
            assert_eq!(used(&longer), used(&read_longer));
            // And back: the two kinds of calls take turns.
            assert_eq!(
                rav1d_msac_decode_bool_equi(&mut expected),
                rav1d_msac_decode_bool_equi(&mut read)
            );
            calls += run;
        }
    }

    #[test]
    fn reads_the_same_by_value() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        // Miri is too slow for the long ones.
        let long = if cfg!(miri) { [41, 60] } else { [200, 5_000] };
        for len in (0..40).chain(long) {
            for disable_cdf_update in [false, true] {
                let data = bytes(len, &mut random);
                compare(disable_cdf_update, &data, &mut random);
            }
        }
    }

    /// Memory with pages before and after it that cannot be read or written.
    #[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
    mod guarded {
        use std::ffi::{c_int, c_void};
        use std::{ptr, slice};

        unsafe extern "C" {
            fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: i64,
            ) -> *mut c_void;
            fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
            fn munmap(addr: *mut c_void, len: usize) -> c_int;
        }

        /// A multiple of every page size there is on these systems.
        const PART: usize = 1 << 16;

        pub struct Guarded(*mut u8);

        impl Guarded {
            pub fn new() -> Self {
                // `PROT_NONE`, and `MAP_PRIVATE` with `MAP_ANONYMOUS`.
                let flags = 2 | if cfg!(target_os = "linux") {
                    0x20
                } else {
                    0x1000
                };
                // SAFETY: This is a new mapping, wherever the system has room for it.
                let start = unsafe { mmap(ptr::null_mut(), 3 * PART, 0, flags, -1, 0) };
                assert_ne!(start as isize, -1);
                let start = start.cast::<u8>();
                // SAFETY: The second of the three parts is in the mapping, and nothing uses it yet.
                // It can be read and written from here on.
                let result = unsafe { mprotect(start.add(PART).cast(), PART, 1 | 2) };
                assert_eq!(result, 0);
                Self(start)
            }

            /// `N` elements right after the pages that cannot be read, or right before the others.
            pub fn at<T: Copy>(&mut self, last: bool, from: &[T]) -> &mut [T] {
                let size = size_of_val(from);
                assert!(size <= PART && PART % align_of::<T>() == 0);
                let offset = if last { PART - size } else { 0 };
                // SAFETY: These bytes are in the part that can be read and written, which `self`
                // is borrowed for. The start is aligned, as `PART` and `size` are multiples of the
                // alignment, and all elements are written before there is a slice of them.
                unsafe {
                    let to = self.0.add(PART + offset).cast::<T>();
                    ptr::copy_nonoverlapping(from.as_ptr(), to, from.len());
                    slice::from_raw_parts_mut(to, from.len())
                }
            }
        }

        impl Drop for Guarded {
            fn drop(&mut self) {
                // SAFETY: This is the whole mapping, and what `at` gives out does not outlive `self`.
                unsafe { munmap(self.0.cast(), 3 * PART) };
            }
        }
    }

    /// The process ends if a byte outside of the data or of a CDF is touched.
    #[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
    #[test]
    fn reads_nothing_outside_the_data() {
        use guarded::Guarded;

        /// CDFs of as many symbols as there can be.
        fn even<const N: usize>() -> [u16; N] {
            std::array::from_fn(|i| ((N - 1 - i) * ((1 << 15) / N)) as u16)
        }

        let mut random = Random(0x2545_f491_4f6c_dd1d);
        let dsp = Rav1dMsacDSPContext::new(crate::cpu::rav1d_get_cpu_flags());
        let mut memory = Guarded::new();
        let mut cdf_memory = Guarded::new();
        for len in (0..70).chain([200]) {
            let bytes = bytes(len, &mut random);
            for (last, disable_cdf_update) in
                [(true, false), (true, true), (false, false), (false, true)]
            {
                let data: &[u8] = memory.at(last, &bytes);
                compare(disable_cdf_update, data, &mut random);

                // Far past the end, where the decoder may still be until the superblock row ends.
                let start = || MsacContext::new(Data::from(data), disable_cdf_update, &dsp);
                let mut s = start();
                let (mut two, mut four) = (even::<2>(), even::<4>());
                let (mut eight, mut sixteen) = (even::<8>(), even::<16>());
                for _ in 0..4 * len + 100 {
                    let cdf = &mut cdf_memory;
                    match random.next(7) {
                        0 => _ = rav1d_msac_decode_bool_equi(&mut s),
                        1 => _ = rav1d_msac_decode_bool(&mut s, 5_000),
                        2 => _ = rav1d_msac_decode_bools(&mut s, 5),
                        3 => {
                            let cdf: &mut [u16; 2] = cdf.at(last, &two).try_into().unwrap();
                            rav1d_msac_decode_bool_adapt(&mut s, cdf);
                            two = *cdf;
                        }
                        4 => {
                            let cdf = cdf.at(last, &four);
                            rav1d_msac_decode_symbol_adapt4(&mut s, cdf, 3);
                            four.copy_from_slice(cdf);
                        }
                        5 => {
                            let cdf = cdf.at(last, &eight);
                            rav1d_msac_decode_symbol_adapt8(&mut s, cdf, 7);
                            eight.copy_from_slice(cdf);
                        }
                        _ => {
                            let cdf = cdf.at(last, &sixteen);
                            rav1d_msac_decode_symbol_adapt16(&mut s, cdf, 15);
                            sixteen.copy_from_slice(cdf);
                        }
                    }
                }

                let s = start();
                let mut reader = s.reader();
                for _ in 0..4 * len + 100 {
                    match random.next(6) {
                        0 => _ = reader.bool_equi(),
                        1 => _ = reader.bools(5),
                        2 => _ = reader.bool_adapt(&mut two),
                        3 => _ = reader.symbol4(&mut four),
                        4 => _ = reader.hi_tok(&mut four),
                        _ => _ = reader.symbol::<8>(&mut eight),
                    }
                }
            }
        }
    }
}
