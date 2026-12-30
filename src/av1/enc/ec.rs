// Copyright (c) 2001-2016, Alliance for Open Media. All rights reserved
// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#![allow(non_camel_case_types)]

cfg_if::cfg_if! {
  if #[cfg(nasm_x86_64)] {
    pub use crate::av1::enc::asm::x86::ec::*;
  } else if #[cfg(asm_neon)] {
    pub use crate::av1::enc::asm::aarch64::ec::*;
  } else {
    pub use self::rust::*;
  }
}

use crate::av1::enc::context::{CDFContext, CDFContextLog, CDFOffset};
use bitstream_io::{BigEndian, BitWrite, BitWriter};
use std::io;
use std::slice::SliceIndex;

pub const OD_BITRES: u8 = 3;

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;
type ec_window = u64;

/// The bits waiting in the encoder's window, less 9, at which they are moved
/// to the stream.
const DRAIN_AT: i16 = 23;

/// The probability of a bit that is as likely set as not.
const HALF: u16 = 16384;

/// Public trait interface to a bitstream `Writer`: a `Counter` can be
/// used to count bits for cost analysis without actually storing
/// anything (using a new `WriterCounter` as a `Writer`), to record
/// tokens for later writing (using a new `WriterRecorder` as a
/// `Writer`) to write actual final bits out using a range encoder
/// (using a new `WriterEncoder` as a `Writer`).  A `WriterRecorder`'s
/// contents can be replayed into a `WriterEncoder`.
///
/// A run of symbols whose adaptation nothing takes back goes faster through
/// [`Self::start_run`], [`Self::symbol_in`], [`Self::bit_in`] and
/// [`Self::end_run`]: the state of the coder is with the caller for as long.
pub trait Writer {
  /// The state of the coder during a run.
  type Run: Copy;
  /// Hand out the state. Until `end_run` takes it back, only `symbol_in` and
  /// `bit_in` may be called.
  fn start_run(&self) -> Self::Run;
  /// Write a symbol `s` in a run and update `cdf`
  fn symbol_in<const CDF_LEN: usize>(
    &mut self, run: &mut Self::Run, s: u32, cdf: &mut [u16; CDF_LEN],
  );
  /// Write a single bit with flat probability in a run
  fn bit_in(&mut self, run: &mut Self::Run, bit: bool);
  /// Take the state back.
  fn end_run(&mut self, run: Self::Run);
  /// Write a symbol `s`, using the passed in cdf reference; leaves `cdf` unchanged
  fn symbol<const CDF_LEN: usize>(&mut self, s: u32, cdf: &[u16; CDF_LEN]);
  /// return approximate number of fractional bits in `OD_BITRES`
  /// precision to write a symbol `s` using the passed in cdf reference;
  /// leaves `cdf` unchanged
  fn symbol_bits(&self, s: u32, cdf: &[u16]) -> u32;
  /// Write a symbol `s`, using the passed in cdf reference; updates the referenced cdf.
  fn symbol_with_update<const CDF_LEN: usize>(
    &mut self, s: u32, cdf: CDFOffset<CDF_LEN>, log: &mut CDFContextLog,
    fc: &mut CDFContext,
  );
  /// Whether this writer only counts bits and is never replayed or coded.
  fn counts_only(&self) -> bool;
  /// Write a bool using passed in probability
  fn bool(&mut self, val: bool, f: u16);
  /// Write a single bit with flat probability
  fn bit(&mut self, bit: u16);
  /// Write literal `bits` with flat probability
  fn literal(&mut self, bits: u8, s: u32);
  /// Write a value `v` in `[0, n-1]` quasi-uniformly
  fn write_quniform(&mut self, n: u32, v: u32);
  /// Return current length of range-coded bitstream in integer bits
  fn tell(&mut self) -> u32;
  /// Return current length of range-coded bitstream in fractional
  /// bits with `OD_BITRES` decimal precision
  fn tell_frac(&mut self) -> u32;
  /// Save current point in coding/recording to a checkpoint
  fn checkpoint(&mut self) -> WriterCheckpoint;
  /// Restore saved position in coding/recording from a checkpoint
  fn rollback(&mut self, _: &WriterCheckpoint);
  /// Add additional bits from rate estimators without coding a real symbol
  fn add_bits_frac(&mut self, bits_frac: u32);
}

/// `StorageBackend` is an internal trait used to tie a specific `Writer`
/// implementation's storage to the generic `Writer`.  It would be
/// private, but Rust is deprecating 'private trait in a public
/// interface' support.
pub trait StorageBackend {
  /// What a run keeps out of the backend; nothing unless it says otherwise.
  type Run: Copy;
  /// See `Writer::start_run`.
  fn start_run(&self) -> Self::Run;
  /// `store` in a run
  #[inline(always)]
  fn store_in(&mut self, _run: &mut Self::Run, fl: u16, fh: u16, nms: u16) {
    self.store(fl, fh, nms);
  }
  /// `store_bit` in a run
  #[inline(always)]
  fn store_bit_in(&mut self, _run: &mut Self::Run, bit: bool) {
    self.store_bit(bit);
  }
  /// See `Writer::end_run`.
  #[inline(always)]
  fn end_run(&mut self, _run: Self::Run) {}
  /// Whether the backend keeps no tokens and produces no bitstream.
  #[inline]
  fn is_counter(&self) -> bool {
    false
  }
  /// Store partially-computed range code into given storage backend
  fn store(&mut self, fl: u16, fh: u16, nms: u16);
  /// Store the range code of a bit that is as likely set as not
  #[inline]
  fn store_bit(&mut self, bit: bool) {
    if bit {
      self.store(HALF, 0, 1);
    } else {
      self.store(32768, HALF, 2);
    }
  }
  /// Store the range codes of a recording
  fn store_recorded(&mut self, tokens: &[Token]) {
    for token in tokens {
      let (fl, fh, nms) = token.parts();
      self.store(fl, fh, nms);
    }
  }
  /// Return bit-length of encoded stream to date
  fn stream_bits(&mut self) -> usize;
  /// Backend implementation of checkpoint to pass through Writer interface
  fn checkpoint(&mut self) -> WriterCheckpoint;
  /// Backend implementation of rollback to pass through Writer interface
  fn rollback(&mut self, _: &WriterCheckpoint);
}

#[derive(Debug, Clone)]
pub struct WriterBase<S> {
  /// The number of values in the current range.
  rng: u16,
  /// The number of bits of data in the current value.
  cnt: i16,
  /// Extra offset added to `tell()` and `tell_frac()` to approximate costs
  /// of actually coding a symbol
  fake_bits_frac: u32,
  /// Use-specific storage
  s: S,
}

#[derive(Debug, Clone)]
pub struct WriterCounter {
  /// Bits that would be shifted out to date
  bits: usize,
}

/// A recorded token in four bytes: what `lr_compute` uses of its two
/// cumulative frequencies, which is all but their low `EC_PROB_SHIFT` bits,
/// and its symbol count.
#[derive(Debug, Clone, Copy)]
pub struct Token(u32);

impl Token {
  const FREQ_BITS: u32 = u16::BITS - EC_PROB_SHIFT;
  const FREQ_MASK: u32 = (1 << Self::FREQ_BITS) - 1;

  #[inline(always)]
  const fn new(fl: u16, fh: u16, nms: u16) -> Self {
    debug_assert!((nms as u32) < 1 << (u32::BITS - 2 * Self::FREQ_BITS));
    let fl = fl as u32 >> EC_PROB_SHIFT;
    let fh = fh as u32 >> EC_PROB_SHIFT;
    Token(
      fl | (fh << Self::FREQ_BITS) | ((nms as u32) << (2 * Self::FREQ_BITS)),
    )
  }

  /// The arguments for `StorageBackend::store`.
  #[inline(always)]
  const fn parts(self) -> (u16, u16, u16) {
    let fl = (self.0 & Self::FREQ_MASK) << EC_PROB_SHIFT;
    let fh = ((self.0 >> Self::FREQ_BITS) & Self::FREQ_MASK) << EC_PROB_SHIFT;
    (fl as u16, fh as u16, (self.0 >> (2 * Self::FREQ_BITS)) as u16)
  }
}

#[derive(Debug, Clone)]
pub struct WriterRecorder {
  /// Storage for tokens
  storage: Vec<Token>,
  /// Bits that would be shifted out to date
  bits: usize,
}

#[derive(Debug, Clone)]
pub struct WriterEncoder {
  /// A buffer for output bytes with their associated carry flags.
  precarry: Vec<u16>,
  /// The low end of the current range.
  low: ec_window,
}

/// The state of an encoder in a run
#[derive(Clone, Copy)]
pub struct EncoderRun {
  rng: u16,
  cnt: i16,
  low: ec_window,
}

impl EncoderRun {
  /// Take the part of the range that starts at `l` and is `r` wide.
  #[inline(always)]
  fn narrow(&mut self, precarry: &mut Vec<u16>, l: u32, r: u16) {
    let d = r.leading_zeros();
    // `low` holds `cnt + 26` bits, the carry included, so it has room for the
    // shift by at most 15 bits as long as `cnt` is below `DRAIN_AT`.
    self.low = (self.low + ec_window::from(l)) << d;
    self.rng = r << d;
    self.cnt += d as i16;
    if self.cnt >= DRAIN_AT {
      (self.cnt, self.low) = drain(precarry, self.cnt, self.low);
    }
  }
}

/// Move the whole bytes of `low` to the stream, for a `cnt` of at least
/// `DRAIN_AT`, and return what is left of the two. Each byte may hold a carry
/// for the one before it.
// By value, so that a run stays in registers, and called for one symbol in
// many. The bytes are three to five, which is hard to predict: all five are
// written, and those that are not whole are cut off again.
#[inline(never)]
fn drain(
  precarry: &mut Vec<u16>, cnt: i16, low: ec_window,
) -> (i16, ec_window) {
  debug_assert!((DRAIN_AT..DRAIN_AT + 15).contains(&cnt));
  let top = cnt as u32 + 16;
  let bytes = cnt as u32 / 8 + 1;
  let byte = |i: u32| (low >> (top - 8 * i)) as u16 & 0xff;
  precarry.extend_from_slice(&[
    (low >> top) as u16,
    byte(1),
    byte(2),
    byte(3),
    byte(4),
  ]);
  precarry.truncate(precarry.len() - 5 + bytes as usize);
  let left = top + 8 - 8 * bytes;
  (cnt - 8 * bytes as i16, low & ((1 << left) - 1))
}

/// What `store` makes of the range `rng`: the start of the symbol's part of it,
/// and the width of that part.
#[inline(always)]
const fn lr_compute(rng: u16, fl: u16, fh: u16, nms: u16) -> (u32, u16) {
  let r = rng as u32;
  debug_assert!(32768 <= r);
  let mut u = (((r >> 8) * (fl as u32 >> EC_PROB_SHIFT))
    >> (7 - EC_PROB_SHIFT))
    + EC_MIN_PROB * nms as u32;
  if fl >= 32768 {
    u = r;
  }
  let v = (((r >> 8) * (fh as u32 >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
    + EC_MIN_PROB * (nms - 1) as u32;
  (r - u, (u - v) as u16)
}

/// `lr_compute` for a bit that is as likely set as not
#[inline(always)]
const fn half_compute(rng: u16, bit: bool) -> (u32, u16) {
  let upper = ((rng >> 8) << 7) + EC_MIN_PROB as u16;
  let lower = rng - upper;
  if bit {
    (lower as u32, upper)
  } else {
    (0, lower)
  }
}

#[derive(Clone)]
pub struct WriterCheckpoint {
  /// Stream length coded/recorded to date, in the unit used by the Writer,
  /// which may be bytes or bits. This depends on the assumption
  /// that a Writer will only ever restore its own Checkpoint.
  stream_size: usize,
  /// To be defined by backend
  backend_var: u64,
  /// Saved number of values in the current range.
  rng: u16,
  /// Saved number of bits of data in the current value.
  cnt: i16,
}

/// Constructor for a counting Writer
impl WriterCounter {
  #[inline]
  pub const fn new() -> WriterBase<WriterCounter> {
    WriterBase::new(WriterCounter { bits: 0 })
  }
}

/// Constructor for a recording Writer
impl WriterRecorder {
  #[cfg(test)]
  pub const fn new() -> WriterBase<WriterRecorder> {
    WriterBase::new(WriterRecorder { storage: Vec::new(), bits: 0 })
  }

  /// A recorder with room for `tokens` before it has to grow.
  pub(crate) fn with_capacity(tokens: usize) -> WriterBase<WriterRecorder> {
    let storage = Vec::with_capacity(tokens);
    WriterBase::new(WriterRecorder { storage, bits: 0 })
  }
}

/// Constructor for a encoding Writer
impl WriterEncoder {
  #[cfg(test)]
  pub const fn new() -> WriterBase<WriterEncoder> {
    WriterBase::new(WriterEncoder { precarry: Vec::new(), low: 0 })
  }

  /// An encoder that writes into `buffer`, whose content it drops.
  pub(crate) fn with_buffer(mut buffer: Vec<u16>) -> WriterBase<Self> {
    buffer.clear();
    WriterBase::new(WriterEncoder { precarry: buffer, low: 0 })
  }
}

/// The Counter stores nothing we write to it, it merely counts the
/// bit usage like in an Encoder for cost analysis.
impl StorageBackend for WriterBase<WriterCounter> {
  type Run = ();
  #[inline(always)]
  fn start_run(&self) {}
  #[inline]
  fn is_counter(&self) -> bool {
    true
  }
  #[inline]
  fn store(&mut self, fl: u16, fh: u16, nms: u16) {
    let (_l, r) = self.lr_compute(fl, fh, nms);
    let d = r.leading_zeros() as usize;

    self.s.bits += d;
    self.rng = r << d;
  }
  #[inline]
  fn stream_bits(&mut self) -> usize {
    self.s.bits
  }
  #[inline]
  fn checkpoint(&mut self) -> WriterCheckpoint {
    WriterCheckpoint {
      stream_size: self.s.bits,
      backend_var: 0,
      rng: self.rng,
      // We do not use `cnt` within Counter, but setting it here allows the compiler
      // to do a 32-bit merged load/store.
      cnt: self.cnt,
    }
  }
  #[inline]
  fn rollback(&mut self, checkpoint: &WriterCheckpoint) {
    self.rng = checkpoint.rng;
    self.s.bits = checkpoint.stream_size;
  }
}

/// The Recorder does not produce a range-coded bitstream, but it
/// still tracks the range coding progress like in an Encoder, as it
/// neds to be able to report bit costs for RDO decisions.  It stores a
/// pair of mostly-computed range coding values per token recorded.
impl StorageBackend for WriterBase<WriterRecorder> {
  type Run = ();
  #[inline(always)]
  fn start_run(&self) {}
  #[inline]
  fn store(&mut self, fl: u16, fh: u16, nms: u16) {
    let (_l, r) = self.lr_compute(fl, fh, nms);
    let d = r.leading_zeros() as usize;

    self.s.bits += d;
    self.rng = r << d;
    self.s.storage.push(Token::new(fl, fh, nms));
  }
  #[inline]
  fn stream_bits(&mut self) -> usize {
    self.s.bits
  }
  #[inline]
  fn checkpoint(&mut self) -> WriterCheckpoint {
    WriterCheckpoint {
      stream_size: self.s.bits,
      backend_var: self.s.storage.len() as u64,
      rng: self.rng,
      cnt: self.cnt,
    }
  }
  #[inline]
  fn rollback(&mut self, checkpoint: &WriterCheckpoint) {
    self.rng = checkpoint.rng;
    self.cnt = checkpoint.cnt;
    self.s.bits = checkpoint.stream_size;
    self.s.storage.truncate(checkpoint.backend_var as usize);
  }
}

/// An Encoder produces an actual range-coded bitstream from passed in
/// tokens.  It does not retain any information about the coded
/// tokens, only the resulting bitstream, and so it cannot be replayed
/// (only checkpointed and rolled back).
impl StorageBackend for WriterBase<WriterEncoder> {
  type Run = EncoderRun;
  #[inline(always)]
  fn start_run(&self) -> EncoderRun {
    EncoderRun { rng: self.rng, cnt: self.cnt, low: self.s.low }
  }
  #[inline(always)]
  fn store_in(&mut self, run: &mut EncoderRun, fl: u16, fh: u16, nms: u16) {
    let (l, r) = lr_compute(run.rng, fl, fh, nms);
    run.narrow(&mut self.s.precarry, l, r);
  }
  #[inline(always)]
  fn store_bit_in(&mut self, run: &mut EncoderRun, bit: bool) {
    let (l, r) = half_compute(run.rng, bit);
    run.narrow(&mut self.s.precarry, l, r);
  }
  #[inline(always)]
  fn end_run(&mut self, run: EncoderRun) {
    (self.rng, self.cnt, self.s.low) = (run.rng, run.cnt, run.low);
  }
  #[inline]
  fn store(&mut self, fl: u16, fh: u16, nms: u16) {
    let (l, r) = self.lr_compute(fl, fh, nms);
    self.narrow(l, r);
  }
  #[inline]
  fn store_bit(&mut self, bit: bool) {
    let (l, r) = half_compute(self.rng, bit);
    self.narrow(l, r);
  }
  fn store_recorded(&mut self, tokens: &[Token]) {
    let mut run = StorageBackend::start_run(self);
    for token in tokens {
      let (fl, fh, nms) = token.parts();
      self.store_in(&mut run, fl, fh, nms);
    }
    StorageBackend::end_run(self, run);
  }
  #[inline]
  fn stream_bits(&mut self) -> usize {
    self.s.precarry.len() * 8
  }
  #[inline]
  fn checkpoint(&mut self) -> WriterCheckpoint {
    WriterCheckpoint {
      stream_size: self.s.precarry.len(),
      backend_var: self.s.low,
      rng: self.rng,
      cnt: self.cnt,
    }
  }
  fn rollback(&mut self, checkpoint: &WriterCheckpoint) {
    self.rng = checkpoint.rng;
    self.cnt = checkpoint.cnt;
    self.s.low = checkpoint.backend_var;
    self.s.precarry.truncate(checkpoint.stream_size);
  }
}

/// A few local helper functions needed by the Writer that are not
/// part of the public interface.
impl<S> WriterBase<S> {
  /// Internal constructor called by the subtypes that implement the
  /// actual encoder and Recorder.
  #[inline]
  const fn new(storage: S) -> Self {
    WriterBase { rng: 0x8000, cnt: -9, fake_bits_frac: 0, s: storage }
  }

  #[inline]

  /// Compute low and range values from token cdf values and local state
  const fn lr_compute(&self, fl: u16, fh: u16, nms: u16) -> (u32, u16) {
    lr_compute(self.rng, fl, fh, nms)
  }

  /// Given the current total integer number of bits used and the current value of
  /// rng, computes the fraction number of bits used to `OD_BITRES` precision.
  /// This is used by `od_ec_enc_tell_frac()` and `od_ec_dec_tell_frac()`.
  /// `nbits_total`: The number of whole bits currently used, i.e., the value
  ///                returned by `od_ec_enc_tell()` or `od_ec_dec_tell()`.
  /// `rng`: The current value of rng from either the encoder or decoder state.
  /// Return: The number of bits scaled by `2**OD_BITRES`.
  ///         This will always be slightly larger than the exact value (e.g., all
  ///         rounding error is in the positive direction).
  fn frac_compute(nbits_total: u32, mut rng: u32) -> u32 {
    // To handle the non-integral number of bits still left in the encoder/decoder
    //  state, we compute the worst-case number of bits of val that must be
    //  encoded to ensure that the value is inside the range for any possible
    //  subsequent bits.
    // The computation here is independent of val itself (the decoder does not
    //  even track that value), even though the real number of bits used after
    //  od_ec_enc_done() may be 1 smaller if rng is a power of two and the
    //  corresponding trailing bits of val are all zeros.
    // If we did try to track that special case, then coding a value with a
    //  probability of 1/(1 << n) might sometimes appear to use more than n bits.
    // This may help explain the surprising result that a newly initialized
    //  encoder or decoder claims to have used 1 bit.
    let nbits = nbits_total << OD_BITRES;
    let mut l = 0;
    for _ in 0..OD_BITRES {
      rng = (rng * rng) >> 15;
      let b = rng >> 16;
      l = (l << 1) | b;
      rng >>= b;
    }
    nbits - l
  }
}

impl<S> WriterBase<S>
where
  Self: StorageBackend,
{
  /// `Writer::symbol_with_update` for a symbol that may be taken back.
  #[inline(never)]
  fn logged_symbol_with_update<const CDF_LEN: usize>(
    &mut self, s: u32, cdf: CDFOffset<CDF_LEN>, log: &mut CDFContextLog,
    fc: &mut CDFContext,
  ) {
    let cdf = log.push(fc, cdf);
    self.symbol(s, cdf);
    update_cdf(cdf, s);
  }
}

/// Replay implementation specific to the Recorder
impl WriterBase<WriterRecorder> {
  /// Leaves the recorder as new, but with its memory.
  pub(crate) fn clear(&mut self) {
    let mut storage = std::mem::take(&mut self.s.storage);
    storage.clear();
    *self = WriterBase::new(WriterRecorder { storage, bits: 0 });
  }

  /// Replay without consuming the tokens.
  pub(crate) fn replay_to<S: StorageBackend>(&self, dest: &mut S) {
    self.replay_part(.., dest);
  }

  /// Replay only the tokens of `range`.
  pub(crate) fn replay_part<S: StorageBackend>(
    &self, range: impl SliceIndex<[Token], Output = [Token]>, dest: &mut S,
  ) {
    dest.store_recorded(&self.s.storage[range]);
  }

  /// How many tokens there are.
  pub(crate) fn tokens(&self) -> usize {
    self.s.storage.len()
  }
}

/// Done implementation specific to the Encoder
impl WriterBase<WriterEncoder> {
  /// The buffer of an encoder that is done, for another one.
  pub(crate) fn into_buffer(self) -> Vec<u16> {
    self.s.precarry
  }

  /// Take the part of the range that starts at `l` and is `r` wide.
  #[inline(always)]
  fn narrow(&mut self, l: u32, r: u16) {
    let d = r.leading_zeros();
    // `low` holds `cnt + 26` bits, the carry included, so it has room for the
    // shift by at most 15 bits as long as `cnt` is below `DRAIN_AT`.
    self.s.low = (self.s.low + ec_window::from(l)) << d;
    self.rng = r << d;
    self.cnt += d as i16;
    if self.cnt >= DRAIN_AT {
      self.drain();
    }
  }

  // Called for one symbol in many, so that the others need no stack frame
  #[inline(never)]
  fn drain(&mut self) {
    (self.cnt, self.s.low) = drain(&mut self.s.precarry, self.cnt, self.s.low);
  }

  /// Indicates that there are no more symbols to encode.  Flushes
  /// remaining state into coding and returns a vector containing the
  /// final bitstream.
  pub fn done(&mut self) -> Vec<u8> {
    // We output the minimum number of bits that ensures that the symbols encoded
    // thus far will be decoded correctly regardless of the bits that follow.
    while self.cnt >= 0 {
      let below = self.cnt + 16;
      self.s.precarry.push((self.s.low >> below) as u16);
      self.s.low &= (1 << below) - 1;
      self.cnt -= 8;
    }
    let l = self.s.low;
    let mut c = self.cnt;
    let mut s = 10;
    let m = 0x3FFF;
    let mut e = ((l + m) & !m) | (m + 1);

    s += c;

    if s > 0 {
      let mut n = (1 << (c + 16)) - 1;

      loop {
        self.s.precarry.push((e >> (c + 16)) as u16);
        e &= n;
        s -= 8;
        c -= 8;
        n >>= 8;

        if s <= 0 {
          break;
        }
      }
    }

    let mut c = 0;
    let mut offs = self.s.precarry.len();
    // dynamic allocation: grows during encode
    let mut out = vec![0_u8; offs];
    while offs > 0 {
      offs -= 1;
      c += self.s.precarry[offs];
      out[offs] = c as u8;
      c >>= 8;
    }

    out
  }
}

/// The two ends of the range of symbol `s`, and how many symbols start there.
#[inline(always)]
fn part_of<const CDF_LEN: usize>(
  s: u32, cdf: &[u16; CDF_LEN],
) -> (u16, u16, u16) {
  debug_assert!(cdf[cdf.len() - 1] < (1 << EC_PROB_SHIFT));
  let s = s as usize;
  debug_assert!(s < cdf.len());
  // The above is stricter than the following overflow check: s <= cdf.len()
  let nms = cdf.len() - s;
  // Whether a symbol is the first is hard to predict, so what is before it is
  // read in any case.
  // SAFETY: We asserted that s is less than the length of the cdf
  let before = unsafe { *cdf.get_unchecked(s.saturating_sub(1)) };
  let fl = if s > 0 { before } else { 32768 };
  // SAFETY: We asserted that s is less than the length of the cdf
  let fh = unsafe { *cdf.get_unchecked(s) };
  debug_assert!((fh >> EC_PROB_SHIFT) <= (fl >> EC_PROB_SHIFT));
  debug_assert!(fl <= 32768);
  (fl, fh, nms as u16)
}

/// Generic/shared implementation for `Writer`s with `StorageBackend`s
/// (ie, `Encoder`s and `Recorder`s)
impl<S> Writer for WriterBase<S>
where
  WriterBase<S>: StorageBackend,
{
  type Run = <Self as StorageBackend>::Run;
  #[inline(always)]
  fn start_run(&self) -> Self::Run {
    StorageBackend::start_run(self)
  }
  #[inline(always)]
  fn symbol_in<const CDF_LEN: usize>(
    &mut self, run: &mut Self::Run, s: u32, cdf: &mut [u16; CDF_LEN],
  ) {
    let (fl, fh, nms) = part_of(s, cdf);
    update_cdf(cdf, s);
    self.store_in(run, fl, fh, nms);
  }
  #[inline(always)]
  fn bit_in(&mut self, run: &mut Self::Run, bit: bool) {
    self.store_bit_in(run, bit);
  }
  #[inline(always)]
  fn end_run(&mut self, run: Self::Run) {
    StorageBackend::end_run(self, run);
  }
  /// Encode a single binary value.
  /// `val`: The value to encode (0 or 1).
  /// `f`: The probability that the val is one, scaled by 32768.
  fn bool(&mut self, val: bool, f: u16) {
    debug_assert!(0 < f);
    debug_assert!(f < 32768);
    self.symbol(u32::from(val), &[f, 0]);
  }
  /// Encode a single boolean value.
  ///
  /// - `val`: The value to encode (`false` or `true`).
  /// - `f`: The probability that the `val` is `true`, scaled by `32768`.
  #[inline]
  fn bit(&mut self, bit: u16) {
    self.store_bit(bit == 1);
  }
  // fake add bits
  #[inline]
  fn counts_only(&self) -> bool {
    self.is_counter()
  }
  fn add_bits_frac(&mut self, bits_frac: u32) {
    self.fake_bits_frac += bits_frac
  }
  /// Encode a literal bitstring, bit by bit in MSB order, with flat
  /// probability.
  ///
  /// - 'bits': Length of bitstring
  /// - 's': Bit string to encode
  fn literal(&mut self, bits: u8, s: u32) {
    for bit in (0..bits).rev() {
      self.bit((1 & (s >> bit)) as u16);
    }
  }
  /// Encodes a symbol given a cumulative distribution function (CDF) table in Q15.
  ///
  /// - `s`: The index of the symbol to encode.
  /// - `cdf`: The CDF, such that symbol s falls in the range
  ///   `[s > 0 ? cdf[s - 1] : 0, cdf[s])`.
  ///   The values must be monotonically non-decreasing, and the last value
  ///   must be greater than 32704. There should be at most 16 values.
  ///   The lower 6 bits of the last value hold the count.
  #[inline(always)]
  fn symbol<const CDF_LEN: usize>(&mut self, s: u32, cdf: &[u16; CDF_LEN]) {
    let (fl, fh, nms) = part_of(s, cdf);
    self.store(fl, fh, nms);
  }
  /// Encodes a symbol given a cumulative distribution function (CDF)
  /// table in Q15, then updates the CDF probabilities to reflect we've
  /// written one more symbol 's'.
  ///
  /// - `s`: The index of the symbol to encode.
  /// - `cdf`: The CDF, such that symbol s falls in the range
  ///   `[s > 0 ? cdf[s - 1] : 0, cdf[s])`.
  ///   The values must be monotonically non-decreasing, and the last value
  ///   must be greater 32704. There should be at most 16 values.
  ///   The lower 6 bits of the last value hold the count.
  fn symbol_with_update<const CDF_LEN: usize>(
    &mut self, s: u32, cdf: CDFOffset<CDF_LEN>, log: &mut CDFContextLog,
    fc: &mut CDFContext,
  ) {
    if self.counts_only() {
      // What is only counted is always taken back.
      let cdf = log.push(fc, cdf);
      self.symbol(s, cdf);
      update_cdf(cdf, s);
    } else if log.keeps() {
      self.logged_symbol_with_update(s, cdf, log, fc);
    } else {
      let cdf = log.pass(fc, cdf);
      let (fl, fh, nms) = part_of(s, cdf);
      update_cdf(cdf, s);
      // At the end, for a call out of it to need no stack frame
      self.store(fl, fh, nms);
    }
  }
  /// Returns approximate cost for a symbol given a cumulative
  /// distribution function (CDF) table and current write state.
  ///
  /// - `s`: The index of the symbol to encode.
  /// - `cdf`: The CDF, such that symbol s falls in the range
  ///   `[s > 0 ? cdf[s - 1] : 0, cdf[s])`.
  ///   The values must be monotonically non-decreasing, and the last value
  ///   must be greater than 32704. There should be at most 16 values.
  ///   The lower 6 bits of the last value hold the count.
  fn symbol_bits(&self, s: u32, cdf: &[u16]) -> u32 {
    debug_assert!(cdf[cdf.len() - 1] < (1 << EC_PROB_SHIFT));
    debug_assert!(32768 <= self.rng);
    let rng = (self.rng >> 8) as u32;
    let fh = cdf[s as usize] as u32 >> EC_PROB_SHIFT;
    let r: u32 = if s > 0 {
      let fl = cdf[s as usize - 1] as u32 >> EC_PROB_SHIFT;
      ((rng * fl) >> (7 - EC_PROB_SHIFT)) - ((rng * fh) >> (7 - EC_PROB_SHIFT))
        + EC_MIN_PROB
    } else {
      let nms1 = cdf.len() as u32 - s - 1;
      self.rng as u32
        - ((rng * fh) >> (7 - EC_PROB_SHIFT))
        - nms1 * EC_MIN_PROB
    };

    // The whole bits already written cancel in the difference. Start at one
    // so both fractional costs are representable for any normalized range.
    let pre = Self::frac_compute(1, u32::from(self.rng));
    let d = r.leading_zeros() - 16;
    Self::frac_compute(1 + d, r << d) - pre
  }
  /// Write a value `v` in `[0, n-1]` quasi-uniformly
  /// - `n`: size of interval
  /// - `v`: value to encode
  fn write_quniform(&mut self, n: u32, v: u32) {
    if n > 1 {
      let l = 32 - n.leading_zeros() as u8;
      let m = (1 << l) - n;
      if v < m {
        self.literal(l - 1, v);
      } else {
        self.literal(l - 1, m + ((v - m) >> 1));
        self.literal(1, (v - m) & 1);
      }
    }
  }
  /// Returns the number of bits "used" by the encoded symbols so far.
  /// This same number can be computed in either the encoder or the
  /// decoder, and is suitable for making coding decisions.  The value
  /// will be the same whether using an `Encoder` or `Recorder`.
  ///
  /// Return: The integer number of bits.
  ///         This will always be slightly larger than the exact value (e.g., all
  ///          rounding error is in the positive direction).
  fn tell(&mut self) -> u32 {
    // The 10 here counteracts the offset of -9 baked into cnt, and adds 1 extra
    // bit, which we reserve for terminating the stream.
    // Added rate estimates count once, in `tell_frac`.
    (((self.stream_bits()) as i32) + (self.cnt as i32) + 10) as u32
  }
  /// Returns the number of bits "used" by the encoded symbols so far.
  /// This same number can be computed in either the encoder or the
  /// decoder, and is suitable for making coding decisions. The value
  /// will be the same whether using an `Encoder` or `Recorder`.
  ///
  /// Return: The number of bits scaled by `2**OD_BITRES`.
  ///         This will always be slightly larger than the exact value (e.g., all
  ///          rounding error is in the positive direction).
  fn tell_frac(&mut self) -> u32 {
    Self::frac_compute(self.tell(), self.rng as u32) + self.fake_bits_frac
  }
  /// Save current point in coding/recording to a checkpoint that can
  /// be restored later.  A `WriterCheckpoint` can be generated for an
  /// `Encoder` or `Recorder`, but can only be used to rollback the `Writer`
  /// instance from which it was generated.
  fn checkpoint(&mut self) -> WriterCheckpoint {
    StorageBackend::checkpoint(self)
  }
  /// Roll back a given `Writer` to the state saved in the `WriterCheckpoint`
  ///
  /// - 'wc': Saved `Writer` state/posiiton to restore
  fn rollback(&mut self, wc: &WriterCheckpoint) {
    StorageBackend::rollback(self, wc)
  }
}

pub trait BCodeWriter {
  /// # Errors
  ///
  /// - Returns `std::io::Error` if the writer cannot be written to.
  fn write_quniform(&mut self, n: u16, v: u16) -> Result<(), std::io::Error>;
}

impl<W: io::Write> BCodeWriter for BitWriter<W, BigEndian> {
  fn write_quniform(&mut self, n: u16, v: u16) -> Result<(), std::io::Error> {
    if n > 1 {
      let l = 16 - n.leading_zeros() as u8;
      let m = (1 << l) - n;
      if v < m {
        self.write_var(l as u32 - 1, v)
      } else {
        self.write_var(l as u32 - 1, m + ((v - m) >> 1))?;
        self.write::<1, u16>((v - m) & 1)
      }
    } else {
      Ok(())
    }
  }
}

pub(crate) fn cdf_to_pdf<const CDF_LEN: usize>(
  cdf: &[u16; CDF_LEN],
) -> [u16; CDF_LEN] {
  let mut pdf = [0; CDF_LEN];
  let mut z = 32768u16 >> EC_PROB_SHIFT;
  for (d, &a) in pdf.iter_mut().zip(cdf.iter()) {
    *d = z - (a >> EC_PROB_SHIFT);
    z = a >> EC_PROB_SHIFT;
  }
  pdf
}

pub(crate) mod rust {
  // Function to update the CDF for Writer calls that do so.
  #[inline]
  pub fn update_cdf<const N: usize>(cdf: &mut [u16; N], val: u32) {
    use crate::av1::enc::context::CDF_LEN_MAX;
    let nsymbs = cdf.len();
    let mut rate = 3 + (nsymbs >> 1).min(2);
    if let Some(count) = cdf.last_mut() {
      rate += (*count >> 4) as usize;
      *count += 1 - (*count >> 5);
    } else {
      return;
    }
    // Single loop (faster)
    for (i, v) in
      cdf[..nsymbs - 1].iter_mut().enumerate().take(CDF_LEN_MAX - 1)
    {
      if i as u32 >= val {
        *v -= *v >> rate;
      } else {
        *v += (32768 - *v) >> rate;
      }
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;

  const WINDOW_SIZE: i16 = 32;
  const LOTS_OF_BITS: i16 = 0x4000;

  #[derive(Debug)]
  struct Reader<'a> {
    buf: &'a [u8],
    bptr: usize,
    dif: u32,
    rng: u16,
    cnt: i16,
  }

  impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
      let mut r = Reader {
        buf,
        bptr: 0,
        dif: (1 << (WINDOW_SIZE - 1)) - 1,
        rng: 0x8000,
        cnt: -15,
      };
      r.refill();
      r
    }

    fn refill(&mut self) {
      let mut s = WINDOW_SIZE - 9 - (self.cnt + 15);
      while s >= 0 && self.bptr < self.buf.len() {
        assert!(s <= WINDOW_SIZE - 8);
        self.dif ^= (self.buf[self.bptr] as u32) << s;
        self.cnt += 8;
        s -= 8;
        self.bptr += 1;
      }
      if self.bptr >= self.buf.len() {
        self.cnt = LOTS_OF_BITS;
      }
    }

    fn normalize(&mut self, dif: u32, rng: u32) {
      assert!(rng <= 65536);
      let d = rng.leading_zeros() - 16;
      //let d = 16 - (32-rng.leading_zeros());
      self.cnt -= d as i16;
      /*This is equivalent to shifting in 1's instead of 0's.*/
      self.dif = ((dif + 1) << d) - 1;
      self.rng = (rng << d) as u16;
      if self.cnt < 0 {
        self.refill()
      }
    }

    fn bool(&mut self, f: u32) -> bool {
      assert!(f < 32768);
      let r = self.rng as u32;
      assert!(self.dif >> (WINDOW_SIZE - 16) < r);
      assert!(32768 <= r);
      let v = (((r >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
        + EC_MIN_PROB;
      let vw = v << (WINDOW_SIZE - 16);
      let (dif, rng, ret) = if self.dif >= vw {
        (self.dif - vw, r - v, false)
      } else {
        (self.dif, v, true)
      };
      self.normalize(dif, rng);
      ret
    }

    fn symbol(&mut self, icdf: &[u16]) -> i32 {
      let r = self.rng as u32;
      assert!(self.dif >> (WINDOW_SIZE - 16) < r);
      assert!(32768 <= r);
      let n = icdf.len() as u32 - 1;
      let c = self.dif >> (WINDOW_SIZE - 16);
      let mut v = self.rng as u32;
      let mut ret = 0i32;
      let mut u = v;
      v = ((r >> 8) * (icdf[ret as usize] as u32 >> EC_PROB_SHIFT))
        >> (7 - EC_PROB_SHIFT);
      v += EC_MIN_PROB * (n - ret as u32);
      while c < v {
        u = v;
        ret += 1;
        v = ((r >> 8) * (icdf[ret as usize] as u32 >> EC_PROB_SHIFT))
          >> (7 - EC_PROB_SHIFT);
        v += EC_MIN_PROB * (n - ret as u32);
      }
      assert!(v < u);
      assert!(u <= r);
      let new_dif = self.dif - (v << (WINDOW_SIZE - 16));
      self.normalize(new_dif, u - v);
      ret
    }
  }

  #[test]
  fn booleans() {
    let mut w = WriterEncoder::new();

    w.bool(false, 1);
    w.bool(true, 2);
    w.bool(false, 3);
    w.bool(true, 1);
    w.bool(true, 2);
    w.bool(false, 3);

    let b = w.done();

    let mut r = Reader::new(&b);

    assert!(!r.bool(1));
    assert!(r.bool(2));
    assert!(!r.bool(3));
    assert!(r.bool(1));
    assert!(r.bool(2));
    assert!(!r.bool(3));
  }

  #[test]
  fn cdf() {
    let cdf = [7296, 3819, 1716, 0];

    let mut w = WriterEncoder::new();

    w.symbol(0, &cdf);
    w.symbol(0, &cdf);
    w.symbol(0, &cdf);
    w.symbol(1, &cdf);
    w.symbol(1, &cdf);
    w.symbol(1, &cdf);
    w.symbol(2, &cdf);
    w.symbol(2, &cdf);
    w.symbol(2, &cdf);

    let b = w.done();

    let mut r = Reader::new(&b);

    assert_eq!(r.symbol(&cdf), 0);
    assert_eq!(r.symbol(&cdf), 0);
    assert_eq!(r.symbol(&cdf), 0);
    assert_eq!(r.symbol(&cdf), 1);
    assert_eq!(r.symbol(&cdf), 1);
    assert_eq!(r.symbol(&cdf), 1);
    assert_eq!(r.symbol(&cdf), 2);
    assert_eq!(r.symbol(&cdf), 2);
    assert_eq!(r.symbol(&cdf), 2);
  }

  #[test]
  fn mixed() {
    let cdf = [7296, 3819, 1716, 0];

    let mut w = WriterEncoder::new();

    w.symbol(0, &cdf);
    w.bool(true, 2);
    w.symbol(0, &cdf);
    w.bool(true, 2);
    w.symbol(0, &cdf);
    w.bool(true, 2);
    w.symbol(1, &cdf);
    w.bool(true, 1);
    w.symbol(1, &cdf);
    w.bool(false, 2);
    w.symbol(1, &cdf);
    w.symbol(2, &cdf);
    w.symbol(2, &cdf);
    w.symbol(2, &cdf);

    let b = w.done();

    let mut r = Reader::new(&b);

    assert_eq!(r.symbol(&cdf), 0);
    assert!(r.bool(2));
    assert_eq!(r.symbol(&cdf), 0);
    assert!(r.bool(2));
    assert_eq!(r.symbol(&cdf), 0);
    assert!(r.bool(2));
    assert_eq!(r.symbol(&cdf), 1);
    assert!(r.bool(1));
    assert_eq!(r.symbol(&cdf), 1);
    assert!(!r.bool(2));
    assert_eq!(r.symbol(&cdf), 1);
    assert_eq!(r.symbol(&cdf), 2);
    assert_eq!(r.symbol(&cdf), 2);
    assert_eq!(r.symbol(&cdf), 2);
  }

  /// Recordings from one reused recorder replay to the bytes, and count the
  /// bits, of coding the same symbols directly.
  #[test]
  fn even_bits_are_symbols_of_even_odds() {
    let cdf = [7296, 3819, 1716, 0];
    let mut w = WriterEncoder::new();
    let mut other = WriterEncoder::new();
    for i in 0..4000_u32 {
      let v = i.wrapping_mul(0x9e37_79b9) >> 28;
      w.bit(v as u16 & 1);
      other.symbol(v & 1, &[HALF, 0]);
      if v & 2 != 0 {
        w.symbol(v >> 2, &cdf);
        other.symbol(v >> 2, &cdf);
      }
      assert_eq!(w.tell_frac(), other.tell_frac());
    }
    assert_eq!(w.done(), other.done());
  }

  /// Runs make the same bytes, bits and probabilities as single symbols, for
  /// all writers.
  #[test]
  fn runs_are_their_symbols() {
    fn check<W: Writer>(mut single: W, mut runs: W) -> (W, W) {
      let mut cdfs = [[24000, 12000, 6000, 0_u16]; 3];
      let mut pairs = [[1000, 0_u16], [31000, 0]];
      let (mut cdfs_in, mut pairs_in) = (cdfs, pairs);
      let mut x = 1_u32;
      for len in 0..300 {
        let mut run = runs.start_run();
        for _ in 0..len {
          x = x.wrapping_mul(0x9e37_79b9).rotate_left(13).wrapping_add(77);
          let i = (x >> 4) as usize;
          // Mostly likely symbols, and runs of unlikely ones
          let s = if x >> 28 == 0 { 3 } else { (x >> 8 & 3) * (x >> 12 & 1) };
          single.symbol(s, &cdfs[i % 3]);
          update_cdf(&mut cdfs[i % 3], s);
          runs.symbol_in(&mut run, s, &mut cdfs_in[i % 3]);
          single.bit((x >> 16 & 1) as u16);
          runs.bit_in(&mut run, x >> 16 & 1 == 1);
          single.symbol(s & 1, &pairs[i % 2]);
          update_cdf(&mut pairs[i % 2], s & 1);
          runs.symbol_in(&mut run, s & 1, &mut pairs_in[i % 2]);
        }
        runs.end_run(run);
        assert_eq!(single.tell_frac(), runs.tell_frac());
        assert_eq!((cdfs, pairs), (cdfs_in, pairs_in));
      }
      (single, runs)
    }
    check(WriterCounter::new(), WriterCounter::new());
    let (single, runs) = check(WriterRecorder::new(), WriterRecorder::new());
    let (mut coded, mut coded_runs) =
      check(WriterEncoder::new(), WriterEncoder::new());
    let mut replayed = WriterEncoder::new();
    single.replay_to(&mut replayed);
    let coded = coded.done();
    assert_eq!(coded, coded_runs.done());
    assert_eq!(coded, replayed.done());
    let mut replayed = WriterEncoder::new();
    runs.replay_to(&mut replayed);
    assert_eq!(coded, replayed.done());
  }

  #[test]
  fn recordings_replay_to_the_same_bytes() {
    let cdfs: [[u16; 4]; 3] = [
      [32767, 16385, 64, 0],
      [20011, 20001, 9999, 0],
      [32768 - 63, 129, 65, 0],
    ];
    let write = |w: &mut dyn FnMut(u32, &[u16; 4], u16), part: u32| {
      for i in 0..700 {
        let x = (i * 7919 + part * 104729) >> 3;
        w(x % 4, &cdfs[(x / 4 % 3) as usize], 1 + (x * 977 % 32767) as u16);
      }
    };
    let mut direct = WriterEncoder::new();
    let mut replayed = WriterEncoder::new();
    let mut recorder = WriterRecorder::new();
    for part in 0..3 {
      write(
        &mut |s, cdf, f| {
          direct.symbol(s, cdf);
          direct.bool(s & 1 == 1, f);
        },
        part,
      );
      let empty = Writer::checkpoint(&mut recorder);
      recorder.literal(9, 300);
      Writer::rollback(&mut recorder, &empty);
      let mut fresh = WriterRecorder::new();
      write(
        &mut |s, cdf, f| {
          recorder.symbol(s, cdf);
          recorder.bool(s & 1 == 1, f);
          fresh.symbol(s, cdf);
          fresh.bool(s & 1 == 1, f);
        },
        part,
      );
      assert_eq!(recorder.tell_frac(), fresh.tell_frac());
      recorder.replay_to(&mut replayed);
      recorder.clear();
      assert_eq!(recorder.tell_frac(), WriterRecorder::new().tell_frac());
    }
    assert_eq!(direct.done(), replayed.done());
  }
}
