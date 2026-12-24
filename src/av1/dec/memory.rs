//! How much memory a frame takes, worked out from its headers.
//!
//! This follows what `rav1d_submit_frame`, `rav1d_decode_frame_init` and the
//! functions that call them allocate, and has to change with them. The test
//! `tests/memory.rs` of the `avif-turbo` crate holds it to what is measured.

#![forbid(unsafe_code)]

use std::ffi::c_int;
use std::{cmp, mem};

use crate::av1::dec::data::Data;
use crate::av1::dec::decode::{can_give_rows, n_frame_threads, ring_len, TileRows};
use crate::av1::dec::env::BlockContext;
use crate::av1::dec::error::{Rav1dError, Rav1dResult};
use crate::av1::dec::filmgrain::FG_BLOCK_SIZE;
use crate::av1::dec::headers::{
    Rav1dFrameHeader, Rav1dPixelLayout, Rav1dRestorationType, Rav1dSequenceHeader,
};
use crate::av1::dec::internal::{Rav1dState, Rav1dTaskContext, Rav1dTileGroup, Rav1dTileState};
use crate::av1::dec::levels::SegmentId;
use crate::av1::dec::lf_mask::{Av1Filter, Av1Restoration};
use crate::av1::dec::picture::Rav1dPictureParameters;
use crate::av1::dec::refmvs::RefMvsBlock;
use crate::av1::dec::rust_api::Settings;
use crate::av1::dec::settings::RAV1D_MAX_THREADS;
use crate::av1::dec::{gen_picture, rav1d_open, Grain, Rav1dRowDecoder};

/// The headers and other small things a frame has, whatever its size.
const SMALL: u64 = 16 << 10;
/// What it takes to start a thread, besides its stack.
const THREAD: u64 = 2 << 10;

/// How many bytes the decoder allocates at most for the first picture of some
/// data, in the different ways it can be decoded.
///
/// It is worked out from the headers, before any of it is allocated. Stacks of
/// threads are not in it, nor is what the allocator adds.
#[derive(Clone, Copy, Debug)]
pub struct FrameMemory {
    /// Before and after super-resolution.
    width: [c_int; 2],
    height: c_int,
    layout: Rav1dPixelLayout,
    bpc: u8,
    sb128: bool,
    tile_cols: u8,
    tile_rows: u8,
    /// The superblock rows the planes need for several threads.
    ring: c_int,
    gives_rows: bool,
    grain: bool,
    segments: bool,
    deblocking: bool,
    same_levels: bool,
    cdef: bool,
    restored: [bool; 3],
}

/// `n` values of type `T`.
fn many<T>(n: impl TryInto<u64>) -> u64 {
    let n = n.try_into().unwrap_or(u64::MAX);
    n.saturating_mul(mem::size_of::<T>() as u64)
}

fn sum(parts: &[u64]) -> u64 {
    parts.iter().fold(0, |sum, &part| sum.saturating_add(part))
}

impl FrameMemory {
    /// Reads the headers in `data`, and decodes nothing. How many threads
    /// `settings` allows does not matter.
    ///
    /// Returns [`Rav1dError::TryAgain`] when there is no picture in `data`.
    pub fn new(data: &[u8], settings: &Settings) -> Rav1dResult<Self> {
        if data.is_empty() {
            return Err(Rav1dError::InvalidArgument);
        }
        let mut state = Rav1dState {
            in_0: Some(data.into()),
            stop_at_headers: true,
            ..Default::default()
        };
        gen_picture(&rav1d_open(&settings.inner), &mut state, None)?;
        let (seq_hdr, frame_hdr) = state.headers.ok_or(Rav1dError::TryAgain)?;
        Ok(Self::of(&seq_hdr, &frame_hdr, settings.inner.apply_grain))
    }

    fn of(seq_hdr: &Rav1dSequenceHeader, frame_hdr: &Rav1dFrameHeader, apply_grain: bool) -> Self {
        Self {
            width: frame_hdr.size.width.map(|width| width as c_int),
            height: frame_hdr.size.height as c_int,
            layout: seq_hdr.layout,
            bpc: 8 + 2 * seq_hdr.hbd,
            sb128: seq_hdr.sb128 != 0,
            tile_cols: frame_hdr.tiling.cols,
            tile_rows: frame_hdr.tiling.rows,
            ring: ring_len(&frame_hdr.tiling),
            gives_rows: can_give_rows(frame_hdr),
            grain: apply_grain && frame_hdr.film_grain.has_grain(),
            segments: frame_hdr.segmentation.enabled,
            deblocking: frame_hdr.has_deblocking(),
            same_levels: !frame_hdr.segmentation.enabled && frame_hdr.delta.lf.present == 0,
            cdef: seq_hdr.cdef != 0 && frame_hdr.has_cdef_strength(),
            restored: frame_hdr
                .restoration
                .r#type
                .map(|r#type| r#type != Rav1dRestorationType::None),
        }
    }

    /// See [`RowDecoder::n_tiles`](crate::av1::dec::RowDecoder::n_tiles).
    pub fn n_tiles(&self) -> usize {
        usize::from(self.tile_cols) * usize::from(self.tile_rows)
    }

    /// See [`RowDecoder::gives_parts`](crate::av1::dec::RowDecoder::gives_parts).
    pub fn gives_parts(&self) -> bool {
        self.gives_rows
    }

    /// The most rows that come at once from a picture that is not held whole.
    pub fn rows_at_once(&self) -> u32 {
        // The last ones have the 8 rows above their superblock row with them,
        // and grain holds back those of a block that is not complete.
        let grain = if self.grain { FG_BLOCK_SIZE as u32 } else { 0 };
        4 * self.sb_step() as u32 + 8 + grain
    }

    /// A [`Picture`](crate::av1::dec::Picture) that is decoded.
    pub fn picture(&self) -> u64 {
        SMALL.saturating_add(self.samples(1, None))
    }

    /// [`decode_picture`](crate::av1::dec::decode_picture), with the picture it returns.
    pub fn decode_picture(&self, n_threads: u16) -> u64 {
        self.whole(n_threads, self.samples(1, None))
    }

    /// [`decode_rows`](crate::av1::dec::decode_rows).
    pub fn decode_rows(&self, n_threads: u16) -> u64 {
        if self.gives_rows {
            sum(&[self.frame(self.threads(n_threads), true), self.grain_rows()])
        } else {
            self.whole(n_threads, self.grain_rows())
        }
    }

    /// A [`RowDecoder`](crate::av1::dec::RowDecoder), at any step.
    pub fn row_decoder(&self) -> u64 {
        // They are moved from one list to another.
        let itself = many::<Rav1dRowDecoder>(2);
        let last_rows = if self.gives_rows {
            self.samples(0, Some(8))
        } else {
            0
        };
        sum(&[
            itself,
            self.tables(1, true),
            self.planes(1, true, true),
            last_rows,
        ])
        .saturating_add(self.grain_rows())
    }

    /// A [`Scratch`](crate::av1::dec::Scratch) that decoders of all these frames use.
    pub fn scratch<'a>(frames: impl IntoIterator<Item = &'a Self>) -> u64 {
        let mut held = [0; 2];
        for frame in frames.into_iter().filter(|frame| frame.gives_rows) {
            let rows = Some(frame.window());
            held[1] = cmp::max(held[1], frame.samples(1, rows));
            if frame.is_resized() {
                held[0] = cmp::max(held[0], frame.samples(0, rows));
            }
        }
        sum(&[many::<Rav1dTaskContext>(1), held[0], held[1]])
    }

    /// Several threads and everything they need for a picture that is held whole,
    /// and then the picture and the grain, which come after.
    fn whole(&self, n_threads: u16, grain: u64) -> u64 {
        let decode = self.frame(self.threads(n_threads), false);
        let grain = if self.grain { grain } else { 0 };
        cmp::max(decode, sum(&[self.picture(), grain]))
    }

    /// A frame and the threads that decode it.
    fn frame(&self, n_threads: usize, gives_rows: bool) -> u64 {
        sum(&[
            self.tables(n_threads, gives_rows),
            self.planes(n_threads, gives_rows, false),
            many::<Rav1dTaskContext>(n_threads),
            THREAD * (n_threads as u64 - 1),
        ])
    }

    fn threads(&self, n_threads: u16) -> usize {
        let n_threads = n_threads.clamp(1, RAV1D_MAX_THREADS as u16);
        n_frame_threads(n_threads, self.n_tiles(), self.sbh())
    }

    fn is_resized(&self) -> bool {
        self.width[0] != self.width[1]
    }

    /// The 4x4 rows of a superblock.
    fn sb_step(&self) -> c_int {
        16 << self.sb128 as c_int
    }

    /// The rows of the planes for one superblock row at a time.
    fn window(&self) -> usize {
        8 + 4 * self.sb_step() as usize
    }

    fn bh(&self) -> c_int {
        (self.height + 7 >> 3) << 1
    }

    /// How many superblock rows there are.
    fn sbh(&self) -> c_int {
        self.bh() + self.sb_step() - 1 >> 4 + self.sb128 as c_int
    }

    /// The least superblock rows several threads share, if that is not all.
    fn shared_rows(&self) -> Option<c_int> {
        Some(self.ring).filter(|&ring| ring < self.sbh())
    }

    fn parameters(&self, w: c_int) -> Rav1dPictureParameters {
        Rav1dPictureParameters {
            w,
            h: self.height,
            layout: self.layout,
            bpc: self.bpc,
        }
    }

    /// The planes before (0) or after (1) super-resolution.
    fn samples(&self, stage: usize, held_rows: Option<usize>) -> u64 {
        let len = self.parameters(self.width[stage]).memory(held_rows);
        len.map_or(u64::MAX, |len| len as u64)
    }

    /// The planes of the frame. With `in_steps` those of a window come with
    /// each step.
    fn planes(&self, n_threads: usize, gives_rows: bool, in_steps: bool) -> u64 {
        let held_rows = match (gives_rows && self.gives_rows, n_threads) {
            (false, _) => None,
            (true, 1) if in_steps => return 0,
            (true, 1) => Some(self.window()),
            (true, _) => self
                .shared_rows()
                .map(|ring| 8 + 4 * (ring * self.sb_step()) as usize),
        };
        let resized = if self.is_resized() {
            self.samples(0, held_rows)
        } else {
            0
        };
        sum(&[self.samples(1, held_rows), resized])
    }

    /// Everything the frame has besides its planes.
    fn tables(&self, n_threads: usize, gives_rows: bool) -> u64 {
        let is_single = n_threads == 1;
        let ring = if gives_rows && self.gives_rows && !is_single {
            self.shared_rows()
        } else {
            None
        };
        let sbh = self.sbh() as u64;
        let bw = (self.width[0] + 7 >> 3) << 1;
        let sb128w = (bw + 31 >> 5) as u64;
        let sb128h = (self.bh() + 31 >> 5) as u64;
        let b4_stride = (bw + 31 & !31) as u64;
        let (tile_cols, tile_rows) = (u64::from(self.tile_cols), u64::from(self.tile_rows));
        let n_tiles = tile_cols * tile_rows;
        let decoded_rows = if is_single { 1 } else { tile_rows };
        // `None` was refused with the planes.
        let strides = |stage: usize| {
            let strides = self.parameters(self.width[stage]).strides();
            strides.map_or([0; 2], |strides| strides.map(|stride| stride as u64))
        };

        let tiles = sum(&[
            // The list of the tile groups grows by one at a time.
            many::<Rav1dTileGroup>(2 * n_tiles),
            many::<Data>(n_tiles),
            many::<Rav1dTileState>(tile_cols * decoded_rows),
            many::<BlockContext>(sb128w * tile_rows),
        ]);
        let num_sb128 = sb128w * sb128h;
        let masks = match ring {
            _ if is_single => 2 * sb128w,
            Some(ring) => cmp::min(ring as u64 * sb128w, num_sb128),
            None => num_sb128,
        };
        let levels = if self.deblocking {
            let rows = if is_single || self.same_levels {
                1 + self.sb_step() as u64
            } else {
                sb128h * 32
            };
            4 * b4_stride * rows + 4 + sb128h * (tile_cols - 1) * 64
        } else {
            0
        };
        let segments = if self.segments {
            many::<SegmentId>(b4_stride * 32 * sb128h)
        } else {
            0
        };
        let filter_sbrows = if is_single {
            1
        } else {
            let sbrows = ring.map_or(sbh.next_power_of_two(), |ring| ring as u64);
            cmp::min(sbrows, 8)
        };
        let cdef = if self.cdef {
            let sets = 2 + u64::from(filter_sbrows > 1);
            let [y, uv] = strides(0);
            128 + (y + 2 * uv) * 2 * sets * filter_sbrows
        } else {
            0
        };
        let restoration = if self.restored.contains(&true) {
            let rows = (4 + (4 << u64::from(self.sb128))) * filter_sbrows;
            let [y, uv] = strides(1);
            let planes = [y, uv, uv].into_iter().zip(self.restored);
            let row = planes.map(|(stride, restored)| stride * u64::from(restored));
            let sr_sb128w = (self.width[1] + 127 >> 7) as u64;
            many::<Av1Restoration>(sr_sb128w * sb128h) + 192 + row.sum::<u64>() * rows
        } else {
            0
        };
        let n_planes = if self.layout == Rav1dPixelLayout::I400 {
            1
        } else {
            3
        };
        let edge = (sb128w * 128 * decoded_rows * n_planes) << u32::from(self.bpc > 8);
        let block_copy = if self.gives_rows {
            0
        } else {
            many::<RefMvsBlock>(35 * sb128w * 32 * decoded_rows) + 64
        };
        let schedule = if is_single {
            0
        } else {
            many::<TileRows>(n_tiles) + 8 * sbh
        };
        sum(&[
            SMALL,
            tiles,
            many::<Av1Filter>(masks),
            levels,
            segments,
            cdef,
            restoration,
            edge + 64,
            block_copy,
            schedule,
            // The tile row each superblock row starts.
            sbh,
        ])
    }

    /// What puts film grain on rows as they come.
    fn grain_rows(&self) -> u64 {
        if !self.grain {
            return 0;
        }
        let rows = self.samples(1, Some(FG_BLOCK_SIZE));
        sum(&[many::<Grain>(1), rows, rows])
    }
}
