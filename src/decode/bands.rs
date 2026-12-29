//! The decoded samples as the file stores them, a few rows at a time while
//! the AV1 decoder works.

use std::{
    borrow::Cow,
    collections::VecDeque,
    ops::Range,
    sync::{Condvar, Mutex, MutexGuard, PoisonError},
    thread,
};

use crate::av1::dec::{FrameMemory, PlanarImageComponent, RowDecoder, Rows, Scratch};

use super::{
    av1_failed, check_planes,
    convert::Planes,
    planes::{Format, sample_slice},
    settings_for,
    still::{Streams, rows_of},
};
use crate::{
    av1::SequenceHeader,
    container::{CodedImage, Image},
    error::{Av1Error, DecodeError},
    plane::{Channel, Layout, Samples},
};

/// The rows of luma that are handed out at a time from tiles that lie side by
/// side. An even number, so that they have whole rows of chroma. Tiles are
/// finished to 8 rows above a superblock row, so with few rows at a time
/// little more is held than they have in common.
pub(super) const HANDED_ROWS: u32 = 16;

/// The most bytes that are copied for the stills of a row to be decoded in
/// turns. Data in pieces is put together for the decoder, and in turns all of
/// the row's is there at once. That is to save memory, so there is no point to
/// it where the copies take a good deal; one after the other each still has its
/// copy to itself.
pub(super) const MOST_COPIED: usize = 16 << 20;

/// Some rows of the colour or of the alpha of a picture, plane by plane, as
/// the file stores them: before any [`Transform`](crate::Transform), and
/// before the matrix. [`Still::decode_rows`](crate::Still::decode_rows) hands
/// them out.
#[derive(Clone, Debug)]
pub struct CodedRows<'a> {
    width: u32,
    height: u32,
    bit_depth: u8,
    format: Format,
    rows: Range<u32>,
    planes: Vec<PlaneRows<'a>>,
}

impl<'a> CodedRows<'a> {
    /// The width of the whole picture in luma samples, before any crop or
    /// rotation.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height of the whole picture in luma samples, before any crop or
    /// rotation.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The rows of luma, or of alpha, that these are. In [`Layout::I420`] the
    /// first is even, and the end is even or the height of the picture, so
    /// that no row of chroma is shared with the next ones.
    pub fn rows(&self) -> Range<u32> {
        self.rows.clone()
    }

    /// Bits per sample: 8, 10 or 12. Colour and alpha may differ.
    pub fn bit_depth(&self) -> u8 {
        self.bit_depth
    }

    /// The planes there are and how chroma is subsampled; alpha is
    /// [`Layout::I400`].
    pub fn layout(&self) -> Layout {
        self.format.layout
    }

    /// Samples use the full range of their bit depth, and not the limited
    /// range that starts at 16 in 8 bits.
    pub fn is_full_range(&self) -> bool {
        self.format.full_range
    }

    /// True for rows of alpha, whose only plane is [`Channel::Alpha`].
    pub fn is_alpha(&self) -> bool {
        self.format.channels == [Channel::Alpha]
    }

    /// The rows of one plane; `None` when there is none of that name.
    pub fn plane(&self, channel: Channel) -> Option<&PlaneRows<'a>> {
        self.planes.iter().find(|plane| plane.channel == channel)
    }

    /// The rows of every plane, luma first.
    pub fn planes(&self) -> &[PlaneRows<'a>] {
        &self.planes
    }
}

/// The rows of one plane of [`CodedRows`].
#[derive(Clone, Debug)]
pub struct PlaneRows<'a> {
    channel: Channel,
    width: usize,
    rows: Range<usize>,
    stride: usize,
    /// From the first sample of the first row to the last of the last one.
    samples: Samples<'a>,
}

impl<'a> PlaneRows<'a> {
    /// `samples` starts with the first of `rows`; what it holds past the last
    /// one is left out.
    fn new(
        channel: Channel,
        width: usize,
        rows: Range<usize>,
        samples: Samples<'a>,
        stride: usize,
    ) -> Result<Self, DecodeError> {
        let len = match rows.len() {
            0 => 0,
            count => stride * (count - 1) + width,
        };
        let samples = samples
            .get(0..len)
            .filter(|_| stride >= width)
            .ok_or(Av1Error::Planes)?;
        Ok(Self {
            channel,
            width,
            rows,
            stride,
            samples,
        })
    }

    /// Which plane these rows are of.
    pub fn channel(&self) -> Channel {
        self.channel
    }

    /// Samples in a row, which is the width of the plane.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Which rows of the plane these are. The next ones handed out start
    /// where these end, and the last ones end at the height of the plane.
    pub fn rows(&self) -> Range<usize> {
        self.rows.clone()
    }

    /// The distance between the starts of two rows in [`Self::samples`].
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The samples of all the rows, from the first of the first row to the
    /// last of the last one: [`Samples::U8`] for 8 bits, else
    /// [`Samples::U16`]. What lies between two rows means nothing.
    pub fn samples(&self) -> Samples<'a> {
        self.samples
    }

    /// Row `y` of the plane from left to right; `None` unless it is in
    /// [`Self::rows`].
    pub fn row(&self, y: usize) -> Option<Samples<'a>> {
        if !self.rows.contains(&y) {
            return None;
        }
        let start = (y - self.rows.start) * self.stride;
        self.samples.get(start..start + self.width)
    }
}

/// What ends a decode whose caller wants no more rows. Why is known where it
/// was asked, and this is not the reason.
pub(super) fn refused() -> DecodeError {
    Av1Error::NoPicture.into()
}

type Take<'t> = dyn FnMut(&CodedRows<'_>) -> Result<(), DecodeError> + 't;

/// Refuses a grid of tiles whose chroma does not make up one plane.
pub(super) fn check_grid(image: &Image<'_>, format: Format) -> Result<(), DecodeError> {
    let columns = image.columns.max(1) as usize;
    let tile = image.coded.first().ok_or(Av1Error::Planes)?;
    let tile_size = (tile.width as usize, tile.height as usize);
    format.check_grid(columns, image.cells.len().div_ceil(columns), tile_size)
}

/// Decodes `image` and hands its rows to `take` from the top down, each once,
/// until that fails.
pub(super) fn hand_out(
    image: &Image<'_>,
    header: &SequenceHeader,
    format: Format,
    threads: u16,
    take: &mut Take<'_>,
) -> Result<(), DecodeError> {
    check_grid(image, format)?;
    let picture = CodedRows {
        width: image.width,
        height: image.height,
        bit_depth: header.bit_depth,
        format,
        rows: 0..0,
        planes: Vec::new(),
    };
    if image.columns <= 1 {
        one_below_the_other(image, header, &picture, threads, take)
    } else {
        side_by_side(image, header, &picture, threads, take)
    }
}

/// Stills as wide as the picture: their rows are handed out as the decoder
/// finishes them.
fn one_below_the_other(
    image: &Image<'_>,
    header: &SequenceHeader,
    picture: &CodedRows<'_>,
    threads: u16,
    take: &mut Take<'_>,
) -> Result<(), DecodeError> {
    let mut top = 0;
    let mut streams = Streams::new(image, threads);
    for &cell in &image.cells {
        let still = image.coded.get(cell).ok_or(Av1Error::Planes)?;
        streams.decode(still, |rows| {
            check_planes(&Planes::of_rows(rows)?, rows.bit_depth(), header)?;
            let Range { start, end } = rows.rows();
            // The picture is cut from the grid.
            let end = (top + end).min(picture.height);
            let start = top + start;
            if start >= end {
                return Ok(());
            }
            picture.hand(start..end, take, |channel| plane_of(rows, channel))
        })?;
        top += still.height;
    }
    Ok(())
}

/// A grid with stills side by side. Those of a row are decoded in turns, so
/// that only the rows are held that not all of them have come to yet. Where
/// that would not pay they are decoded one after the other.
fn side_by_side(
    image: &Image<'_>,
    header: &SequenceHeader,
    picture: &CodedRows<'_>,
    threads: u16,
    take: &mut Take<'_>,
) -> Result<(), DecodeError> {
    let tile = image.coded.first().ok_or(Av1Error::Planes)?;
    let mut streams = Streams::new(image, threads);
    let threads = threads.clamp(1, 256).into();
    let mut top = 0;
    let mut free = Vec::new();
    let mut scratches = Vec::new();
    for shown in image.cells.chunks(image.columns as usize) {
        let mut bands = Bands {
            header,
            picture,
            tile_width: tile.width,
            height: tile.height.min(picture.height - top),
            next: 0,
            held: VecDeque::new(),
            free,
        };
        // One that is there twice is decoded once.
        let mut stills: Vec<Shown<'_, '_>> = Vec::new();
        for (column, &cell) in shown.iter().enumerate() {
            match stills.iter_mut().find(|still| still.cell == cell) {
                Some(still) => still.columns.push(column),
                None => stills.push(Shown {
                    cell,
                    still: image.coded.get(cell).ok_or(Av1Error::Planes)?,
                    columns: vec![column],
                }),
            }
        }
        // The data is not touched before it is known to be of use.
        let copied = stills.iter().map(|shown| shown.still.data.copy_len());
        let copied = copied.fold(0, usize::saturating_add);
        let data = if may_take_turns(tile, picture.format, picture.bit_depth, copied)? {
            let data = stills.iter().map(|shown| shown.still.data.joined());
            Some(data.collect::<Result<Vec<_>, _>>()?)
        } else {
            None
        };
        if let Some(data) = &data
            && let Some(decoders) = in_turns(&stills, data, threads)?
        {
            let turns = Turns::new(&stills, decoders, bands, scratches);
            (bands, scratches) = turns.run(top, threads, take)?;
        } else {
            drop(data);
            for shown in &stills {
                streams.decode(shown.still, |rows| bands.put(&shown.columns, rows))?;
            }
            while let Some((rows, band)) = bands.pop() {
                picture.hand(top + rows.start..top + rows.end, take, |channel| {
                    band_plane(&band, channel, header.bit_depth)
                })?;
                bands.free.push(band);
            }
        }
        top += bands.height;
        free = bands.free;
    }
    Ok(())
}

/// A still in a row of a grid, and the columns that show it.
struct Shown<'i, 'f> {
    cell: usize,
    still: &'i CodedImage<'f>,
    columns: Vec<usize>,
}

/// Decoders for `stills`, whose `data` is given, if they are to take turns.
fn in_turns<'d>(
    stills: &[Shown<'_, '_>],
    data: &'d [Cow<'_, [u8]>],
    threads: usize,
) -> Result<Option<Vec<RowDecoder<'d>>>, DecodeError> {
    for (Shown { still, .. }, data) in stills.iter().zip(data) {
        let frame = FrameMemory::new(data, &settings_for(still, 1)?).map_err(av1_failed)?;
        if !takes_turns(&frame, stills.len(), threads) {
            return Ok(None);
        }
    }
    let decoders = (stills.iter().zip(data)).map(|(Shown { still, .. }, data)| {
        RowDecoder::new(data, &settings_for(still, 1)?).map_err(av1_failed)
    });
    decoders.collect::<Result<_, _>>().map(Some)
}

/// Whether stills like `still` side by side, whose data takes `copied` bytes of
/// copies together, may be decoded in turns. This is settled from sizes alone,
/// before any of the data is copied.
pub(super) fn may_take_turns(
    still: &CodedImage<'_>,
    format: Format,
    bit_depth: u8,
    copied: usize,
) -> Result<bool, DecodeError> {
    Ok(copied <= MOST_COPIED && turns_pay(still, format, bit_depth)?)
}

/// Whether stills like `still` side by side take less memory in turns than one
/// after the other.
fn turns_pay(still: &CodedImage<'_>, format: Format, bit_depth: u8) -> Result<bool, DecodeError> {
    /// What a decoder holds besides its rows, and a good deal more.
    const DECODER: usize = 128 << 10;
    /// Rows that are held of each still: the decoder's own, and those that
    /// wait for the other stills.
    const ROWS: u32 = 256;

    let sample = if bit_depth == 8 { 1 } else { 2 };
    let mut saved = 0;
    for &channel in format.channels {
        let rows = still.height.saturating_sub(ROWS);
        let (width, height) = (format.layout)
            .plane_size(channel, still.width, rows)
            .ok_or(Av1Error::Planes)?;
        saved += width as usize * height as usize * sample;
    }
    Ok(saved >= DECODER)
}

/// Whether one of `stills` side by side can take turns with the others. More
/// threads may find work in the tiles of one still.
pub(super) fn takes_turns(frame: &FrameMemory, stills: usize, threads: usize) -> bool {
    (threads == 1 || stills > 1) && frame.gives_parts() && stills >= threads.min(frame.n_tiles())
}

/// The stills of a row of a grid that are decoded in turns, a superblock row
/// at a time, by one thread or by several.
pub(super) struct Turns<'t, 'd> {
    stills: &'t [Shown<'t, 't>],
    header: &'t SequenceHeader,
    picture: &'t CodedRows<'t>,
    height: u32,
    state: Mutex<TurnsState<'t, 'd>>,
    changed: Condvar,
}

struct TurnsState<'t, 'd> {
    /// For each still.
    progress: Vec<Progress<'d>>,
    bands: Bands<'t>,
    /// Those that no thread uses. They are kept for the next row of the grid.
    scratches: Vec<Scratch>,
    /// Why nothing more is to be done.
    failed: Option<DecodeError>,
}

struct Progress<'d> {
    /// `None` while a thread uses it, and when it is finished.
    decoder: Option<RowDecoder<'d>>,
    finished: bool,
    /// How many rows it has given.
    rows: u32,
}

/// Lets the other threads end when one panics.
struct StopOnPanic<'a, 't, 'd>(&'a Turns<'t, 'd>);

impl Drop for StopOnPanic<'_, '_, '_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.lock().failed = Some(Av1Error::Bitstream.into());
            self.0.changed.notify_all();
        }
    }
}

impl<'t, 'd> Turns<'t, 'd> {
    /// How far a still may be ahead of the rows that were handed out, so that
    /// threads need not wait for the slowest one at each band.
    pub(super) const AHEAD: u32 = 64;

    fn new(
        stills: &'t [Shown<'t, 't>],
        decoders: Vec<RowDecoder<'d>>,
        bands: Bands<'t>,
        scratches: Vec<Scratch>,
    ) -> Self {
        let progress = decoders.into_iter().map(|decoder| Progress {
            decoder: Some(decoder),
            finished: false,
            rows: 0,
        });
        Self {
            stills,
            header: bands.header,
            picture: bands.picture,
            height: bands.height,
            state: Mutex::new(TurnsState {
                progress: progress.collect(),
                bands,
                scratches,
                failed: None,
            }),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, TurnsState<'t, 'd>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Decodes all of it and hands out the rows, the first of which is row
    /// `top` of the picture.
    fn run(
        self,
        top: u32,
        threads: usize,
        take: &mut Take<'_>,
    ) -> Result<(Bands<'t>, Vec<Scratch>), DecodeError> {
        thread::scope(|scope| {
            for _ in 1..threads.min(self.stills.len() + 1) {
                // Without the thread to help, the others do all of it.
                let worker = thread::Builder::new().spawn_scoped(scope, || self.work(None));
                if worker.is_err() {
                    break;
                }
            }
            self.work(Some((top, take)));
        });
        let state = self.state.into_inner();
        let state = state.unwrap_or_else(PoisonError::into_inner);
        match state.failed {
            Some(error) => Err(error),
            None => Ok((state.bands, state.scratches)),
        }
    }

    /// Takes what there is to do until nothing is left. Only the thread that
    /// has `take` hands rows out.
    fn work(&self, mut take: Option<(u32, &mut Take<'_>)>) {
        let _stop = StopOnPanic(self);
        let mut state = self.lock();
        let mut scratch = state.scratches.pop();
        while state.failed.is_none() {
            if let Some((top, take)) = &mut take
                && state.is_band_ready()
                && let Some((rows, band)) = state.bands.pop()
            {
                self.changed.notify_all();
                drop(state);
                let handed = (self.picture).hand(*top + rows.start..*top + rows.end, take, |of| {
                    band_plane(&band, of, self.header.bit_depth)
                });
                state = self.lock();
                state.bands.free.push(band);
                if let Err(error) = handed {
                    state.failed = Some(error);
                    self.changed.notify_all();
                }
                continue;
            }
            let limit = state.bands.next + Self::AHEAD;
            // What is below the picture is decoded too, to find what is wrong.
            let next = (state.progress.iter().enumerate())
                .filter(|(_, it)| it.decoder.is_some())
                .filter(|(_, it)| it.rows < limit || it.rows >= self.height)
                .min_by_key(|(_, it)| it.rows)
                .map(|(index, _)| index);
            if let Some(index) = next
                && let Some(mut decoder) = state.progress[index].decoder.take()
            {
                drop(state);
                let more = self.step(index, &mut decoder, &mut scratch);
                state = self.lock();
                match more {
                    Ok(true) => state.progress[index].decoder = Some(decoder),
                    Ok(false) => state.progress[index].finished = true,
                    Err(error) => {
                        state.failed.get_or_insert(error);
                    }
                }
                self.changed.notify_all();
                continue;
            }
            if state.progress.iter().all(|it| it.finished) {
                state.scratches.extend(scratch);
                return;
            }
            state = (self.changed.wait(state)).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Decodes the next superblock row of a still. Returns whether it has more.
    fn step(
        &self,
        index: usize,
        decoder: &mut RowDecoder<'d>,
        scratch: &mut Option<Scratch>,
    ) -> Result<bool, DecodeError> {
        let scratch = match scratch {
            Some(scratch) => scratch,
            None => scratch.insert(Scratch::new().map_err(av1_failed)?),
        };
        let shown = &self.stills[index];
        let mut give = |rows: &Rows<'_>| {
            let mut state = self.lock();
            let TurnsState {
                progress, bands, ..
            } = &mut *state;
            bands.put(&shown.columns, rows)?;
            progress[index].rows = rows.rows().end;
            Ok(())
        };
        rows_of(shown.still, &mut give, |sink| decoder.step(scratch, sink))
    }
}

impl TurnsState<'_, '_> {
    /// Whether all stills have given the rows of the next band.
    fn is_band_ready(&self) -> bool {
        let Range { end, .. } = self.bands.next_rows();
        self.progress.iter().all(|it| it.finished || it.rows >= end)
    }
}

/// The rows of a row of tiles that are not handed out yet, put together to
/// rows of the picture, [`HANDED_ROWS`] at a time.
struct Bands<'p> {
    header: &'p SequenceHeader,
    picture: &'p CodedRows<'p>,
    tile_width: u32,
    /// How many of the rows are in the picture, which is cut from the grid.
    height: u32,
    /// The first row that is not handed out, where the first band starts.
    next: u32,
    held: VecDeque<Band>,
    /// Bands to use again.
    free: Vec<Band>,
}

/// A strip for each plane.
type Band = Vec<Strip>;

impl Bands<'_> {
    fn next_rows(&self) -> Range<u32> {
        self.next..self.height.min(self.next + HANDED_ROWS)
    }

    /// The next band and its rows, if there is one.
    fn pop(&mut self) -> Option<(Range<u32>, Band)> {
        let rows = self.next_rows();
        let band = self.held.pop_front()?;
        self.next = rows.end;
        Some((rows, band))
    }

    /// Copies `rows` of a tile to where it is in the `columns` of the grid.
    fn put(&mut self, columns: &[usize], rows: &Rows<'_>) -> Result<(), DecodeError> {
        check_planes(&Planes::of_rows(rows)?, rows.bit_depth(), self.header)?;
        let format = self.picture.format;
        let first = rows.rows().start;
        let end = rows.rows().end.min(self.height);
        let mut start = first;
        while start < end {
            let ahead = start.checked_sub(self.next).ok_or(Av1Error::Planes)?;
            let index = (ahead / HANDED_ROWS) as usize;
            while self.held.len() <= index {
                let band = match self.free.pop() {
                    Some(band) => band,
                    None => self.band()?,
                };
                self.held.push_back(band);
            }
            let top = self.next + index as u32 * HANDED_ROWS;
            let stop = end.min(top + HANDED_ROWS);
            for strip in &mut self.held[index] {
                let (from, stride) = plane_of(rows, strip.channel)?;
                let above = format.plane_rows(strip.channel, 0..start - first)?.len();
                let from = from.get(above * stride..from.len());
                let from = (from.ok_or(Av1Error::Planes)?, stride);
                let range = format.plane_rows(strip.channel, start - top..stop - top)?;
                for &column in columns {
                    strip.put(column, range.clone(), from)?;
                }
            }
            start = stop;
        }
        Ok(())
    }

    fn band(&self) -> Result<Band, DecodeError> {
        let rows = 0..HANDED_ROWS.min(self.height);
        let strips = self.picture.format.channels.iter().map(|&channel| {
            let mut strip = Strip::new(self.picture, channel, self.tile_width)?;
            strip.make_room(self.header.bit_depth, rows.clone(), self.picture.format)?;
            Ok(strip)
        });
        strips.collect()
    }
}

/// A plane of `band`, and the distance between two rows.
fn band_plane(
    band: &[Strip],
    channel: Channel,
    bit_depth: u8,
) -> Result<(Samples<'_>, usize), DecodeError> {
    let strip = band.iter().find(|strip| strip.channel == channel);
    let strip = strip.ok_or(Av1Error::Planes)?;
    Ok((strip.samples(bit_depth), strip.width))
}

/// The samples of a plane in `rows`, and the distance between two rows.
fn plane_of<'a>(rows: &'a Rows<'_>, channel: Channel) -> Result<(Samples<'a>, usize), DecodeError> {
    let component = match channel {
        Channel::Luma | Channel::Alpha => PlanarImageComponent::Y,
        Channel::Cb => PlanarImageComponent::U,
        Channel::Cr => PlanarImageComponent::V,
    };
    let stride = rows.stride(component) as usize;
    sample_slice(rows.plane(component), stride, rows.bit_depth())
}

impl CodedRows<'_> {
    /// Hands `rows` of this picture to `take`. `plane` gives the samples of a
    /// plane, starting with the first of its rows, and their stride.
    fn hand<'a>(
        &self,
        rows: Range<u32>,
        take: &mut Take<'_>,
        plane: impl Fn(Channel) -> Result<(Samples<'a>, usize), DecodeError>,
    ) -> Result<(), DecodeError> {
        let planes = self.format.channels.iter().map(|&channel| {
            let (width, _) = (self.format.layout)
                .plane_size(channel, self.width, self.height)
                .ok_or(Av1Error::Planes)?;
            let (samples, stride) = plane(channel)?;
            let rows = self.format.plane_rows(channel, rows.clone())?;
            PlaneRows::new(channel, width as usize, rows, samples, stride)
        });
        let given = CodedRows {
            planes: planes.collect::<Result<_, DecodeError>>()?,
            rows,
            ..*self
        };
        take(&given)
    }
}

/// One plane of a row of tiles, put together and as wide as the picture. Only
/// one of the two buffers is used.
struct Strip {
    channel: Channel,
    width: usize,
    tile_width: usize,
    bytes: Vec<u8>,
    words: Vec<u16>,
}

impl Strip {
    fn new(
        picture: &CodedRows<'_>,
        channel: Channel,
        tile_width: u32,
    ) -> Result<Self, DecodeError> {
        let width = |of| picture.format.layout.plane_size(channel, of, 1);
        let (width, _) = width(picture.width).ok_or(Av1Error::Planes)?;
        let (across, _) = (picture.format.layout.shifts(channel)).ok_or(Av1Error::Planes)?;
        Ok(Self {
            channel,
            width: width as usize,
            tile_width: tile_width.div_ceil(1 << across) as usize,
            bytes: Vec::new(),
            words: Vec::new(),
        })
    }

    /// Makes it as high as `rows` of luma are. They are rows of the picture,
    /// whose size was held to the caller's limit.
    fn make_room(
        &mut self,
        bit_depth: u8,
        rows: Range<u32>,
        format: Format,
    ) -> Result<(), DecodeError> {
        let len = self.width * format.plane_rows(self.channel, rows)?.len();
        if bit_depth == 8 {
            self.bytes.resize(len, 0);
        } else {
            self.words.resize(len, 0);
        }
        Ok(())
    }

    /// Copies `rows` of the tile in `column`, the first of which is where
    /// `from` starts.
    fn put(
        &mut self,
        column: usize,
        rows: Range<usize>,
        (from, stride): (Samples<'_>, usize),
    ) -> Result<(), DecodeError> {
        fn copy<T: Copy>(to: &mut [T], from: &[T]) -> Option<()> {
            (to.len() == from.len()).then(|| to.copy_from_slice(from))
        }
        let left = column * self.tile_width;
        // The picture is cut from the grid.
        let Some(len) = self.width.checked_sub(left) else {
            return Ok(());
        };
        let len = len.min(self.tile_width);
        for (index, y) in rows.enumerate() {
            let samples = from.get(index * stride..index * stride + len);
            let place = y * self.width + left..y * self.width + left + len;
            match samples {
                Some(Samples::U8(from)) => self.bytes.get_mut(place).and_then(|to| copy(to, from)),
                Some(Samples::U16(from)) => self.words.get_mut(place).and_then(|to| copy(to, from)),
                None => None,
            }
            .ok_or(Av1Error::Planes)?;
        }
        Ok(())
    }

    fn samples(&self, bit_depth: u8) -> Samples<'_> {
        if bit_depth == 8 {
            Samples::U8(&self.bytes)
        } else {
            Samples::U16(&self.words)
        }
    }
}
