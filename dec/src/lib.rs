#![allow(clippy::derivable_impls, clippy::erasing_op, clippy::ptr_eq)]
#![expect(
    clippy::arc_with_non_send_sync,
    clippy::borrow_deref_ref,
    clippy::borrowed_box,
    clippy::cast_abs_to_unsigned,
    clippy::clone_on_copy,
    clippy::collapsible_else_if,
    clippy::collapsible_if,
    clippy::doc_overindented_list_items,
    clippy::duplicate_underscore_argument,
    clippy::explicit_auto_deref,
    clippy::identity_op,
    clippy::int_plus_one,
    clippy::into_iter_on_ref,
    clippy::large_const_arrays,
    clippy::large_enum_variant,
    clippy::len_without_is_empty,
    clippy::len_zero,
    clippy::let_and_return,
    clippy::let_underscore_lock,
    clippy::manual_div_ceil,
    clippy::manual_range_contains,
    clippy::manual_saturating_arithmetic,
    clippy::module_inception,
    clippy::misrefactored_assign_op,
    clippy::needless_borrow,
    clippy::needless_late_init,
    clippy::needless_lifetimes,
    clippy::needless_option_as_deref,
    clippy::needless_range_loop,
    clippy::needless_return,
    clippy::neg_multiply,
    clippy::nonminimal_bool,
    clippy::option_map_unit_fn,
    clippy::partialeq_to_none,
    clippy::precedence,
    clippy::redundant_closure,
    clippy::redundant_pattern_matching,
    clippy::redundant_static_lifetimes,
    clippy::search_is_some,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::unit_arg,
    clippy::uninlined_format_args,
    clippy::unnecessary_cast,
    clippy::unnecessary_fallible_conversions,
    clippy::unnecessary_map_on_constructor,
    clippy::unnecessary_mut_passed,
    clippy::unnecessary_lazy_evaluations,
    clippy::unneeded_wildcard_pattern,
    clippy::upper_case_acronyms,
    clippy::useless_conversion,
    clippy::zero_prefixed_literal
)]
#![deny(
    unsafe_op_in_unsafe_fn,
    clippy::missing_safety_doc,
    clippy::undocumented_unsafe_blocks
)]

#[cfg(not(any(feature = "bitdepth_8", feature = "bitdepth_16")))]
compile_error!("No bitdepths enabled. Enable one or more of the following features: `bitdepth_8`, `bitdepth_16`");

mod align;
#[cfg(debug_assertions)]
mod asm_borrows;
mod attributes;
mod bitdepth;
mod cdef;
mod cdef_apply;
mod cdf;
mod const_fn;
mod cpu;
mod ctx;
mod cursor;
mod data;
mod decode;
mod dequant_tables;
mod disjoint_mut;
mod enum_map;
mod env;
mod error;
mod fallible;
mod ffi_safe;
mod fg_apply;
mod filmgrain;
mod getbits;
mod headers;
mod in_range;
mod internal;
mod intops;
mod intra_edge;
mod ipred;
mod ipred_prepare;
mod itx;
mod itx_1d;
mod levels;
mod lf_apply;
mod lf_mask;
mod loopfilter;
mod looprestoration;
mod lr_apply;
mod mc;
mod memory;
mod msac;
mod obu;
mod pal;
mod pic_or_buf;
mod picture;
mod pixels;
mod qm;
mod recon;
mod refmvs;
mod relaxed_atomic;
mod rust_api;
mod scan;
mod settings;
mod strided;
mod tables;
#[cfg(all(feature = "asm", target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
mod with_offset;
mod wrap_fn_ptr;

pub use memory::FrameMemory;
pub use rust_api::*;

#[cfg(feature = "bitdepth_16")]
use crate::bitdepth::BitDepth16;
#[cfg(feature = "bitdepth_8")]
use crate::bitdepth::BitDepth8;
use crate::cpu::rav1d_num_logical_processors;
use crate::data::Data;
use crate::decode::{FrameSteps, HeldRows};
pub use crate::error::{Rav1dError, Rav1dResult};
use crate::fg_apply::GrainRows;
use crate::filmgrain::Rav1dFilmGrainDSPContext;
use crate::headers::Rav1dFilmGrainData;
use crate::internal::{
    Rav1dBitDepthDSPContext, Rav1dContext, Rav1dDSPContext, Rav1dFrameData, Rav1dState,
    Rav1dTaskContext,
};
use crate::intops::clip;
use crate::obu::rav1d_parse_obus;
use crate::picture::Rav1dPicture;
use crate::settings::{Rav1dSettings, RAV1D_MAX_THREADS};

#[cold]
fn get_num_threads(s: &Rav1dSettings) -> u16 {
    if s.n_threads.get() != 0 {
        s.n_threads.get() // TODO propagate `InRange`
    } else {
        clip(
            rav1d_num_logical_processors().get(),
            1,
            const { RAV1D_MAX_THREADS as u16 },
        )
    }
}

#[cold]
pub(crate) fn rav1d_open(s: &Rav1dSettings) -> Rav1dContext {
    Rav1dContext {
        dsp: Rav1dDSPContext::get(),
        n_threads: get_num_threads(s),
        apply_grain: s.apply_grain,
        frame_size_limit: s.frame_size_limit,
    }
}

impl Rav1dFilmGrainData {
    pub(crate) fn has_grain(&self) -> bool {
        self.num_y_points != 0
            || self.num_uv_points[0] != 0
            || self.num_uv_points[1] != 0
            || self.clip_to_restricted_range && self.chroma_scaling_from_luma
    }
}

impl Rav1dPicture {
    fn has_grain(&self) -> bool {
        self.frame_hdr.as_ref().unwrap().film_grain.has_grain()
    }
}

fn output_image(c: &Rav1dContext, r#in: Rav1dPicture) -> Rav1dResult<Rav1dPicture> {
    if !c.apply_grain || !r#in.has_grain() {
        return Ok(r#in);
    }
    rav1d_apply_grain(&r#in)
}

fn gen_picture(
    c: &Rav1dContext,
    state: &mut Rav1dState,
    mut sink: Option<&mut RowSink<'_>>,
) -> Rav1dResult {
    if state.out.is_some() {
        return Ok(());
    }
    let Some(mut r#in) = state.in_0.take() else {
        return Ok(());
    };
    while !r#in.is_empty() {
        let len = rav1d_parse_obus(c, state, &r#in, sink.as_deref_mut());
        if let Ok(len) = len {
            r#in = r#in.split_at(len).1;
        }
        if state.frame.is_some() || state.headers.is_some() {
            break;
        }
        if state.out.is_some() {
            // Restore into `state` when there's still data left.
            if !r#in.is_empty() {
                state.in_0 = Some(r#in);
            }
            break;
        }
        len?;
    }
    Ok(())
}

/// Takes `in_0` unless this returns an error.
pub(crate) fn rav1d_send_data<'a>(
    c: &Rav1dContext,
    state: &mut Rav1dState<'a>,
    in_0: &mut Option<Data<'a>>,
) -> Rav1dResult {
    if let Some(data) = in_0 {
        if data.is_empty() {
            return Err(Rav1dError::InvalidArgument);
        }
    }
    if state.in_0.is_some() {
        return Err(Rav1dError::TryAgain);
    }
    state.in_0 = in_0.clone();
    let res = gen_picture(c, state, None);
    if res.is_ok() {
        *in_0 = None;
    }
    res
}

pub(crate) fn rav1d_get_picture(
    c: &Rav1dContext,
    state: &mut Rav1dState,
) -> Rav1dResult<Rav1dPicture> {
    gen_picture(c, state, None)?;
    let out = state.out.take().ok_or(Rav1dError::TryAgain)?;
    output_image(c, out)
}

/// The first picture of `data`.
pub(crate) fn rav1d_decode_picture(c: &Rav1dContext, data: Data) -> Rav1dResult<Rav1dPicture> {
    let mut state = Rav1dState::default();
    rav1d_send_data(c, &mut state, &mut Some(data))?;
    rav1d_get_picture(c, &mut state)
}

/// Gives the rows of the first picture of `data` to `sink`, from the top down.
pub(crate) fn rav1d_decode_rows(
    c: &Rav1dContext,
    data: Data,
    sink: &mut RowSink<'_>,
) -> Rav1dResult {
    if data.is_empty() {
        return Err(Rav1dError::InvalidArgument);
    }
    let mut state = Rav1dState {
        in_0: Some(data),
        ..Default::default()
    };
    with_grain(c, &mut None, sink, |sink| {
        gen_picture(c, &mut state, Some(sink))?;
        let out = state.out.take().ok_or(Rav1dError::TryAgain)?;
        if !state.rows_given && !sink(&Rows::new(&out, 0..out.p.h, 0)) {
            return Err(Rav1dError::Stopped);
        }
        Ok(())
    })
}

/// Has `decode` give its rows to a sink that puts film grain on them if they have any,
/// and then gives them to `sink`. `grain` is kept from one call to the next for a picture.
fn with_grain<T>(
    c: &Rav1dContext,
    grain: &mut Option<Box<Grain>>,
    sink: &mut RowSink<'_>,
    decode: impl FnOnce(&mut RowSink<'_>) -> Rav1dResult<T>,
) -> Rav1dResult<T> {
    let mut failed = None;
    let result = decode(&mut |rows: &Rows<'_>| {
        if !c.apply_grain || !rows.picture.has_grain() {
            return sink(rows);
        }
        give_with_grain(grain, rows, sink).unwrap_or_else(|err| {
            failed = Some(err);
            false
        })
    });
    failed.map_or(result, Err)
}

/// See [`RowDecoder`].
pub(crate) struct Rav1dRowDecoder<'a> {
    c: Rav1dContext,
    frame: FrameSteps<'a>,
    grain: Option<Box<Grain>>,
}

impl<'a> Rav1dRowDecoder<'a> {
    pub fn new(s: &Rav1dSettings, data: Data<'a>) -> Rav1dResult<Self> {
        if data.is_empty() {
            return Err(Rav1dError::InvalidArgument);
        }
        let c = Rav1dContext {
            n_threads: 1,
            ..rav1d_open(s)
        };
        let mut state = Rav1dState {
            in_0: Some(data),
            stop_at_frame: true,
            ..Default::default()
        };
        gen_picture(&c, &mut state, None)?;
        let frame = state.frame.ok_or(Rav1dError::TryAgain)?;
        let grain = None;
        Ok(Self { c, frame, grain })
    }

    pub fn frame(&self) -> &Rav1dFrameData<'a> {
        self.frame.frame()
    }

    pub fn step(
        &mut self,
        t: &mut Rav1dTaskContext,
        held: &mut HeldRows,
        sink: &mut RowSink<'_>,
    ) -> Rav1dResult<bool> {
        let Self { c, frame, grain } = self;
        with_grain(c, grain, sink, |sink| {
            let more = frame.step_with(c, t, held, sink)?;
            let f = frame.frame();
            if !more && !f.gives_rows && !sink(&Rows::new(&f.sr_cur, 0..f.sr_cur.p.h, 0)) {
                return Err(Rav1dError::Stopped);
            }
            Ok(more)
        })
    }
}

pub(crate) enum Grain {
    #[cfg(feature = "bitdepth_8")]
    Bpc8(GrainRows<BitDepth8>),
    #[cfg(feature = "bitdepth_16")]
    Bpc16(GrainRows<BitDepth16>),
}

impl Grain {
    /// Not inlined, for the grain is made on the stack, and few pictures have any.
    #[inline(never)]
    fn new(fg: &Rav1dFilmGrainDSPContext, picture: &Rav1dPicture) -> Rav1dResult<Box<Self>> {
        Ok(Box::new(match picture.p.bpc {
            #[cfg(feature = "bitdepth_8")]
            8 => Self::Bpc8(GrainRows::new(fg, picture)?),
            #[cfg(feature = "bitdepth_16")]
            10 | 12 => Self::Bpc16(GrainRows::new(fg, picture)?),
            _ => return Err(Rav1dError::UnsupportedBitstream),
        }))
    }
}

/// Gives `rows` to `sink` with their film grain, for which `grain` is kept from one call to
/// the next. Returns whether to go on.
fn give_with_grain(
    grain: &mut Option<Box<Grain>>,
    rows: &Rows<'_>,
    sink: &mut RowSink<'_>,
) -> Rav1dResult<bool> {
    let picture = rows.picture;
    let dsp = Rav1dBitDepthDSPContext::get(picture.p.bpc);
    let fg = &dsp.ok_or(Rav1dError::UnsupportedBitstream)?.fg;
    let grain = match grain {
        Some(grain) => grain,
        None => grain.insert(Grain::new(fg, picture)?),
    };
    Ok(match &mut **grain {
        #[cfg(feature = "bitdepth_8")]
        Grain::Bpc8(grain) => grain.give(fg, rows, sink),
        #[cfg(feature = "bitdepth_16")]
        Grain::Bpc16(grain) => grain.give(fg, rows, sink),
    })
}

/// Returns a copy of `in_0` with the film grain its header asks for.
fn rav1d_apply_grain(in_0: &Rav1dPicture) -> Rav1dResult<Rav1dPicture> {
    let out = in_0.new_like(in_0.p.w)?;
    let bpc = out.p.bpc;
    let dsp = Rav1dBitDepthDSPContext::get(bpc).ok_or(Rav1dError::UnsupportedBitstream)?;
    let fg = &dsp.fg;
    match bpc {
        #[cfg(feature = "bitdepth_8")]
        8 => fg_apply::rav1d_apply_grain::<BitDepth8>(fg, &out, in_0),
        #[cfg(feature = "bitdepth_16")]
        10 | 12 => fg_apply::rav1d_apply_grain::<BitDepth16>(fg, &out, in_0),
        _ => {}
    }
    Ok(out)
}

/// Forgets the stream, but not the tiles of a frame that is not complete.
pub(crate) fn rav1d_flush(state: &mut Rav1dState) {
    state.seq_hdr = None;
    state.frame_hdr = None;
    state.content_light = None;
    state.mastering_display = None;
    state.in_0 = None;
    state.out = None;
}

/// Whether this build dispatches to assembly kernels on this processor.
///
/// False when the crate was built without its `asm` feature, or when the
/// processor has none of the instruction sets the kernels need.
pub fn uses_assembly() -> bool {
    !cpu::CpuFlags::run_time_detect().is_empty()
}
