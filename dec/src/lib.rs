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
mod with_offset;
mod wrap_fn_ptr;

use std::mem;

pub use rust_api::*;

#[cfg(feature = "bitdepth_16")]
use crate::bitdepth::BitDepth16;
#[cfg(feature = "bitdepth_8")]
use crate::bitdepth::BitDepth8;
use crate::cpu::rav1d_num_logical_processors;
use crate::data::Data;
pub use crate::error::{Rav1dError, Rav1dResult};
use crate::headers::Rav1dFilmGrainData;
use crate::internal::{Rav1dBitDepthDSPContext, Rav1dContext, Rav1dDSPContext, Rav1dState};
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
    // On 32-bit systems, extremely large frame sizes can cause overflows in
    // `rav1d_decode_frame` alloc size calculations. Prevent that from occuring
    // by enforcing a maximum frame size limit, chosen to roughly correspond to
    // the largest size possible to decode without exhausting virtual memory.
    let frame_size_limit =
        if mem::size_of::<usize>() < 8 && s.frame_size_limit.wrapping_sub(1) >= 8192 * 8192 {
            8192 * 8192
        } else {
            s.frame_size_limit
        };

    Rav1dContext {
        dsp: Rav1dDSPContext::get(),
        n_threads: get_num_threads(s),
        apply_grain: s.apply_grain,
        operating_point: s.operating_point.get(), // TODO propagate `InRange`
        all_layers: s.all_layers,
        frame_size_limit,
        strict_std_compliance: s.strict_std_compliance,
        inloop_filters: s.inloop_filters,
    }
}

impl Rav1dFilmGrainData {
    fn has_grain(&self) -> bool {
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

fn output_image(c: &Rav1dContext, state: &mut Rav1dState, out: &mut Rav1dPicture) -> Rav1dResult {
    let mut res = Ok(());

    let use_cache = !c.all_layers && state.max_spatial_id != 0;
    let r#in = if !use_cache {
        &mut state.out
    } else {
        &mut state.cache
    };
    if !c.apply_grain || !r#in.p.has_grain() {
        *out = mem::take(&mut r#in.p);
    } else {
        res = rav1d_apply_grain(out, &r#in.p);
    }
    let _ = mem::take(r#in);

    if use_cache && state.out.p.data.is_some() {
        state.cache = mem::take(&mut state.out);
    }
    res
}

fn output_picture_ready(c: &Rav1dContext, state: &mut Rav1dState, drain: bool) -> bool {
    if !c.all_layers && state.max_spatial_id != 0 {
        if state.out.p.data.is_some() && state.cache.p.data.is_some() {
            if state.max_spatial_id == state.cache.p.frame_hdr.as_ref().unwrap().spatial_id
                || state.out.new_temporal_unit
            {
                return true;
            }
            state.cache = mem::take(&mut state.out);
            return false;
        } else {
            if state.cache.p.data.is_some() && drain {
                return true;
            } else {
                if state.out.p.data.is_some() {
                    state.cache = mem::take(&mut state.out);
                    return false;
                }
            }
        }
    }
    state.out.p.data.is_some()
}

fn gen_picture(c: &Rav1dContext, state: &mut Rav1dState) -> Rav1dResult {
    if output_picture_ready(c, state, false) {
        return Ok(());
    }
    let Some(mut r#in) = state.in_0.take() else {
        return Ok(());
    };
    while !r#in.is_empty() {
        let len = rav1d_parse_obus(c, state, &r#in);
        if let Ok(len) = len {
            r#in = r#in.split_at(len).1;
        }
        // Note that [`output_picture_ready`] doesn't read [`Rav1dState::in_0`].
        if output_picture_ready(c, state, false) {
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
pub(crate) fn rav1d_send_data(
    c: &Rav1dContext,
    state: &mut Rav1dState,
    in_0: &mut Option<Data>,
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
    let res = gen_picture(c, state);
    if res.is_ok() {
        *in_0 = None;
    }
    res
}

pub(crate) fn rav1d_get_picture(
    c: &Rav1dContext,
    state: &mut Rav1dState,
    out: &mut Rav1dPicture,
) -> Rav1dResult {
    gen_picture(c, state)?;
    if !output_picture_ready(c, state, true) {
        return Err(Rav1dError::TryAgain);
    }
    output_image(c, state, out)
}

/// Writes `in_0` with the film grain its header asks for to `out`.
fn rav1d_apply_grain(out: &mut Rav1dPicture, in_0: &Rav1dPicture) -> Rav1dResult {
    *out = in_0.new_like(in_0.p.w)?;
    let bpc = out.p.bpc;
    let dsp = Rav1dBitDepthDSPContext::get(bpc).ok_or(Rav1dError::UnsupportedBitstream)?;
    let fg = &dsp.fg;
    match bpc {
        #[cfg(feature = "bitdepth_8")]
        8 => fg_apply::rav1d_apply_grain::<BitDepth8>(fg, out, in_0),
        #[cfg(feature = "bitdepth_16")]
        10 | 12 => fg_apply::rav1d_apply_grain::<BitDepth16>(fg, out, in_0),
        _ => {}
    }
    Ok(())
}

/// Forgets the stream, but not the tiles of a frame that is not complete.
pub(crate) fn rav1d_flush(state: &mut Rav1dState) {
    state.seq_hdr = None;
    state.frame_hdr = None;
    state.content_light = None;
    state.mastering_display = None;
    state.in_0 = None;
    state.out = Default::default();
    state.cache = Default::default();
}

/// Whether this build dispatches to assembly kernels on this processor.
///
/// False when the crate was built without its `asm` feature, or when the
/// processor has none of the instruction sets the kernels need.
pub fn uses_assembly() -> bool {
    !cpu::CpuFlags::run_time_detect().is_empty()
}
