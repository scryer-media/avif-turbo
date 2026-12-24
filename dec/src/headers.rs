use std::ffi::{c_int, c_uint};
use std::fmt;
use std::fmt::{Debug, Display, Formatter};
use std::ops::{BitAnd, Sub};

use av_data::pixel;
use strum::{EnumCount, FromRepr};

use crate::enum_map::EnumKey;
use crate::error::Rav1dError;
use crate::levels::SegmentId;

pub(crate) const RAV1D_MAX_CDEF_STRENGTHS: usize = 8;
pub(crate) const RAV1D_MAX_OPERATING_POINTS: usize = 32;
pub(crate) const RAV1D_MAX_TILE_COLS: usize = 64;
pub(crate) const RAV1D_MAX_TILE_ROWS: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, FromRepr)]
pub enum Rav1dObuType {
    SeqHdr = 1,
    Td = 2,
    FrameHdr = 3,
    TileGrp = 4,
    Metadata = 5,
    Frame = 6,
    RedundantFrameHdr = 7,
    Padding = 15,
}

#[derive(Clone, Copy, PartialEq, Eq, FromRepr, EnumCount, Default)]
pub enum Rav1dTxfmMode {
    #[default] // Not really a real default.
    Only4x4 = 0,
    Largest = 1,
    Switchable = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, FromRepr)]
pub enum Rav1dAdaptiveBoolean {
    Off = 0,
    On = 1,
    Adaptive = 2,
}

impl From<bool> for Rav1dAdaptiveBoolean {
    fn from(value: bool) -> Self {
        match value {
            true => Self::On,
            false => Self::Off,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, FromRepr)]
pub enum SgrIdx {
    I0 = 0,
    I1 = 1,
    I2 = 2,
    I3 = 3,
    I4 = 4,
    I5 = 5,
    I6 = 6,
    I7 = 7,
    I8 = 8,
    I9 = 9,
    I10 = 10,
    I11 = 11,
    I12 = 12,
    I13 = 13,
    I14 = 14,
    I15 = 15,
}

impl Display for SgrIdx {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}", *self as u8)
    }
}

impl Debug for SgrIdx {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}", self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rav1dRestorationType {
    #[default]
    None,
    Switchable,
    Wiener,
    SgrProj(SgrIdx),
}

impl Rav1dRestorationType {
    pub const fn from_repr(repr: usize) -> Option<Self> {
        Some(match repr {
            0 => Self::None,
            1 => Self::Switchable,
            2 => Self::Wiener,
            3 => Self::SgrProj(SgrIdx::I0),
            _ => return None,
        })
    }
}

// TODO(kkysen) Eventually the [`impl Default`] might not be needed.
/// Pixel layout of a frame.
#[derive(Clone, Copy, PartialEq, Eq, EnumCount, FromRepr, Default, Debug)]
pub enum Rav1dPixelLayout {
    /// Monochrome.
    #[default]
    I400 = 0,
    /// 4:2:0 planar.
    I420 = 1,
    /// 4:2:2 planar.
    I422 = 2,
    /// 4:4:4 planar.
    I444 = 3,
}

impl Sub for Rav1dPixelLayout {
    type Output = Rav1dPixelLayout;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::from_repr((self as u8 - rhs as u8) as usize).unwrap()
    }
}

impl EnumKey<{ Self::COUNT }> for Rav1dPixelLayout {
    const VALUES: [Self; Self::COUNT] = [Self::I400, Self::I420, Self::I422, Self::I444];

    fn as_usize(self) -> usize {
        self as usize
    }
}

impl BitAnd for Rav1dPixelLayout {
    type Output = bool;

    fn bitand(self, rhs: Self) -> Self::Output {
        (self as usize & rhs as usize) != 0
    }
}

#[derive(Clone, Copy, PartialEq, Eq, EnumCount)]
pub(crate) enum Rav1dPixelLayoutSubSampled {
    I420,
    I422,
    I444,
}

impl EnumKey<{ Self::COUNT }> for Rav1dPixelLayoutSubSampled {
    const VALUES: [Self; Self::COUNT] = [Self::I420, Self::I422, Self::I444];

    fn as_usize(self) -> usize {
        self as usize
    }
}

impl TryFrom<Rav1dPixelLayout> for Rav1dPixelLayoutSubSampled {
    type Error = ();

    fn try_from(value: Rav1dPixelLayout) -> Result<Self, Self::Error> {
        use Rav1dPixelLayout::*;
        Ok(match value {
            I400 => return Err(()),
            I420 => Self::I420,
            I422 => Self::I422,
            I444 => Self::I444,
        })
    }
}

impl From<Rav1dPixelLayoutSubSampled> for Rav1dPixelLayout {
    fn from(value: Rav1dPixelLayoutSubSampled) -> Self {
        use Rav1dPixelLayoutSubSampled::*;
        match value {
            I420 => Self::I420,
            I422 => Self::I422,
            I444 => Self::I444,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rav1dFrameType {
    Key,
    Intra,
}

#[derive(Clone, Copy, PartialEq, Eq, FromRepr, Default)]
pub(crate) enum Rav1dColorPrimariesKind {
    BT709 = 1,
    #[default]
    Unspecified = 2,
    BT470M = 4,
    BT470BG = 5,
    BT601 = 6,
    SMPTE240 = 7,
    Film = 8,
    BT2020 = 9,
    XYZ = 10,
    SMPTE431 = 11,
    SMPTE432 = 12,
    EBU3213 = 22,
}

impl From<Rav1dColorPrimariesKind> for pixel::ColorPrimaries {
    fn from(val: Rav1dColorPrimariesKind) -> Self {
        use Rav1dColorPrimariesKind::*;
        match val {
            BT709 => Self::BT709,
            Unspecified => Self::Unspecified,
            BT470M => Self::BT470M,
            BT470BG => Self::BT470BG,
            BT601 => Self::BT470BG,
            SMPTE240 => Self::ST240M,
            Film => Self::Film,
            BT2020 => Self::BT2020,
            XYZ => Self::ST428,
            SMPTE431 => Self::P3DCI,
            SMPTE432 => Self::P3Display,
            EBU3213 => Self::Tech3213,
        }
    }
}

/// The `color_primaries` from the sequence header.
///
/// This stays a newtype with associated consts, as in 1.1.0, for compatibility.
/// The decoder stores the value from the bitstream as is, including reserved values.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Rav1dColorPrimaries(pub u8);

impl Rav1dColorPrimaries {
    pub const BT709: Self = Self(1);
    pub const UNKNOWN: Self = Self(2);
    pub const BT470M: Self = Self(4);
    pub const BT470BG: Self = Self(5);
    pub const BT601: Self = Self(6);
    pub const SMPTE240: Self = Self(7);
    pub const FILM: Self = Self(8);
    pub const BT2020: Self = Self(9);
    pub const XYZ: Self = Self(10);
    pub const SMPTE431: Self = Self(11);
    pub const SMPTE432: Self = Self(12);
    pub const EBU3213: Self = Self(22);
}

impl From<Rav1dColorPrimaries> for Rav1dColorPrimariesKind {
    fn from(value: Rav1dColorPrimaries) -> Self {
        Self::from_repr(value.0 as _).unwrap_or_default()
    }
}

/// Reserved values convert to [`pixel::ColorPrimaries::Unspecified`].
impl From<Rav1dColorPrimaries> for pixel::ColorPrimaries {
    fn from(val: Rav1dColorPrimaries) -> Self {
        Rav1dColorPrimariesKind::from(val).into()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, FromRepr, Default)]
pub(crate) enum Rav1dTransferCharacteristicsKind {
    // `TC_RESERVED_0` from spec.
    BT709 = 1,
    #[default]
    Unspecified = 2,
    // `TC_RESERVED_3` from spec.
    BT470M = 4,
    BT470BG = 5,
    BT601 = 6,
    SMPTE240 = 7,
    Linear = 8,
    Log100 = 9,
    Log100Sqrt10 = 10,
    IEC61966 = 11,
    BT1361 = 12,
    SRGB = 13,
    BT2020_10Bit = 14,
    BT2020_12Bit = 15,
    SMPTE2084 = 16,
    SMPTE428 = 17,
    HLG = 18,
}

impl From<Rav1dTransferCharacteristicsKind> for pixel::TransferCharacteristic {
    fn from(val: Rav1dTransferCharacteristicsKind) -> Self {
        use Rav1dTransferCharacteristicsKind::*;
        match val {
            BT709 => Self::BT1886,
            Unspecified => Self::Unspecified,
            BT470M => Self::BT470M,
            BT470BG => Self::BT470BG,
            BT601 => Self::ST170M,
            SMPTE240 => Self::ST240M,
            Linear => Self::Linear,
            Log100 => Self::Logarithmic100,
            Log100Sqrt10 => Self::Logarithmic316,
            IEC61966 => Self::SRGB,
            BT1361 => Self::BT1886,
            SRGB => Self::SRGB,
            BT2020_10Bit => Self::BT2020Ten,
            BT2020_12Bit => Self::BT2020Twelve,
            SMPTE2084 => Self::PerceptualQuantizer,
            SMPTE428 => Self::ST428,
            HLG => Self::HybridLogGamma,
        }
    }
}

/// The `transfer_characteristics` from the sequence header.
///
/// This stays a newtype with associated consts, as in 1.1.0, for compatibility.
/// The decoder stores the value from the bitstream as is, including reserved values.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Rav1dTransferCharacteristics(pub u8);

impl Rav1dTransferCharacteristics {
    pub const _RESERVED_0: Self = Self(0);
    pub const BT709: Self = Self(1);
    pub const UNKNOWN: Self = Self(2);
    pub const _RESERVED_3: Self = Self(3);
    pub const BT470M: Self = Self(4);
    pub const BT470BG: Self = Self(5);
    pub const BT601: Self = Self(6);
    pub const SMPTE240: Self = Self(7);
    pub const LINEAR: Self = Self(8);
    pub const LOG100: Self = Self(9);
    pub const LOG100_SQRT10: Self = Self(10);
    pub const IEC61966: Self = Self(11);
    pub const BT1361: Self = Self(12);
    pub const SRGB: Self = Self(13);
    pub const BT2020_10BIT: Self = Self(14);
    pub const BT2020_12BIT: Self = Self(15);
    pub const SMPTE2084: Self = Self(16);
    pub const SMPTE428: Self = Self(17);
    pub const HLG: Self = Self(18);
}

impl From<Rav1dTransferCharacteristics> for Rav1dTransferCharacteristicsKind {
    fn from(value: Rav1dTransferCharacteristics) -> Self {
        Self::from_repr(value.0 as _).unwrap_or_default()
    }
}

/// Reserved values convert to [`pixel::TransferCharacteristic::Unspecified`].
impl From<Rav1dTransferCharacteristics> for pixel::TransferCharacteristic {
    fn from(val: Rav1dTransferCharacteristics) -> Self {
        Rav1dTransferCharacteristicsKind::from(val).into()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, FromRepr, Default)]
pub(crate) enum Rav1dMatrixCoefficientsKind {
    Identity = 0,
    BT709 = 1,
    #[default]
    Unspecified = 2,
    // `MC_RESERVED_3` from spec.
    FCC = 4,
    BT470BG = 5,
    BT601 = 6,
    SMPTE240 = 7,
    #[allow(non_camel_case_types, reason = "inconsistency with other SMPTEs")]
    SMPTE_YCgCo = 8,
    BT2020NCL = 9,
    BT2020CL = 10,
    SMPTE2085 = 11,
    ChromatNCL = 12,
    ChromatCL = 13,
    ICtCp = 14,
}

impl From<Rav1dMatrixCoefficientsKind> for pixel::MatrixCoefficients {
    fn from(val: Rav1dMatrixCoefficientsKind) -> Self {
        use Rav1dMatrixCoefficientsKind::*;
        match val {
            Identity => Self::Identity,
            BT709 => Self::BT709,
            Unspecified => Self::Unspecified,
            FCC => Self::BT470M,
            BT470BG => Self::BT470BG,
            BT601 => Self::BT470BG,
            SMPTE240 => Self::ST240M,
            SMPTE_YCgCo => Self::YCgCo,
            BT2020NCL => Self::BT2020NonConstantLuminance,
            BT2020CL => Self::BT2020ConstantLuminance,
            SMPTE2085 => Self::ST2085,
            ChromatNCL => Self::ChromaticityDerivedNonConstantLuminance,
            ChromatCL => Self::ChromaticityDerivedConstantLuminance,
            ICtCp => Self::ICtCp,
        }
    }
}

/// The `matrix_coefficients` from the sequence header.
///
/// This stays a newtype with associated consts, as in 1.1.0, for compatibility.
/// The decoder stores the value from the bitstream as is, including reserved values.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Rav1dMatrixCoefficients(pub u8);

impl Rav1dMatrixCoefficients {
    pub const IDENTITY: Self = Self(0);
    pub const BT709: Self = Self(1);
    pub const UNKNOWN: Self = Self(2);
    pub const _RESERVED_3: Self = Self(3);
    pub const FCC: Self = Self(4);
    pub const BT470BG: Self = Self(5);
    pub const BT601: Self = Self(6);
    pub const SMPTE240: Self = Self(7);
    pub const SMPTE_YCGCO: Self = Self(8);
    pub const BT2020_NCL: Self = Self(9);
    pub const BT2020_CL: Self = Self(10);
    pub const SMPTE2085: Self = Self(11);
    pub const CHROMAT_NCL: Self = Self(12);
    pub const CHROMAT_CL: Self = Self(13);
    pub const ICTCP: Self = Self(14);
}

impl From<Rav1dMatrixCoefficients> for Rav1dMatrixCoefficientsKind {
    fn from(value: Rav1dMatrixCoefficients) -> Self {
        Self::from_repr(value.0 as _).unwrap_or_default()
    }
}

/// Reserved values convert to [`pixel::MatrixCoefficients::Unspecified`].
impl From<Rav1dMatrixCoefficients> for pixel::MatrixCoefficients {
    fn from(val: Rav1dMatrixCoefficients) -> Self {
        Rav1dMatrixCoefficientsKind::from(val).into()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, FromRepr)]
pub enum Rav1dChromaSamplePosition {
    Unknown = 0,
    /// Horizontally co-located with (0, 0) luma sample, vertical position
    /// in the middle between two luma samples
    Vertical = 1,
    /// co-located with (0, 0) luma sample
    Colocated = 2,
    _Reserved = 3,
}

impl TryFrom<Rav1dChromaSamplePosition> for pixel::ChromaLocation {
    type Error = Rav1dError;

    fn try_from(value: Rav1dChromaSamplePosition) -> Result<pixel::ChromaLocation, Self::Error> {
        // According to y4m mapping declared in dav1d's output/y4m2.c and applied from FFmpeg's yuv4mpegdec.c
        use Rav1dChromaSamplePosition::*;
        match value {
            Unknown | Colocated => Ok(Self::Center),
            Vertical => Ok(Self::Left),
            _Reserved => Err(Rav1dError::InvalidArgument),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rav1dColorRange {
    Limited,
    Full,
}

impl Rav1dColorRange {
    pub const fn is_full(&self) -> bool {
        matches!(self, Self::Full)
    }
}

impl Rav1dColorRange {
    pub const fn from_is_full(is_full: bool) -> Self {
        if is_full {
            Self::Full
        } else {
            Self::Limited
        }
    }
}

impl From<Rav1dColorRange> for pixel::YUVRange {
    fn from(value: Rav1dColorRange) -> Self {
        match value {
            Rav1dColorRange::Limited => Self::Limited,
            Rav1dColorRange::Full => Self::Full,
        }
    }
}

pub struct Rav1dContentLightLevel {
    /// Maximum content light level (MaxCLL) in candela per square metre.
    pub max_content_light_level: u16,
    /// Maximum frame average light level (MaxFLL) in candela per square metre.
    pub max_frame_average_light_level: u16,
}

pub struct Rav1dMasteringDisplay {
    /// Red/green/blue XY coordinates of primaries in CIE 1931 color space as 0.16 fixed-point number.
    pub primaries: [[u16; 2]; 3],
    /// XY coordinates of white point in CIE 1931 color space as 0.16 fixed-point number.
    pub white_point: [u16; 2],
    /// Maximum luminance in candela per square metre as 24.8 fixed-point number.
    pub max_luminance: u32,
    /// Minimum luminance in candela per square metre as 18.14 fixed-point number.
    pub min_luminance: u32,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Rav1dSequenceHeaderOperatingPoint {
    pub idc: u16,
    pub decoder_model_param_present: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, FromRepr)]
pub enum Rav1dProfile {
    Main = 0,
    High = 1,
    Professional = 2,
}

impl From<Rav1dProfile> for u8 {
    fn from(value: Rav1dProfile) -> Self {
        value as u8
    }
}

impl TryFrom<u8> for Rav1dProfile {
    type Error = ();

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Self::from_repr(value as usize).ok_or(())
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct Rav1dSequenceHeader {
    pub max_width: c_int,
    pub max_height: c_int,
    pub layout: Rav1dPixelLayout,
    pub pri: Rav1dColorPrimaries,
    pub trc: Rav1dTransferCharacteristics,
    pub mtrx: Rav1dMatrixCoefficients,
    pub chr: Rav1dChromaSamplePosition,
    pub hbd: u8,
    pub color_range: Rav1dColorRange,
    pub num_operating_points: u8,
    pub operating_points: [Rav1dSequenceHeaderOperatingPoint; RAV1D_MAX_OPERATING_POINTS],
    pub reduced_still_picture_header: u8,
    pub equal_picture_interval: bool,
    pub decoder_model_info_present: bool,
    pub buffer_removal_delay_length: u8,
    pub frame_presentation_delay_length: u8,
    pub width_n_bits: u8,
    pub height_n_bits: u8,
    pub frame_id_numbers_present: bool,
    pub frame_id_n_bits: u8,
    pub sb128: u8,
    pub filter_intra: u8,
    pub intra_edge_filter: u8,
    pub screen_content_tools: Rav1dAdaptiveBoolean,
    pub force_integer_mv: Rav1dAdaptiveBoolean,
    pub order_hint_n_bits: u8,
    pub super_res: u8,
    pub cdef: u8,
    pub restoration: u8,
    pub ss_hor: u8,
    pub ss_ver: u8,
    pub monochrome: u8,
    pub separate_uv_delta_q: u8,
    pub film_grain_present: u8,
}

#[derive(Clone, Default)]
pub struct Rav1dSegmentationData {
    pub delta_q: i16,
    pub delta_lf_y_v: i8,
    pub delta_lf_y_h: i8,
    pub delta_lf_u: i8,
    pub delta_lf_v: i8,
    pub skip: u8,
}

#[derive(Clone, Default)]
pub struct Rav1dSegmentationDataSet {
    pub d: [Rav1dSegmentationData; SegmentId::COUNT],
    pub preskip: u8,
    pub last_active_segid: i8,
}

#[derive(Clone, Default)]
pub struct Rav1dFilmGrainData {
    pub seed: c_uint,
    pub num_y_points: c_int,
    pub y_points: [[u8; 2]; 14],
    pub chroma_scaling_from_luma: bool,
    pub num_uv_points: [c_int; 2],
    pub uv_points: [[[u8; 2]; 10]; 2],
    pub scaling_shift: u8,
    pub ar_coeff_lag: c_int,
    pub ar_coeffs_y: [i8; 24],
    pub ar_coeffs_uv: [[i8; 28]; 2],
    pub ar_coeff_shift: u8,
    pub grain_scale_shift: u8,
    pub uv_mult: [c_int; 2],
    pub uv_luma_mult: [c_int; 2],
    pub uv_offset: [c_int; 2],
    pub overlap_flag: bool,
    pub clip_to_restricted_range: bool,
}

/// Must be 16-byte aligned for `psrad` on [`Self::ar_coeff_shift`].
/// See the docs for [`Self::ar_coeff_shift`] for an explanation.
#[derive(Clone)]
#[repr(C)]
#[repr(align(16))]
pub struct Dav1dFilmGrainData {
    pub seed: c_uint,
    pub num_y_points: c_int,
    pub y_points: [[u8; 2]; 14],
    pub chroma_scaling_from_luma: c_int,
    pub num_uv_points: [c_int; 2],
    pub uv_points: [[[u8; 2]; 10]; 2],
    pub scaling_shift: c_int,
    pub ar_coeff_lag: c_int,
    pub ar_coeffs_y: [i8; 24],
    pub ar_coeffs_uv: [[i8; 28]; 2],
    /// Must be 16-byte aligned for `psrad`.
    ///
    /// TODO(kkysen) This appears to be a bug in `dav1d`.
    ///
    /// x86 asm uses `psrad` on a pointer to [`Self::ar_coeff_shift`].
    /// When `psrad`'s shift operand is a memory address, i.e. a `XMMWORD PTR`,
    /// it loads 128 bits from it, shifts by the lower 64 bits,
    /// and requires the 128 bits to be 128-bit/16-byte aligned.
    ///
    /// Previously, and still in `dav1d`, [`Self::ar_coeff_shift`]
    /// is only 8-byte aligned, as is [`Self`]/[`Dav1dFilmGrainData`].
    /// However, in `dav1d`, [`Dav1dFilmGrainData`] is part of
    /// `Dav1dFrameHeader`, which is allocated with [`malloc`].
    /// [`malloc`] happens to return 16-byte aligned pointers usually,
    /// but is not required to, so this is UB and will segfault if not aligned.
    ///
    /// Due to the [`Rav1dFilmGrainData`] to [`Dav1dFilmGrainData`]
    /// conversion done now, the [`Dav1dFilmGrainData`] is stored on the stack,
    /// and often will not be 16-byte aligned, and thus will often segfault.
    ///
    /// To fix this, [`Self::ar_coeff_shift`] must be 16-byte aligned.
    /// This cannot be done only for the field without changing the offsets of
    /// the subsequent fields, however, so we instead align
    /// [`Dav1dFilmGrainData`] itself with `#[repr(align(16))]`.
    /// [`Self::ar_coeff_shift`] is at offset `0xB0`/`176`,
    /// which is divisible by 16.
    ///
    /// `psrad` also loads a full 128 bits, not just the 64 bits of
    /// [`Self::ar_coeff_shift`], even if it doesn't read them,
    /// so we must ensure that the following 64 bits are also deferenceable.
    /// They indeed are in `dav1d`, but we must be careful,
    /// as [`Self::ar_coeff_shift`] being the last field would
    /// read 8 bytes out of bounds and be UB.
    ///
    /// [`malloc`]: https://en.cppreference.com/w/c/memory/malloc
    pub ar_coeff_shift: u64,
    pub grain_scale_shift: c_int,
    pub uv_mult: [c_int; 2],
    pub uv_luma_mult: [c_int; 2],
    pub uv_offset: [c_int; 2],
    pub overlap_flag: c_int,
    pub clip_to_restricted_range: c_int,
}

impl From<Dav1dFilmGrainData> for Rav1dFilmGrainData {
    fn from(value: Dav1dFilmGrainData) -> Self {
        let Dav1dFilmGrainData {
            seed,
            num_y_points,
            y_points,
            chroma_scaling_from_luma,
            num_uv_points,
            uv_points,
            scaling_shift,
            ar_coeff_lag,
            ar_coeffs_y,
            ar_coeffs_uv,
            ar_coeff_shift,
            grain_scale_shift,
            uv_mult,
            uv_luma_mult,
            uv_offset,
            overlap_flag,
            clip_to_restricted_range,
        } = value;
        Self {
            seed,
            num_y_points,
            y_points,
            chroma_scaling_from_luma: chroma_scaling_from_luma != 0,
            num_uv_points,
            uv_points,
            scaling_shift: scaling_shift as u8,
            ar_coeff_lag,
            ar_coeffs_y,
            ar_coeffs_uv,
            ar_coeff_shift: ar_coeff_shift as u8,
            grain_scale_shift: grain_scale_shift as u8,
            uv_mult,
            uv_luma_mult,
            uv_offset,
            overlap_flag: overlap_flag != 0,
            clip_to_restricted_range: clip_to_restricted_range != 0,
        }
    }
}

impl From<Rav1dFilmGrainData> for Dav1dFilmGrainData {
    fn from(value: Rav1dFilmGrainData) -> Self {
        let Rav1dFilmGrainData {
            seed,
            num_y_points,
            y_points,
            chroma_scaling_from_luma,
            num_uv_points,
            uv_points,
            scaling_shift,
            ar_coeff_lag,
            ar_coeffs_y,
            ar_coeffs_uv,
            ar_coeff_shift,
            grain_scale_shift,
            uv_mult,
            uv_luma_mult,
            uv_offset,
            overlap_flag,
            clip_to_restricted_range,
        } = value;
        Self {
            seed,
            num_y_points,
            y_points,
            chroma_scaling_from_luma: chroma_scaling_from_luma as c_int,
            num_uv_points,
            uv_points,
            scaling_shift: scaling_shift.into(),
            ar_coeff_lag,
            ar_coeffs_y,
            ar_coeffs_uv,
            ar_coeff_shift: ar_coeff_shift.into(),
            grain_scale_shift: grain_scale_shift.into(),
            uv_mult,
            uv_luma_mult,
            uv_offset,
            overlap_flag: overlap_flag as c_int,
            clip_to_restricted_range: clip_to_restricted_range as c_int,
        }
    }
}

#[derive(Clone, Default)]
pub struct Rav1dFrameHeaderSuperRes {
    pub width_scale_denominator: u8,
    pub enabled: bool,
}

#[derive(Clone)]
pub struct Rav1dFrameHeaderTiling {
    pub n_bytes: u8,
    pub log2_cols: u8,
    pub cols: u8,
    pub log2_rows: u8,
    pub rows: u8,
    pub col_start_sb: [u16; RAV1D_MAX_TILE_COLS + 1],
    pub row_start_sb: [u16; RAV1D_MAX_TILE_ROWS + 1],
}

impl Default for Rav1dFrameHeaderTiling {
    fn default() -> Self {
        Self {
            n_bytes: Default::default(),
            log2_cols: Default::default(),
            cols: Default::default(),
            log2_rows: Default::default(),
            rows: Default::default(),
            col_start_sb: [Default::default(); RAV1D_MAX_TILE_COLS + 1],
            row_start_sb: [Default::default(); RAV1D_MAX_TILE_ROWS + 1],
        }
    }
}

#[derive(Clone, Default)]
pub struct Rav1dFrameHeaderQuant {
    pub yac: u8,
    pub ydc_delta: i8,
    pub udc_delta: i8,
    pub uac_delta: i8,
    pub vdc_delta: i8,
    pub vac_delta: i8,
    pub qm: u8,
    pub qm_y: u8,
    pub qm_u: u8,
    pub qm_v: u8,
}

#[derive(Clone, Default)]
pub struct Rav1dFrameHeaderSegmentation {
    pub enabled: bool,
    pub seg_data: Rav1dSegmentationDataSet,
    /// TODO compress `[bool; 8]` into `u8`.
    pub lossless: [bool; SegmentId::COUNT],
    pub qidx: [u8; SegmentId::COUNT],
}

#[derive(Clone, Default)]
pub struct Rav1dFrameHeaderDeltaQ {
    pub present: u8,
    pub res_log2: u8,
}

#[derive(Clone, Default)]
pub struct Rav1dFrameHeaderDeltaLF {
    pub present: u8,
    pub res_log2: u8,
    pub multi: u8,
}

#[derive(Clone, Default)]
pub struct Rav1dFrameHeaderDelta {
    pub q: Rav1dFrameHeaderDeltaQ,
    pub lf: Rav1dFrameHeaderDeltaLF,
}

#[derive(Clone, Default)]
pub struct Rav1dFrameHeaderLoopFilter {
    pub level_y: [u8; 2],
    pub level_u: u8,
    pub level_v: u8,
    pub mode_ref_delta_enabled: bool,
    pub intra_delta: i8,
    pub sharpness: u8,
}

#[derive(Clone, Default)]
pub struct Rav1dFrameHeaderCdef {
    pub damping: u8,
    pub n_bits: u8,
    pub y_strength: [u8; RAV1D_MAX_CDEF_STRENGTHS],
    pub uv_strength: [u8; RAV1D_MAX_CDEF_STRENGTHS],
}

#[derive(Clone, Default)]
pub struct Rav1dFrameHeaderRestoration {
    pub r#type: [Rav1dRestorationType; 3],
    pub unit_size: [u8; 2],
}

#[derive(Clone, Default)]
pub struct Rav1dFrameSize {
    pub width: [c_int; 2],
    pub height: c_int,
    pub super_res: Rav1dFrameHeaderSuperRes,
}

#[derive(Clone, Default)]
pub struct Rav1dFrameHeader {
    pub size: Rav1dFrameSize,
    pub film_grain: Rav1dFilmGrainData,
    pub spatial_id: u8,
    pub show_frame: bool,
    pub disable_cdf_update: bool,
    pub allow_screen_content_tools: bool,
    pub allow_intrabc: bool,
    pub tiling: Rav1dFrameHeaderTiling,
    pub quant: Rav1dFrameHeaderQuant,
    pub segmentation: Rav1dFrameHeaderSegmentation,
    pub delta: Rav1dFrameHeaderDelta,
    pub loopfilter: Rav1dFrameHeaderLoopFilter,
    pub cdef: Rav1dFrameHeaderCdef,
    pub restoration: Rav1dFrameHeaderRestoration,
    pub txfm_mode: Rav1dTxfmMode,
    pub reduced_txtp_set: u8,
}
