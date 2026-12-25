//! Numbers that are the same in each run.

/// SplitMix64.
pub struct Random(pub u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ z >> 31
    }

    pub fn below(&mut self, end: u64) -> u64 {
        self.next() % end
    }

    pub fn pick<'a, T>(&mut self, from: &'a [T]) -> &'a T {
        &from[self.below(from.len() as u64) as usize]
    }

    /// Another value for a field of `bits` bits: near the old one, at an end
    /// of what fits, or any.
    pub fn field(&mut self, old: Option<u32>, bits: u32) -> u32 {
        let most = u32::MAX >> (32 - bits);
        let old = old.unwrap_or(0);
        most & match self.below(8) {
            0 => 0,
            1 => most,
            2 => old.wrapping_add(1),
            3 => old.wrapping_sub(1),
            4 => old ^ 1 << self.below(bits.into()),
            5 => 1 << self.below(bits.into()),
            _ => self.next() as u32,
        }
    }
}
