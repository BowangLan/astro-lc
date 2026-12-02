//! NumPy RandomState-compatible MT19937 and legacy Gaussian stream.
//! Adapted from NumPy (BSD-3-Clause; see NUMPY-LICENSE).
//! https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/random/src/mt19937/mt19937.c
//! https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/random/src/legacy/legacy-distributions.c

pub struct NumpyMt19937 {
    state: [u32; 624],
    index: usize,
    cached_gaussian: Option<f64>,
}

impl NumpyMt19937 {
    pub fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            let prev = state[i - 1];
            state[i] = 1812433253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self {
            state,
            index: 624,
            cached_gaussian: None,
        }
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for i in 0..624 {
                let bits =
                    (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
                let mag = if (bits & 1) != 0 { 0x9908_b0df } else { 0 };
                self.state[i] = self.state[(i + 397) % 624] ^ (bits >> 1) ^ mag;
            }
            self.index = 0;
        }
        let mut word = self.state[self.index];
        self.index += 1;
        word ^= word >> 11;
        word ^= (word << 7) & 0x9d2c_5680;
        word ^= (word << 15) & 0xefc6_0000;
        word ^= word >> 18;
        word
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) / 9007199254740992.0
    }

    /// NumPy RandomState's legacy polar Box–Muller transform, including its
    /// cached first variate. PCA and uncertainty draws share this same stream.
    pub fn next_normal(&mut self) -> f64 {
        if let Some(value) = self.cached_gaussian.take() {
            return value;
        }
        loop {
            let x1 = 2.0 * self.next_f64() - 1.0;
            let x2 = 2.0 * self.next_f64() - 1.0;
            // Pinned ARM64 NumPy contracts the first square into the addition.
            let radius = crate::fma(x1, x1, x2 * x2);
            if radius >= 1.0 || radius == 0.0 {
                continue;
            }
            let factor = (-2.0 * radius.ln() / radius).sqrt();
            self.cached_gaussian = Some(factor * x1);
            return factor * x2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gaussian_state_continues_after_uniform_pca_draws() {
        let mut rng = NumpyMt19937::new(42);
        for _ in 0..13 {
            rng.next_f64();
        }
        for expected in [
            -0.5808781340235147,
            -0.5251698071781475,
            -0.5713801657541415,
            -0.9240828377471049,
            -2.6125490126936013,
            0.9503696823969031,
        ] {
            assert_eq!(rng.next_normal(), expected);
        }
    }
}
