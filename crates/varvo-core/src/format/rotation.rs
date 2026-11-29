//! The embedding rotation (SPEC "Embedding rotation"): random signs, a permutation and a
//! Hadamard transform per block, from a seed, so every machine computes the same vectors.

pub struct Rotation {
    signs: Vec<f32>,
    perm: Vec<usize>,
    block: usize,
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rotation {
    pub fn new(seed: u64, dims: usize) -> Self {
        let mut st = seed;
        let signs = (0..dims).map(|_| if splitmix(&mut st) & 1 == 1 { -1.0 } else { 1.0 }).collect();
        let mut perm: Vec<usize> = (0..dims).collect();
        for i in (1..dims).rev() {
            let j = (splitmix(&mut st) % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        Rotation { signs, perm, block: 1 << dims.trailing_zeros().min(31) }
    }

    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut u: Vec<f32> = self.perm.iter().map(|&p| self.signs[p] * x[p]).collect();
        self.hadamard(&mut u);
        u
    }

    /// The vector `apply` was given, from what it returned: the normalized Hadamard transform is
    /// its own inverse, then the permutation and signs are undone.
    pub fn invert(&self, y: &[f32]) -> Vec<f32> {
        let mut u = y.to_vec();
        self.hadamard(&mut u);
        let mut x = vec![0.0; u.len()];
        for (i, &p) in self.perm.iter().enumerate() {
            x[p] = self.signs[p] * u[i];
        }
        x
    }

    fn hadamard(&self, u: &mut [f32]) {
        let scale = 1.0 / (self.block as f32).sqrt();
        for run in u.chunks_mut(self.block) {
            let mut h = 1;
            while h < run.len() {
                for j in (0..run.len()).filter(|j| j % (2 * h) < h) {
                    let (a, c) = (run[j], run[j + h]);
                    (run[j], run[j + h]) = (a + c, a - c);
                }
                h *= 2;
            }
            run.iter_mut().for_each(|v| *v *= scale);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Rotation;

    #[test]
    fn invert_undoes_apply() {
        for dims in [4, 6, 384, 768] {
            let r = Rotation::new(7, dims);
            let x: Vec<f32> = (0..dims).map(|i| ((i * 13) as f32 * 0.31).sin()).collect();
            let back = r.invert(&r.apply(&x));
            assert!(x.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1e-5), "dims {dims}");
        }
    }

    fn norm(v: &[f32]) -> f32 {
        v.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    #[test]
    fn keeps_norms_and_dot_products_and_is_the_same_every_time() {
        for dims in [4usize, 16, 384, 768, 100] {
            let r = Rotation::new(0x1234_5678_9ABC_DEF0, dims);
            let a: Vec<f32> = (0..dims).map(|i| ((i * 37) as f32 * 0.13).sin()).collect();
            let b: Vec<f32> = (0..dims).map(|i| ((i * 11) as f32 * 0.29).cos()).collect();
            let (ra, rb) = (r.apply(&a), r.apply(&b));
            assert!((norm(&ra) - norm(&a)).abs() < 1e-4 * norm(&a), "norm at {dims}");
            let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>();
            assert!((dot(&ra, &rb) - dot(&a, &b)).abs() < 1e-3, "dot product at {dims}");
            assert_eq!(ra, Rotation::new(0x1234_5678_9ABC_DEF0, dims).apply(&a), "deterministic");
            assert_ne!(ra, Rotation::new(1, dims).apply(&a), "the seed matters");
        }
        // one large dimension is spread over its whole block
        let mut spike = vec![0.0f32; 384];
        spike[7] = 1.0;
        let s = Rotation::new(9, 384).apply(&spike);
        assert_eq!(s.iter().filter(|v| v.abs() > 0.0).count(), 128);
    }
}
