//! Which vector instructions the CPU's kernels use (kquants.rs, mxfp4.rs, sampling.rs): the best
//! this CPU has, or a lower one asked for with KEYHOLE_SIMD=avx2 or KEYHOLE_SIMD=scalar (to check
//! a path on a PC that has more, or to compare).

/// The kernels' instruction sets, the lowest first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Simd {
    /// Plain Rust.
    Scalar,
    /// AVX2 with FMA and F16C.
    Avx2,
    /// AVX-512 F and BW with F16C.
    Avx512,
}

impl Simd {
    /// Its name as KEYHOLE_SIMD and `engine gpu` say it: avx512, avx2 or scalar (plain Rust).
    pub fn word(self) -> &'static str {
        match self {
            Simd::Avx512 => "avx512",
            Simd::Avx2 => "avx2",
            Simd::Scalar => "scalar",
        }
    }
}

/// The best this CPU has (AVX-512 = avx512f+avx512bw+f16c; AVX2 = avx2+fma+f16c), lowered by
/// KEYHOLE_SIMD=avx2 or scalar; read once.
pub fn simd() -> Simd {
    static SIMD: std::sync::OnceLock<Simd> = std::sync::OnceLock::new();
    *SIMD.get_or_init(|| {
        let has = if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("f16c") {
            Simd::Avx512
        } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
            Simd::Avx2
        } else {
            Simd::Scalar
        };
        let asked = match std::env::var("KEYHOLE_SIMD").as_deref() {
            Ok("avx2") => Simd::Avx2,
            Ok("scalar") => Simd::Scalar,
            _ => Simd::Avx512,
        };
        has.min(asked)
    })
}
