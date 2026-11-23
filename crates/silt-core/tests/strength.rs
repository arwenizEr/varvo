//! Phase 6: the stored-form strength against the exact ACT-R form (SPEC "Strength model",
//! "Accuracy check").

use silt_core::strength::{exact, strength};

const DAY: i64 = 86_400_000_000;

/// Mean signed and mean absolute error over 2,000 trials of `uses` uses.
fn errors(uses: i64, evenly: bool) -> (f64, f64) {
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    let mut rand = |below: i64| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % below as u64) as i64
    };
    let (mut bias, mut abs) = (0f64, 0f64);
    for _ in 0..2000 {
        let now = 90 * DAY;
        let mut t: Vec<i64> = if evenly {
            let start = rand(now / 2);
            (0..uses).map(|i| start + i * (now - start - 1) / uses).collect()
        } else {
            (0..uses).map(|_| rand(now - 1)).collect()
        };
        t.sort_unstable_by(|a, b| b.cmp(a)); // newest first; the oldest is creation
        let mut last = [0i64; 3];
        for (i, x) in t.iter().take((uses as usize - 1).min(3)).enumerate() {
            last[i] = *x;
        }
        let e = strength(now, *t.last().unwrap(), last, uses as u32 - 1, 0.5) - exact(now, &t, 0.5);
        bias += e;
        abs += e.abs();
    }
    (bias / 2000.0, abs / 2000.0)
}

#[test]
fn up_to_three_uses_the_header_is_exact() {
    for uses in 1..=3 {
        assert!(errors(uses, false).1 < 1e-9);
    }
}

#[test]
fn evenly_spread_uses_stay_within_0_03() {
    for uses in [5, 20, 100] {
        let (_, abs) = errors(uses, true);
        assert!(abs < 0.03, "{uses} uses: {abs}");
    }
}

#[test]
fn random_uses_have_little_bias() {
    for uses in [5, 20, 100] {
        let (bias, abs) = errors(uses, false);
        assert!(bias.abs() < 0.02 && abs < 0.05, "{uses} uses: bias {bias}, error {abs}");
    }
}

#[test]
fn the_default_thresholds_mean_what_the_spec_table_says() {
    let hour = 3_600_000_000;
    for (hours, want) in [(1, -4.09), (8, -5.13), (40, -5.94), (160, -6.63)] {
        let b = strength(hours * hour, 0, [0; 3], 0, 0.5);
        assert!((b - want).abs() < 0.01, "used once {hours} h ago: {b} vs {want}");
    }
}
