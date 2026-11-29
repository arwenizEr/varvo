//! Strength: ACT-R base-level activation from header fields alone (SPEC "Strength model").

/// Petrov's hybrid approximation. Times are microseconds on the agent clock; `last_access` is
/// newest first with zeros for none. Creation counts as the first use, at `first_seen`.
pub fn strength(now: i64, first_seen: i64, last_access: [i64; 3], access_count: u32, decay: f64) -> f64 {
    let secs = |t: i64| ((now - t) as f64 / 1e6).max(1.0);
    let n = access_count as usize + 1;
    let mut recent = [0i64; 4];
    let mut k = 0;
    for t in last_access.into_iter().filter(|t| *t != 0) {
        recent[k] = t;
        k += 1;
    }
    if k < 3 {
        recent[k] = first_seen;
        k += 1;
    }
    let k = k.min(n);
    let mut sum: f64 = recent[..k].iter().map(|t| secs(*t).powf(-decay)).sum();
    if n > k {
        // the older uses are assumed spread evenly between creation and the k-th most recent
        let (tn, tk) = (secs(first_seen), secs(recent[k - 1]));
        sum += (n - k) as f64 * if tn > tk { (tn.powf(1.0 - decay) - tk.powf(1.0 - decay)) / ((1.0 - decay) * (tn - tk)) } else { tk.powf(-decay) };
    }
    sum.ln()
}

/// The exact form over every use, for checking the approximation.
pub fn exact(now: i64, uses: &[i64], decay: f64) -> f64 {
    uses.iter().map(|t| ((now - t) as f64 / 1e6).max(1.0).powf(-decay)).sum::<f64>().ln()
}
