/// Median of an unordered residual sample. Only the two middle ranks matter.
pub(crate) fn median_f64(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let middle = values.len() / 2;
    let even = values.len().is_multiple_of(2);
    let (lower, &mut upper, _) = values.select_nth_unstable_by(middle, f64::total_cmp);
    if even {
        let below = lower.iter().copied().max_by(f64::total_cmp)?;
        Some((below + upper) * 0.5)
    } else {
        Some(upper)
    }
}

#[cfg(test)]
mod tests;
