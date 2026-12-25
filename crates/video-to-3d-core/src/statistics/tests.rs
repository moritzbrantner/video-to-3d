use super::median_f64;

#[test]
fn median_matches_total_order_with_duplicates_and_even_samples() {
    assert_eq!(median_f64(&mut []), None);
    for size in 1..=256 {
        let mut sample: Vec<_> = (0..size).map(|i| ((i * 73) % 39) as f64 - 17.0).collect();
        let actual = median_f64(&mut sample);
        sample.sort_by(f64::total_cmp);
        let expected = (sample[(size - 1) / 2] + sample[size / 2]) * 0.5;
        assert_eq!(actual, Some(expected));
    }
}
