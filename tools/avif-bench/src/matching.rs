//! Finds the libaom level that looks as good as this repository's encoder.

/// The largest `cq-level`.
const MAX_LEVEL: u8 = 63;

/// The level whose score is closest to `target`, by bisection: a higher level
/// scores lower. At most seven levels are tried, each once. Where the scores
/// are not quite in order, the result is the closest of those tried.
pub fn closest_level<E>(target: f64, mut score: impl FnMut(u8) -> Result<f64, E>) -> Result<u8, E> {
    let (mut low, mut high) = (0, MAX_LEVEL);
    let mut closest = (f64::INFINITY, high);
    while low <= high {
        let level = low + (high - low) / 2;
        let score = score(level)?;
        let distance = (score - target).abs();
        if distance < closest.0 {
            closest = (distance, level);
        }
        if score > target {
            low = level + 1;
        } else if score < target && level > 0 {
            high = level - 1;
        } else {
            break;
        }
    }
    Ok(closest.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_closest_level_in_few_steps() {
        let score = |level: u8| 95.0 - f64::from(level) * 1.5;
        for wanted in 0..=MAX_LEVEL {
            for offset in [-0.7, 0.0, 0.7] {
                let mut tried = Vec::new();
                let found = closest_level(score(wanted) + offset, |level| {
                    tried.push(level);
                    Ok::<_, ()>(score(level))
                });
                assert_eq!(found, Ok(wanted));
                assert!(tried.len() <= 7);
                let count = tried.len();
                tried.sort_unstable();
                tried.dedup();
                assert_eq!(tried.len(), count, "a level was tried twice");
            }
        }
        assert_eq!(
            closest_level(200.0, |level| Ok::<_, ()>(score(level))),
            Ok(0)
        );
        assert_eq!(
            closest_level(-200.0, |level| Ok::<_, ()>(score(level))),
            Ok(MAX_LEVEL)
        );
    }

    #[test]
    fn passes_a_failure_on() {
        assert_eq!(closest_level(50.0, |_| Err("no score")), Err("no score"));
    }
}
