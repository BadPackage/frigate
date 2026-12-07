//! Numeric helpers that reproduce NumPy's and Python's results.

/// NumPy's virtual index of a quantile for the linear method.
fn virtual_index(n: usize, q: f64) -> f64 {
    (n as f64 - 1.0) * (q / 100.0)
}

/// NumPy's linear interpolation, which for t >= 0.5 works from the far end.
fn lerp(a: f64, diff: f64, b: f64, t: f64) -> f64 {
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

/// `np.percentile(values, q)` with the default (linear) method.
pub fn percentile(values: &[i64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    percentile_sorted(&sorted, q)
}

/// [`percentile`] of values already sorted ascending.
pub fn percentile_sorted(sorted: &[i64], q: f64) -> f64 {
    let n = sorted.len();
    let virtual_index = virtual_index(n, q);

    if virtual_index >= n as f64 - 1.0 {
        return sorted[n - 1] as f64;
    }

    if virtual_index < 0.0 {
        return sorted[0] as f64;
    }

    let previous = virtual_index.floor() as usize;
    let gamma = virtual_index - previous as f64;
    let (a, b) = (sorted[previous], sorted[previous + 1]);
    lerp(a as f64, (b - a) as f64, b as f64, gamma)
}

/// [`percentile`] of 8 bit values, by counting them.
pub fn percentile_u8(histogram: &[u32; 256], count: usize, q: f64) -> f64 {
    let kth = |k: usize| -> i64 {
        let mut seen = 0usize;

        for (value, &n) in histogram.iter().enumerate() {
            seen += n as usize;

            if seen > k {
                return value as i64;
            }
        }

        255
    };
    let virtual_index = virtual_index(count, q);

    if virtual_index >= count as f64 - 1.0 {
        return kth(count - 1) as f64;
    }

    let previous = virtual_index.floor() as usize;
    let gamma = virtual_index - previous as f64;
    let (a, b) = (kth(previous), kth(previous + 1));
    lerp(a as f64, (b - a) as f64, b as f64, gamma)
}

/// Python's `repr` of a float, which frame times and object ids are built
/// from on the Python side.
pub fn python_float(value: f64) -> String {
    if !value.is_finite() {
        return if value.is_nan() {
            "nan".to_string()
        } else if value > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }

    let abs = value.abs();

    if abs != 0.0 && !(1e-4..1e16).contains(&abs) {
        // Python's exponent form: shortest digits, e-05 / e+16
        let formatted = format!("{value:e}");
        let (mantissa, exponent) = formatted.split_once('e').expect("exponent form");
        let exponent: i32 = exponent.parse().expect("an integer exponent");
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{mantissa}e{sign}{:02}", exponent.abs());
    }

    let formatted = format!("{value}");

    if formatted.contains('.') {
        formatted
    } else {
        format!("{formatted}.0")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_interpolate_like_numpy() {
        assert_eq!(percentile(&[1, 2, 3, 4], 50.0), 2.5);
        assert_eq!(percentile(&[5], 15.0), 5.0);
        assert_eq!(percentile(&[1, 10], 100.0), 10.0);
    }

    #[test]
    fn floats_print_like_python() {
        assert_eq!(python_float(1700000000.0), "1700000000.0");
        assert_eq!(python_float(1700000000.2), "1700000000.2");
        assert_eq!(python_float(0.5), "0.5");
        assert_eq!(python_float(1e-5), "1e-05");
        assert_eq!(python_float(1.5e20), "1.5e+20");
    }
}
