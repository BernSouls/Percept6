//! Minimum-cost linear assignment (Hungarian shortest augmenting path).
//!
//! Replaces `scipy.optimize.linear_sum_assignment` for
//! `core/graded_features.py`. Pure Rust, deterministic, no external solver.
//! Pairs are returned sorted by row, matching scipy's `row_ind` order.

use crate::MathError;

/// Minimum-cost assignment for a rectangular cost matrix.
///
/// The result has `min(rows, cols)` `(row, col)` pairs, sorted by row.
/// Costs must be finite and every row must have the same length.
pub fn linear_sum_assignment(cost: &[Vec<f64>]) -> Result<Vec<(usize, usize)>, MathError> {
    validate(cost)?;
    Ok(solve(cost, false))
}

/// Maximum-score assignment for a rectangular score matrix.
///
/// Equivalent to `linear_sum_assignment` on the negated matrix, matching
/// `linear_sum_assignment(matrix, maximize=True)` in scipy.
pub fn linear_sum_assignment_maximize(cost: &[Vec<f64>]) -> Result<Vec<(usize, usize)>, MathError> {
    validate(cost)?;
    Ok(solve(cost, true))
}

fn validate(cost: &[Vec<f64>]) -> Result<(), MathError> {
    let Some(first) = cost.first() else {
        return Ok(());
    };
    let expected = first.len();
    for (row, values) in cost.iter().enumerate() {
        if values.len() != expected {
            return Err(MathError::RaggedMatrix {
                row,
                got: values.len(),
                expected,
            });
        }
        for (col, &value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(MathError::NonFiniteMatrixValue { row, col, value });
            }
        }
    }
    Ok(())
}

fn solve(cost: &[Vec<f64>], maximize: bool) -> Vec<(usize, usize)> {
    let rows = cost.len();
    let Some(first) = cost.first() else {
        return Vec::new();
    };
    let cols = first.len();
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    // The shortest-augmenting-path form needs rows <= columns.
    let transpose = rows > cols;
    let (n, m) = if transpose {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let at = |i: usize, j: usize| -> f64 {
        let value = if transpose { cost[j][i] } else { cost[i][j] };
        if maximize {
            -value
        } else {
            value
        }
    };

    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; m + 1];
    let mut p = vec![0_usize; m + 1];
    let mut way = vec![0_usize; m + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0_usize;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0_usize;
            for j in 1..=m {
                if !used[j] {
                    let cur = at(i0 - 1, j - 1) - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(n);
    for (j, &row) in p.iter().enumerate().skip(1) {
        if row != 0 {
            let pair = if transpose {
                (j - 1, row - 1)
            } else {
                (row - 1, j - 1)
            };
            pairs.push(pair);
        }
    }
    pairs.sort_unstable_by_key(|&(row, _)| row);
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nan_and_infinite_costs() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let cost = vec![vec![1.0, value], vec![0.0, 1.0]];
            assert!(matches!(
                linear_sum_assignment(&cost),
                Err(MathError::NonFiniteMatrixValue { row: 0, col: 1, .. })
            ));
            assert!(matches!(
                linear_sum_assignment_maximize(&cost),
                Err(MathError::NonFiniteMatrixValue { row: 0, col: 1, .. })
            ));
        }
    }
}
