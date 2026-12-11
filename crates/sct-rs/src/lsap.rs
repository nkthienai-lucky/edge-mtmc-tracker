//! SciPy-exact Crouse (2016) shortest-augmenting-path Linear Sum Assignment solver.

/// Solve the rectangular linear sum assignment problem minimizing total cost.
///
/// Matches `scipy.optimize.linear_sum_assignment` (Crouse 2016) including exact
/// tie-breaking and row-sorted output.
pub fn solve(cost: &[f64], nrows: usize, ncols: usize) -> Result<Vec<(usize, usize)>, String> {
    let expected_len = nrows
        .checked_mul(ncols)
        .ok_or_else(|| "cost matrix dimensions overflow usize".to_string())?;
    if cost.len() != expected_len {
        return Err(format!(
            "cost slice length {} does not match shape ({}, {})",
            cost.len(),
            nrows,
            ncols
        ));
    }

    if !cost.iter().all(|v| v.is_finite()) {
        return Err("cost matrix contains non-finite entries".to_string());
    }

    if nrows == 0 || ncols == 0 {
        return Ok(Vec::new());
    }

    let transpose = nrows > ncols;
    let (nr, nc, work_cost) = if transpose {
        let mut transposed = vec![0.0; expected_len];
        for r in 0..nrows {
            for c in 0..ncols {
                transposed[c * nrows + r] = cost[r * ncols + c];
            }
        }
        (ncols, nrows, transposed)
    } else {
        (nrows, ncols, cost.to_vec())
    };

    let mut u = vec![0.0_f64; nr];
    let mut v = vec![0.0_f64; nc];
    let mut shortest_path_costs = vec![f64::INFINITY; nc];
    let mut path = vec![-1_isize; nc];
    let mut col4row = vec![-1_isize; nr];
    let mut row4col = vec![-1_isize; nc];
    let mut sr = vec![false; nr];
    let mut sc = vec![false; nc];
    let mut remaining = vec![0_usize; nc];

    for cur_row in 0..nr {
        let mut min_val = 0.0_f64;
        let mut i = cur_row;
        let mut num_remaining = nc;
        for (it, rem) in remaining.iter_mut().enumerate() {
            *rem = nc - it - 1;
        }
        sr.fill(false);
        sc.fill(false);
        shortest_path_costs.fill(f64::INFINITY);

        let mut sink: isize = -1;
        while sink == -1 {
            sr[i] = true;
            let mut index = 0_usize;
            let mut lowest = f64::INFINITY;
            let row_offset = i * nc;
            let u_i = u[i];

            for (it, &j) in remaining.iter().enumerate().take(num_remaining) {
                let r = min_val + work_cost[row_offset + j] - u_i - v[j];
                if r < shortest_path_costs[j] {
                    path[j] = i as isize;
                    shortest_path_costs[j] = r;
                }
                let spc = shortest_path_costs[j];
                if spc < lowest || (spc == lowest && row4col[j] == -1) {
                    lowest = spc;
                    index = it;
                }
            }

            min_val = lowest;
            if !min_val.is_finite() {
                return Err("cost matrix is infeasible".to_string());
            }

            let j = remaining[index];
            if row4col[j] == -1 {
                sink = j as isize;
            } else {
                i = row4col[j] as usize;
            }

            sc[j] = true;
            num_remaining -= 1;
            remaining[index] = remaining[num_remaining];
        }

        u[cur_row] += min_val;
        for row in 0..nr {
            if sr[row] && row != cur_row {
                let matched_col = col4row[row] as usize;
                u[row] += min_val - shortest_path_costs[matched_col];
            }
        }
        for col in 0..nc {
            if sc[col] {
                v[col] -= min_val - shortest_path_costs[col];
            }
        }

        let mut j = sink as usize;
        loop {
            let i_aug = path[j] as usize;
            row4col[j] = i_aug as isize;
            let prev_j = col4row[i_aug];
            col4row[i_aug] = j as isize;
            if i_aug == cur_row {
                break;
            }
            j = prev_j as usize;
        }
    }

    let mut assignments = Vec::with_capacity(nr);
    if transpose {
        for (orig_r, &assigned_c) in row4col.iter().enumerate() {
            if assigned_c != -1 {
                assignments.push((orig_r, assigned_c as usize));
            }
        }
    } else {
        for (r, &assigned_c) in col4row.iter().enumerate() {
            assignments.push((r, assigned_c as usize));
        }
    }
    Ok(assignments)
}

#[cfg(test)]
mod tests {
    use super::solve;

    #[test]
    fn empty_matrices_return_empty_assignment() {
        assert_eq!(solve(&[], 0, 0).unwrap(), vec![]);
        assert_eq!(solve(&[], 0, 3).unwrap(), vec![]);
        assert_eq!(solve(&[], 3, 0).unwrap(), vec![]);
    }

    #[test]
    fn rejects_non_finite_costs() {
        assert!(solve(&[f64::NAN, 1.0, 1.0, 1.0], 2, 2).is_err());
        assert!(solve(&[1.0, f64::INFINITY, 1.0, 1.0], 2, 2).is_err());
        assert!(solve(&[1.0, f64::NEG_INFINITY, 1.0, 1.0], 2, 2).is_err());
    }

    #[test]
    fn rejects_shape_mismatch() {
        assert!(solve(&[1.0, 2.0, 3.0], 2, 2).is_err());
    }

    #[test]
    fn square_tie_breaking_matches_scipy() {
        // Equal-cost tie matrix: [[1e6, 0.5, 0.5], [0.5, 1e6, 0.5], [0.5, 0.5, 1e6]]
        // SciPy linear_sum_assignment returns [(0, 2), (1, 0), (2, 1)].
        let m1 = [1e6, 0.5, 0.5, 0.5, 1e6, 0.5, 0.5, 0.5, 1e6];
        assert_eq!(solve(&m1, 3, 3).unwrap(), vec![(0, 2), (1, 0), (2, 1)]);

        // All-equal 3x3 returns diagonal [(0, 0), (1, 1), (2, 2)].
        let m2 = [0.5; 9];
        assert_eq!(solve(&m2, 3, 3).unwrap(), vec![(0, 0), (1, 1), (2, 2)]);

        // 4x4 diagonal blocked returns [(0, 1), (1, 0), (2, 3), (3, 2)].
        #[rustfmt::skip]
        let m4 = [
            1e6, 1.0, 1.0, 1.0,
            1.0, 1e6, 1.0, 1.0,
            1.0, 1.0, 1e6, 1.0,
            1.0, 1.0, 1.0, 1e6,
        ];
        assert_eq!(
            solve(&m4, 4, 4).unwrap(),
            vec![(0, 1), (1, 0), (2, 3), (3, 2)]
        );
    }

    #[test]
    fn rectangular_n_gt_m_and_n_lt_m() {
        // 3x2 all equal -> [(0, 0), (1, 1)]
        let m3x2 = [0.5; 6];
        assert_eq!(solve(&m3x2, 3, 2).unwrap(), vec![(0, 0), (1, 1)]);

        // 2x3 all equal -> [(0, 0), (1, 1)]
        let m2x3 = [0.5; 6];
        assert_eq!(solve(&m2x3, 2, 3).unwrap(), vec![(0, 0), (1, 1)]);

        // 4x2 with clear optimum on rows 1 and 3
        #[rustfmt::skip]
        let m4x2 = [
            10.0, 10.0,
            0.2, 5.0,
            10.0, 10.0,
            5.0, 0.1,
        ];
        assert_eq!(solve(&m4x2, 4, 2).unwrap(), vec![(1, 0), (3, 1)]);

        // 2x4 with clear optimum on cols 2 and 0
        #[rustfmt::skip]
        let m2x4 = [
            10.0, 10.0, 0.1, 10.0,
            0.2, 10.0, 10.0, 10.0,
        ];
        assert_eq!(solve(&m2x4, 2, 4).unwrap(), vec![(0, 2), (1, 0)]);
    }

    #[test]
    fn large_finite_costs_are_supported() {
        let m = [1e6, 0.25, 0.75, 1e6];
        assert_eq!(solve(&m, 2, 2).unwrap(), vec![(0, 1), (1, 0)]);
    }
}
