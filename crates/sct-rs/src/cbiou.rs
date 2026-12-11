//! Buffered IoU (C-BIoU), Size-Ratio Guard, and finite Hungarian matching.

use crate::lsap;

pub type MatchOutput = (Vec<(usize, usize)>, Vec<usize>, Vec<usize>);

pub const DISALLOWED_COST: f64 = 1e6;
pub const MIN_RATIO_SIZE: f64 = 1e-3;
pub const LARGE_SIDE_THRESHOLD: f64 = 1e150;

pub fn validate_beta(beta: f64) -> Result<f64, String> {
    if !beta.is_finite() {
        return Err(format!("beta must be finite, got {beta}"));
    }
    if beta < 0.0 {
        return Err(format!("beta must be >= 0.0, got {beta}"));
    }
    Ok(beta)
}

pub fn validate_min_biou(min_biou: f64) -> Result<f64, String> {
    if !min_biou.is_finite() {
        return Err(format!("min_biou must be finite, got {min_biou}"));
    }
    if min_biou <= 0.0 || min_biou > 1.0 {
        return Err(format!("min_biou must be in (0.0, 1.0], got {min_biou}"));
    }
    Ok(min_biou)
}

pub fn validate_size_ratio_max(size_ratio_max: Option<f64>) -> Result<Option<f64>, String> {
    match size_ratio_max {
        None => Ok(None),
        Some(v) => {
            if !v.is_finite() {
                return Err(format!("size_ratio_max must be finite, got {v}"));
            }
            if v <= 0.0 {
                Ok(None)
            } else if v < 1.0 {
                Err(format!(
                    "size_ratio_max must be None, <= 0.0, or >= 1.0, got {v}"
                ))
            } else {
                Ok(Some(v))
            }
        }
    }
}

pub fn validate_boxes_slice(boxes: &[[f64; 4]], name: &str) -> Result<(), String> {
    for b in boxes {
        if !b.iter().all(|v| v.is_finite()) {
            return Err(format!("{name} must contain only finite coordinates"));
        }
    }
    Ok(())
}

#[inline]
fn max_abs_coord(boxes: &[[f64; 4]]) -> f64 {
    let mut m = 0.0_f64;
    for b in boxes {
        for &v in b {
            let av = v.abs();
            if av > m {
                m = av;
            }
        }
    }
    m
}

#[inline]
fn expand_box(b: [f64; 4], beta: f64) -> [f64; 4] {
    if beta == 0.0 {
        return b;
    }
    let w = (b[2] - b[0]).max(0.0);
    let h = (b[3] - b[1]).max(0.0);
    let xc = b[0] + 0.5 * (b[2] - b[0]);
    let yc = b[1] + 0.5 * (b[3] - b[1]);
    let half_w = 0.5 * w * (1.0 + beta);
    let half_h = 0.5 * h * (1.0 + beta);
    [xc - half_w, yc - half_h, xc + half_w, yc + half_h]
}

#[inline]
fn iou_single(a: [f64; 4], b: [f64; 4]) -> f64 {
    let w_a = (a[2] - a[0]).max(0.0);
    let h_a = (a[3] - a[1]).max(0.0);
    let w_b = (b[2] - b[0]).max(0.0);
    let h_b = (b[3] - b[1]).max(0.0);
    let area_a = w_a * h_a;
    let area_b = w_b * h_b;

    let inter_w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let inter_h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = inter_w * inter_h;
    let union = area_a + area_b - inter;
    if union > 0.0 {
        (inter / union).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn expand_scaled_axis(c1: f64, c2: f64, beta: f64) -> (f64, f64) {
    if beta == 0.0 {
        return (c1, c2);
    }
    let dx = c2 - c1;
    let w = dx.max(0.0);
    let mut center = c1 + 0.5 * dx;
    let half_w = if beta > LARGE_SIDE_THRESHOLD {
        let inv_b = 1.0 / (1.0 + beta);
        center *= inv_b;
        0.5 * w
    } else {
        0.5 * w * (1.0 + beta)
    };
    (center - half_w, center + half_w)
}

fn pairwise_iou_extreme(boxes_a: &[[f64; 4]], boxes_b: &[[f64; 4]], beta: f64) -> Vec<f64> {
    let n = boxes_a.len();
    let m = boxes_b.len();
    let mut out = vec![0.0_f64; n * m];
    for (i, a) in boxes_a.iter().enumerate() {
        let abs_xa = a[0].abs().max(a[2].abs());
        let abs_ya = a[1].abs().max(a[3].abs());
        for (j, b) in boxes_b.iter().enumerate() {
            let abs_xb = b[0].abs().max(b[2].abs());
            let abs_yb = b[1].abs().max(b[3].abs());
            let max_x = abs_xa.max(abs_xb);
            let max_y = abs_ya.max(abs_yb);
            let scale_x = if max_x > LARGE_SIDE_THRESHOLD {
                max_x
            } else {
                1.0
            };
            let scale_y = if max_y > LARGE_SIDE_THRESHOLD {
                max_y
            } else {
                1.0
            };

            let (ax1, ax2) = expand_scaled_axis(a[0] / scale_x, a[2] / scale_x, beta);
            let (bx1, bx2) = expand_scaled_axis(b[0] / scale_x, b[2] / scale_x, beta);
            let (ay1, ay2) = expand_scaled_axis(a[1] / scale_y, a[3] / scale_y, beta);
            let (by1, by2) = expand_scaled_axis(b[1] / scale_y, b[3] / scale_y, beta);
            out[i * m + j] = iou_single([ax1, ay1, ax2, ay2], [bx1, by1, bx2, by2]);
        }
    }
    out
}

pub(crate) fn compute_biou_core(boxes_a: &[[f64; 4]], boxes_b: &[[f64; 4]], beta: f64) -> Vec<f64> {
    let n = boxes_a.len();
    let m = boxes_b.len();
    if n == 0 || m == 0 {
        return Vec::new();
    }
    let max_coord = max_abs_coord(boxes_a).max(max_abs_coord(boxes_b));
    if max_coord > LARGE_SIDE_THRESHOLD
        || (beta > 0.0 && max_coord > LARGE_SIDE_THRESHOLD / (1.0 + beta))
    {
        return pairwise_iou_extreme(boxes_a, boxes_b, beta);
    }

    let exp_a: Vec<[f64; 4]> = boxes_a.iter().map(|&b| expand_box(b, beta)).collect();
    let exp_b: Vec<[f64; 4]> = boxes_b.iter().map(|&b| expand_box(b, beta)).collect();
    let mut out = vec![0.0_f64; n * m];
    for (i, &a) in exp_a.iter().enumerate() {
        let row_offset = i * m;
        for (j, &b) in exp_b.iter().enumerate() {
            out[row_offset + j] = iou_single(a, b);
        }
    }
    out
}

pub(crate) fn size_ratio_rejection_core(
    boxes_a: &[[f64; 4]],
    boxes_b: &[[f64; 4]],
    ratio_limit: f64,
) -> Vec<bool> {
    let n = boxes_a.len();
    let m = boxes_b.len();
    if n == 0 || m == 0 {
        return Vec::new();
    }

    let extreme = max_abs_coord(boxes_a) > LARGE_SIDE_THRESHOLD
        || max_abs_coord(boxes_b) > LARGE_SIDE_THRESHOLD;

    let mut out = vec![false; n * m];
    if extreme {
        let min_half = 0.5 * MIN_RATIO_SIZE;
        for (i, a) in boxes_a.iter().enumerate() {
            let wa_s = (0.5 * a[2] - 0.5 * a[0]).max(0.0).max(min_half);
            let ha_s = (0.5 * a[3] - 0.5 * a[1]).max(0.0).max(min_half);
            let row_offset = i * m;
            for (j, b) in boxes_b.iter().enumerate() {
                let wb_s = (0.5 * b[2] - 0.5 * b[0]).max(0.0).max(min_half);
                let hb_s = (0.5 * b[3] - 0.5 * b[1]).max(0.0).max(min_half);
                out[row_offset + j] = (wa_s / ratio_limit > wb_s)
                    || (wb_s / ratio_limit > wa_s)
                    || (ha_s / ratio_limit > hb_s)
                    || (hb_s / ratio_limit > ha_s);
            }
        }
    } else {
        for (i, a) in boxes_a.iter().enumerate() {
            let wa_safe = (a[2] - a[0]).max(0.0).max(MIN_RATIO_SIZE);
            let ha_safe = (a[3] - a[1]).max(0.0).max(MIN_RATIO_SIZE);
            let row_offset = i * m;
            for (j, b) in boxes_b.iter().enumerate() {
                let wb_safe = (b[2] - b[0]).max(0.0).max(MIN_RATIO_SIZE);
                let hb_safe = (b[3] - b[1]).max(0.0).max(MIN_RATIO_SIZE);
                let w_ratio = (wa_safe / wb_safe).max(wb_safe / wa_safe);
                let h_ratio = (ha_safe / hb_safe).max(hb_safe / ha_safe);
                out[row_offset + j] = (w_ratio > ratio_limit) || (h_ratio > ratio_limit);
            }
        }
    }
    out
}

pub fn compute_iou_matrix(boxes_a: &[[f64; 4]], boxes_b: &[[f64; 4]]) -> Result<Vec<f64>, String> {
    compute_biou_matrix(boxes_a, boxes_b, 0.0)
}

pub fn compute_biou_matrix(
    boxes_a: &[[f64; 4]],
    boxes_b: &[[f64; 4]],
    beta: f64,
) -> Result<Vec<f64>, String> {
    validate_boxes_slice(boxes_a, "boxes_a")?;
    validate_boxes_slice(boxes_b, "boxes_b")?;
    let beta_val = validate_beta(beta)?;
    Ok(compute_biou_core(boxes_a, boxes_b, beta_val))
}

pub fn compute_size_ratio_rejection(
    boxes_a: &[[f64; 4]],
    boxes_b: &[[f64; 4]],
    size_ratio_max: Option<f64>,
) -> Result<Vec<bool>, String> {
    validate_boxes_slice(boxes_a, "boxes_a")?;
    validate_boxes_slice(boxes_b, "boxes_b")?;
    let ratio_limit = validate_size_ratio_max(size_ratio_max)?;
    let n = boxes_a.len();
    let m = boxes_b.len();
    match ratio_limit {
        None => Ok(vec![false; n * m]),
        Some(limit) => {
            if n == 0 || m == 0 {
                Ok(Vec::new())
            } else {
                Ok(size_ratio_rejection_core(boxes_a, boxes_b, limit))
            }
        }
    }
}

pub fn linear_match(
    boxes_a: &[[f64; 4]],
    boxes_b: &[[f64; 4]],
    beta: f64,
    min_biou: f64,
    size_ratio_max: Option<f64>,
) -> Result<MatchOutput, String> {
    validate_boxes_slice(boxes_a, "boxes_a")?;
    validate_boxes_slice(boxes_b, "boxes_b")?;
    let beta_val = validate_beta(beta)?;
    let min_biou_val = validate_min_biou(min_biou)?;
    let ratio_limit = validate_size_ratio_max(size_ratio_max)?;

    let n = boxes_a.len();
    let m = boxes_b.len();
    if n == 0 || m == 0 {
        return Ok((Vec::new(), (0..n).collect(), (0..m).collect()));
    }

    let biou = compute_biou_core(boxes_a, boxes_b, beta_val);
    let size_rejected = match ratio_limit {
        Some(limit) => size_ratio_rejection_core(boxes_a, boxes_b, limit),
        None => vec![false; n * m],
    };

    let mut invalid_mask = vec![false; n * m];
    let mut cost = vec![0.0_f64; n * m];
    for idx in 0..(n * m) {
        let b_val = biou[idx];
        let invalid = b_val <= 0.0 || b_val < min_biou_val || size_rejected[idx];
        invalid_mask[idx] = invalid;
        cost[idx] = if invalid {
            DISALLOWED_COST
        } else {
            1.0 - b_val
        };
    }

    let pairs = lsap::solve(&cost, n, m)?;
    let mut matched = Vec::with_capacity(pairs.len());
    let mut row_matched = vec![false; n];
    let mut col_matched = vec![false; m];
    for (r, c) in pairs {
        if !invalid_mask[r * m + c] {
            matched.push((r, c));
            row_matched[r] = true;
            col_matched[c] = true;
        }
    }

    let unmatched_rows: Vec<usize> = (0..n).filter(|&r| !row_matched[r]).collect();
    let unmatched_cols: Vec<usize> = (0..m).filter(|&c| !col_matched[c]).collect();
    Ok((matched, unmatched_rows, unmatched_cols))
}

#[cfg(test)]
mod tests {
    use super::{
        compute_biou_matrix, compute_iou_matrix, compute_size_ratio_rejection, linear_match,
    };

    #[test]
    fn biou_preserves_center_and_links_disjoint_boxes() {
        let a = [[0.0, 0.0, 20.0, 20.0]];
        let b = [[32.0, 0.0, 52.0, 20.0]];
        let iou = compute_iou_matrix(&a, &b).unwrap();
        assert!((iou[0] - 0.0).abs() < 1e-12);

        let biou = compute_biou_matrix(&a, &b, 0.85).unwrap();
        assert!((biou[0] - (5.0 / 69.0)).abs() < 1e-12);

        // Negative coordinate symmetry without boundary clipping
        let b_neg = [[-24.0, 0.0, -4.0, 20.0]];
        let b_pos = [[24.0, 0.0, 44.0, 20.0]];
        let biou_neg = compute_biou_matrix(&a, &b_neg, 0.85).unwrap()[0];
        let biou_pos = compute_biou_matrix(&a, &b_pos, 0.85).unwrap()[0];
        assert!((biou_neg - biou_pos).abs() < 1e-12);
    }

    #[test]
    fn biou_handles_zero_area_inverted_and_extreme_coords() {
        let degen = [[10.0, 10.0, 10.0, 30.0], [30.0, 30.0, 10.0, 10.0]];
        let valid = [[0.0, 0.0, 50.0, 50.0]];
        let res = compute_biou_matrix(&degen, &valid, 0.85).unwrap();
        assert_eq!(res, vec![0.0, 0.0]);

        // Extreme coordinates > 1e150 must not overflow to NaN/Inf
        let ext_a = [[0.0, 0.0, 2e150, 2e150]];
        let ext_b = [[1e150, 0.0, 3e150, 2e150]];
        let ext_iou = compute_iou_matrix(&ext_a, &ext_b).unwrap();
        assert!(ext_iou[0].is_finite());
        assert!((ext_iou[0] - (1.0 / 3.0)).abs() < 1e-12);

        let ext_biou = compute_biou_matrix(&ext_a, &ext_b, 0.85).unwrap();
        assert!(ext_biou[0].is_finite());
        assert!(ext_biou[0] > 0.0);
    }

    #[test]
    fn size_ratio_guard_respects_threshold_and_extreme_coords() {
        let a = [[0.0, 0.0, 20.0, 20.0]];
        let b_reject = [[-20.0, 0.0, 40.0, 20.0]]; // 60x20 -> ratio 3.0 > 2.5
        let b_allow = [[-15.0, 0.0, 35.0, 20.0]]; // 50x20 -> ratio 2.5 <= 2.5
        assert_eq!(
            compute_size_ratio_rejection(&a, &b_reject, Some(2.5)).unwrap(),
            vec![true]
        );
        assert_eq!(
            compute_size_ratio_rejection(&a, &b_allow, Some(2.5)).unwrap(),
            vec![false]
        );
        assert_eq!(
            compute_size_ratio_rejection(&a, &b_reject, None).unwrap(),
            vec![false]
        );
    }

    #[test]
    fn linear_match_filters_disallowed_and_sorts_outputs() {
        let a = [
            [0.0, 0.0, 20.0, 20.0],
            [100.0, 100.0, 120.0, 120.0],
            [200.0, 200.0, 220.0, 220.0],
        ];
        let b = [
            [202.0, 200.0, 222.0, 220.0],     // matches row 2
            [1000.0, 1000.0, 1020.0, 1020.0], // unmatched
            [2.0, 0.0, 22.0, 20.0],           // matches row 0
        ];
        let (matched, unm_r, unm_c) = linear_match(&a, &b, 0.0, 0.2, Some(2.5)).unwrap();
        assert_eq!(matched, vec![(0, 2), (2, 0)]);
        assert_eq!(unm_r, vec![1]);
        assert_eq!(unm_c, vec![1]);
    }
}
