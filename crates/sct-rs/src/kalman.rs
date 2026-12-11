//! Scale-proportional 8-state NSA Kalman filter and affine state warp.

pub type BboxAndFoot = ((f64, f64, f64, f64), (f64, f64));
pub type StatePair = ([f64; 8], [[f64; 8]; 8]);

pub const MIN_BOX_SIZE: f64 = 1.0;
pub const MIN_NSA_CONF: f64 = 1e-3;
pub const SOLVE_REG_EPS: f64 = 1e-6;
pub const MIN_WARP_DET: f64 = 1e-6;
pub const IDENTITY_WARP_ATOL: f64 = 1e-7;
pub const LU_PIVOT_EPS: f64 = 1e-12;

#[derive(Debug, Clone)]
pub struct KalmanConfig {
    pub use_nsa_kalman: bool,
    pub nsa_alpha_min: f64,
    pub nsa_alpha_max: f64,
    pub coasting_velocity_damping: f64,
    pub sigma_p: f64,
    pub sigma_s: f64,
    pub sigma_qp: f64,
    pub sigma_qs: f64,
    pub sigma_qv: f64,
    pub sigma_qvs: f64,
}

impl Default for KalmanConfig {
    fn default() -> Self {
        Self {
            use_nsa_kalman: true,
            nsa_alpha_min: 0.15,
            nsa_alpha_max: 4.0,
            coasting_velocity_damping: 0.5,
            sigma_p: 0.05,
            sigma_s: 0.05,
            sigma_qp: 0.05,
            sigma_qs: 0.05,
            sigma_qv: 0.00625,
            sigma_qvs: 0.00625,
        }
    }
}

impl KalmanConfig {
    pub fn validate(&self) -> Result<(), String> {
        let check_pos = |val: f64, name: &str, allow_zero: bool| -> Result<(), String> {
            if !val.is_finite() {
                return Err(format!("{name} must be finite, got {val}"));
            }
            if allow_zero {
                if val < 0.0 {
                    return Err(format!("{name} must be >= 0.0, got {val}"));
                }
            } else if val <= 0.0 {
                return Err(format!("{name} must be > 0.0, got {val}"));
            }
            Ok(())
        };

        check_pos(self.nsa_alpha_min, "nsa_alpha_min", false)?;
        check_pos(self.nsa_alpha_max, "nsa_alpha_max", false)?;
        if self.nsa_alpha_max < self.nsa_alpha_min {
            return Err(format!(
                "nsa_alpha_max ({}) must be >= nsa_alpha_min ({})",
                self.nsa_alpha_max, self.nsa_alpha_min
            ));
        }
        check_pos(
            self.coasting_velocity_damping,
            "coasting_velocity_damping",
            false,
        )?;
        if self.coasting_velocity_damping > 1.0 {
            return Err(format!(
                "coasting_velocity_damping must be in (0.0, 1.0], got {}",
                self.coasting_velocity_damping
            ));
        }
        check_pos(self.sigma_p, "sigma_p", false)?;
        check_pos(self.sigma_s, "sigma_s", false)?;
        check_pos(self.sigma_qp, "sigma_qp", true)?;
        check_pos(self.sigma_qs, "sigma_qs", true)?;
        check_pos(self.sigma_qv, "sigma_qv", true)?;
        check_pos(self.sigma_qvs, "sigma_qvs", true)?;
        Ok(())
    }
}

pub fn validate_damping(val: f64) -> Result<f64, String> {
    if !val.is_finite() {
        return Err(format!(
            "coasting_velocity_damping must be finite, got {val}"
        ));
    }
    if val <= 0.0 || val > 1.0 {
        return Err(format!(
            "coasting_velocity_damping must be in (0.0, 1.0], got {val}"
        ));
    }
    Ok(val)
}

#[inline]
pub fn clamp_state_dimensions(mut state: [f64; 8]) -> [f64; 8] {
    for &(size_idx, vel_idx) in &[(2_usize, 6_usize), (3_usize, 7_usize)] {
        if state[size_idx] <= MIN_BOX_SIZE {
            state[size_idx] = MIN_BOX_SIZE;
            // Normalize IEEE -0.0 -> +0.0 identically to Python `max(0.0, state[vel_idx])`.
            state[vel_idx] = if state[vel_idx] <= 0.0 {
                0.0
            } else {
                state[vel_idx]
            };
        }
    }
    state
}

#[inline]
pub fn symmetrize(cov: [[f64; 8]; 8]) -> [[f64; 8]; 8] {
    let mut out = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        out[i][i] = cov[i][i];
        for j in (i + 1)..8 {
            let v = 0.5 * (cov[i][j] + cov[j][i]);
            out[i][j] = v;
            out[j][i] = v;
        }
    }
    out
}

#[inline]
fn matmul8(a: &[[f64; 8]; 8], b: &[[f64; 8]; 8]) -> [[f64; 8]; 8] {
    let mut out = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        for k in 0..8 {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..8 {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

#[inline]
fn matmul8_nt(a: &[[f64; 8]; 8], b: &[[f64; 8]; 8]) -> [[f64; 8]; 8] {
    // Computes a @ b^T
    let mut out = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        for j in 0..8 {
            let mut sum = 0.0_f64;
            for k in 0..8 {
                sum += a[i][k] * b[j][k];
            }
            out[i][j] = sum;
        }
    }
    out
}

/// 4x4 Gaussian Elimination with Partial Pivoting solving `a * X = rhs` where `rhs` is 4x8.
fn lu_solve_4x4(mut a: [[f64; 4]; 4], mut rhs: [[f64; 8]; 4]) -> Option<[[f64; 8]; 4]> {
    for col in 0..4 {
        let mut pivot_row = col;
        let mut max_abs = a[col][col].abs();
        for (row, r_slice) in a.iter().enumerate().skip(col + 1) {
            let val = r_slice[col].abs();
            if val > max_abs {
                max_abs = val;
                pivot_row = row;
            }
        }
        if !max_abs.is_finite() || max_abs < LU_PIVOT_EPS {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            rhs.swap(col, pivot_row);
        }

        let inv_pivot = 1.0 / a[col][col];
        for row in (col + 1)..4 {
            let factor = a[row][col] * inv_pivot;
            if factor == 0.0 {
                continue;
            }
            a[row][col] = 0.0;
            for k in (col + 1)..4 {
                a[row][k] -= factor * a[col][k];
            }
            for k in 0..8 {
                rhs[row][k] -= factor * rhs[col][k];
            }
        }
    }

    // Back-substitution
    let mut sol = [[0.0_f64; 8]; 4];
    for row in (0..4).rev() {
        let diag = a[row][row];
        if !diag.is_finite() || diag.abs() < LU_PIVOT_EPS {
            return None;
        }
        let inv_diag = 1.0 / diag;
        for c in 0..8 {
            let mut sum = rhs[row][c];
            for k in (row + 1)..4 {
                sum -= a[row][k] * sol[k][c];
            }
            sol[row][c] = sum * inv_diag;
        }
    }
    Some(sol)
}

/// 4x4 one-sided Hestenes Jacobi SVD pseudoinverse `pinv(A) * rhs`.
fn jacobi_svd_pinv_solve_4x4(a: [[f64; 4]; 4], rhs: [[f64; 8]; 4]) -> [[f64; 8]; 4] {
    // Decompose A = U * diag(sigma) * V^T via A * V = U_unnorm
    let mut u_cols = [[0.0_f64; 4]; 4]; // u_cols[col][row]
    for r in 0..4 {
        for c in 0..4 {
            u_cols[c][r] = a[r][c];
        }
    }
    let mut v_cols = [[0.0_f64; 4]; 4];
    for (i, row) in v_cols.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _sweep in 0..30 {
        let mut converged = true;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let mut alpha = 0.0_f64;
                let mut beta = 0.0_f64;
                let mut gamma = 0.0_f64;
                for r in 0..4 {
                    alpha += u_cols[p][r] * u_cols[p][r];
                    beta += u_cols[q][r] * u_cols[q][r];
                    gamma += u_cols[p][r] * u_cols[q][r];
                }
                let denom = (alpha * beta).sqrt();
                if denom == 0.0 || gamma.abs() <= 1e-15 * denom {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = 1.0_f64.copysign(zeta) / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for r in 0..4 {
                    let up = u_cols[p][r];
                    let uq = u_cols[q][r];
                    u_cols[p][r] = c * up - s * uq;
                    u_cols[q][r] = s * up + c * uq;

                    let vp = v_cols[p][r];
                    let vq = v_cols[q][r];
                    v_cols[p][r] = c * vp - s * vq;
                    v_cols[q][r] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut sigma = [0.0_f64; 4];
    let mut sigma_max = 0.0_f64;
    for j in 0..4 {
        let norm2: f64 = u_cols[j].iter().map(|v| v * v).sum();
        let s_val = norm2.sqrt();
        sigma[j] = s_val;
        if s_val > sigma_max {
            sigma_max = s_val;
        }
        if s_val > 0.0 {
            let inv = 1.0 / s_val;
            for entry in &mut u_cols[j] {
                *entry *= inv;
            }
        }
    }

    let cutoff = 1e-15 * 4.0 * sigma_max;
    let mut pinv = [[0.0_f64; 4]; 4];
    for k in 0..4 {
        if sigma[k] > cutoff {
            let inv_s = 1.0 / sigma[k];
            for i in 0..4 {
                for j in 0..4 {
                    pinv[i][j] += v_cols[k][i] * inv_s * u_cols[k][j];
                }
            }
        }
    }

    let mut out = [[0.0_f64; 8]; 4];
    for i in 0..4 {
        for c in 0..8 {
            let mut sum = 0.0_f64;
            for k in 0..4 {
                sum += pinv[i][k] * rhs[k][c];
            }
            out[i][c] = sum;
        }
    }
    out
}

fn transpose4(m: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut t = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            t[i][j] = m[j][i];
        }
    }
    t
}

/// Solve `K = (P H^T) S^{-1}` via `S^T K^T = H P^T` with LU -> reg LU -> Jacobi SVD pinv.
fn solve_kalman_gain(s_mat: [[f64; 4]; 4], rhs: [[f64; 8]; 4]) -> [[f64; 4]; 8] {
    let s_t = transpose4(s_mat);
    let kt = if let Some(sol) = lu_solve_4x4(s_t, rhs) {
        sol
    } else {
        let mut s_reg = s_mat;
        for (i, row) in s_reg.iter_mut().enumerate() {
            row[i] += SOLVE_REG_EPS;
        }
        let s_reg_t = transpose4(s_reg);
        lu_solve_4x4(s_reg_t, rhs).unwrap_or_else(|| jacobi_svd_pinv_solve_4x4(s_t, rhs))
    };

    let mut k_mat = [[0.0_f64; 4]; 8];
    for i in 0..8 {
        for j in 0..4 {
            k_mat[i][j] = kt[j][i];
        }
    }
    k_mat
}

#[derive(Debug, Clone)]
pub struct KalmanEngine {
    pub config: KalmanConfig,
}

impl KalmanEngine {
    pub fn new(config: KalmanConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self { config })
    }

    fn state_cov_diag(
        &self,
        w: f64,
        h: f64,
        pos_scale: f64,
        vel_scale: f64,
    ) -> Result<[[f64; 8]; 8], String> {
        let w_safe = w.max(MIN_BOX_SIZE);
        let h_safe = h.max(MIN_BOX_SIZE);
        let cfg = &self.config;
        let std = [
            pos_scale * cfg.sigma_qp * w_safe,
            pos_scale * cfg.sigma_qp * h_safe,
            pos_scale * cfg.sigma_qs * w_safe,
            pos_scale * cfg.sigma_qs * h_safe,
            vel_scale * cfg.sigma_qv * w_safe,
            vel_scale * cfg.sigma_qv * h_safe,
            vel_scale * cfg.sigma_qvs * w_safe,
            vel_scale * cfg.sigma_qvs * h_safe,
        ];
        let mut cov = [[0.0_f64; 8]; 8];
        for i in 0..8 {
            let v = std[i] * std[i];
            if !v.is_finite() {
                return Err(format!(
                    "State covariance variance overflowed to non-finite values for w={w}, h={h}"
                ));
            }
            cov[i][i] = v;
        }
        Ok(cov)
    }

    pub fn initiate(&self, z: [f64; 4]) -> Result<([f64; 8], [[f64; 8]; 8]), String> {
        if !z.iter().all(|v| v.is_finite()) {
            return Err("z_xc_yc_w_h must contain only finite values".to_string());
        }
        let w = z[2].max(MIN_BOX_SIZE);
        let h = z[3].max(MIN_BOX_SIZE);
        let mean = [z[0], z[1], w, h, 0.0, 0.0, 0.0, 0.0];
        let cov = self.state_cov_diag(w, h, 2.0, 10.0)?;
        Ok((mean, cov))
    }

    pub fn predict(
        &self,
        mean: [f64; 8],
        cov: [[f64; 8]; 8],
        is_lost: bool,
        coasting_velocity_damping: Option<f64>,
    ) -> Result<([f64; 8], [[f64; 8]; 8]), String> {
        if !mean.iter().all(|v| v.is_finite()) {
            return Err("mean must contain only finite values".to_string());
        }
        if !cov.iter().flatten().all(|v| v.is_finite()) {
            return Err("cov must contain only finite values".to_string());
        }
        let damping = match coasting_velocity_damping {
            None => self.config.coasting_velocity_damping,
            Some(d) => validate_damping(d)?,
        };

        // Evaluate Q on pre-predict (w_{k-1}, h_{k-1}).
        let q_mat = self.state_cov_diag(mean[2], mean[3], 1.0, 1.0)?;

        let mut x_in = mean;
        if is_lost {
            x_in[6] *= damping;
            x_in[7] *= damping;
        }

        let x_pred_raw = [
            x_in[0] + x_in[4],
            x_in[1] + x_in[5],
            x_in[2] + x_in[6],
            x_in[3] + x_in[7],
            x_in[4],
            x_in[5],
            x_in[6],
            x_in[7],
        ];
        let x_pred = clamp_state_dimensions(x_pred_raw);

        // Compute F @ cov @ F^T + Q_mat where F = [[I4, I4], [0, I4]]
        let mut fpft_plus_q = [[0.0_f64; 8]; 8];
        for i in 0..4 {
            for j in 0..4 {
                fpft_plus_q[i][j] = cov[i][j] + cov[i + 4][j] + cov[i][j + 4] + cov[i + 4][j + 4];
                fpft_plus_q[i][j + 4] = cov[i][j + 4] + cov[i + 4][j + 4];
                fpft_plus_q[i + 4][j] = cov[i + 4][j] + cov[i + 4][j + 4];
                fpft_plus_q[i + 4][j + 4] = cov[i + 4][j + 4];
            }
        }
        for i in 0..8 {
            fpft_plus_q[i][i] += q_mat[i][i];
        }

        Ok((x_pred, symmetrize(fpft_plus_q)))
    }

    pub fn update(
        &self,
        mean: [f64; 8],
        cov: [[f64; 8]; 8],
        z: [f64; 4],
        conf: f64,
    ) -> Result<([f64; 8], [[f64; 8]; 8]), String> {
        if !mean.iter().all(|v| v.is_finite()) {
            return Err("mean must contain only finite values".to_string());
        }
        if !cov.iter().flatten().all(|v| v.is_finite()) {
            return Err("cov must contain only finite values".to_string());
        }
        if !z.iter().all(|v| v.is_finite()) {
            return Err("z_xc_yc_w_h must contain only finite values".to_string());
        }
        if !conf.is_finite() {
            return Err(format!("conf must be finite, got {conf}"));
        }

        let w_prior = mean[2].max(MIN_BOX_SIZE);
        let h_prior = mean[3].max(MIN_BOX_SIZE);
        let cfg = &self.config;
        let r_std = [
            cfg.sigma_p * w_prior,
            cfg.sigma_p * h_prior,
            cfg.sigma_s * w_prior,
            cfg.sigma_s * h_prior,
        ];
        let mut r_diag = [
            r_std[0] * r_std[0],
            r_std[1] * r_std[1],
            r_std[2] * r_std[2],
            r_std[3] * r_std[3],
        ];
        if cfg.use_nsa_kalman {
            let c = conf.clamp(MIN_NSA_CONF, 1.0);
            let alpha = ((1.0 - c) / c).clamp(cfg.nsa_alpha_min, cfg.nsa_alpha_max);
            for v in &mut r_diag {
                *v *= alpha;
            }
        }

        let mut s_mat = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                s_mat[i][j] = cov[i][j];
            }
            s_mat[i][i] += r_diag[i];
        }

        let mut rhs = [[0.0_f64; 8]; 4];
        for i in 0..4 {
            for j in 0..8 {
                rhs[i][j] = cov[j][i];
            }
        }

        let k_mat = solve_kalman_gain(s_mat, rhs);

        let innov = [
            z[0] - mean[0],
            z[1] - mean[1],
            z[2] - mean[2],
            z[3] - mean[3],
        ];
        let mut x_post_raw = mean;
        for i in 0..8 {
            for j in 0..4 {
                x_post_raw[i] += k_mat[i][j] * innov[j];
            }
        }
        let x_post = clamp_state_dimensions(x_post_raw);

        let mut i_kh = [[0.0_f64; 8]; 8];
        for i in 0..8 {
            i_kh[i][i] = 1.0;
            for j in 0..4 {
                i_kh[i][j] -= k_mat[i][j];
            }
        }

        let tmp = matmul8(&i_kh, &cov);
        let mut p_post = matmul8_nt(&tmp, &i_kh);
        for i in 0..8 {
            for j in 0..8 {
                let mut krk = 0.0_f64;
                for k in 0..4 {
                    krk += k_mat[i][k] * r_diag[k] * k_mat[j][k];
                }
                p_post[i][j] += krk;
            }
        }
        Ok((x_post, symmetrize(p_post)))
    }
}

pub fn warp_kalman_state(
    mean: [f64; 8],
    cov: [[f64; 8]; 8],
    warp_matrix: [[f64; 3]; 2],
) -> Result<([f64; 8], [[f64; 8]; 8]), String> {
    if !mean.iter().all(|v| v.is_finite()) {
        return Err("mean must contain only finite values".to_string());
    }
    if !cov.iter().flatten().all(|v| v.is_finite()) {
        return Err("cov must contain only finite values".to_string());
    }
    if !warp_matrix.iter().flatten().all(|v| v.is_finite()) {
        return Err("warp_matrix must contain only finite values".to_string());
    }

    let det_a = warp_matrix[0][0] * warp_matrix[1][1] - warp_matrix[0][1] * warp_matrix[1][0];
    if !det_a.is_finite() || det_a <= MIN_WARP_DET {
        return Err(format!(
            "warp_matrix linear part must have det(A) > {MIN_WARP_DET}, got {det_a}"
        ));
    }

    let id_warp = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mut max_diff = 0.0_f64;
    for r in 0..2 {
        for c in 0..3 {
            let d = (warp_matrix[r][c] - id_warp[r][c]).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
    }
    if max_diff < IDENTITY_WARP_ATOL {
        return Ok((clamp_state_dimensions(mean), symmetrize(cov)));
    }

    let scale = det_a.sqrt();
    let mut g_mat = [[0.0_f64; 8]; 8];
    g_mat[0][0] = warp_matrix[0][0];
    g_mat[0][1] = warp_matrix[0][1];
    g_mat[1][0] = warp_matrix[1][0];
    g_mat[1][1] = warp_matrix[1][1];
    g_mat[2][2] = scale;
    g_mat[3][3] = scale;
    g_mat[4][4] = warp_matrix[0][0];
    g_mat[4][5] = warp_matrix[0][1];
    g_mat[5][4] = warp_matrix[1][0];
    g_mat[5][5] = warp_matrix[1][1];
    g_mat[6][6] = scale;
    g_mat[7][7] = scale;

    let mut x_warped_raw = [0.0_f64; 8];
    for i in 0..8 {
        let mut s = 0.0_f64;
        for j in 0..8 {
            s += g_mat[i][j] * mean[j];
        }
        x_warped_raw[i] = s;
    }
    x_warped_raw[0] += warp_matrix[0][2];
    x_warped_raw[1] += warp_matrix[1][2];

    let x_warped = clamp_state_dimensions(x_warped_raw);
    let tmp = matmul8(&g_mat, &cov);
    let p_warped = symmetrize(matmul8_nt(&tmp, &g_mat));
    Ok((x_warped, p_warped))
}

pub fn mean_to_xyxy(mean: [f64; 8]) -> Result<[f64; 4], String> {
    if !mean.iter().all(|v| v.is_finite()) {
        return Err("mean must contain only finite values".to_string());
    }
    let xc = mean[0];
    let yc = mean[1];
    let hw = 0.5 * mean[2];
    let hh = 0.5 * mean[3];
    Ok([xc - hw, yc - hh, xc + hw, yc + hh])
}

pub fn mean_to_bbox_xywh_and_foot(mean: [f64; 8]) -> Result<BboxAndFoot, String> {
    if !mean.iter().all(|v| v.is_finite()) {
        return Err("mean must contain only finite values".to_string());
    }
    let xc = mean[0];
    let yc = mean[1];
    let w = mean[2];
    let h = mean[3];
    Ok(((xc - 0.5 * w, yc - 0.5 * h, w, h), (xc, yc + 0.5 * h)))
}

#[cfg(test)]
mod tests {
    use super::{clamp_state_dimensions, warp_kalman_state, KalmanConfig, KalmanEngine};

    fn eye8() -> [[f64; 8]; 8] {
        let mut m = [[0.0; 8]; 8];
        for (i, row) in m.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        m
    }

    #[test]
    fn clamp_normalizes_negative_zero() {
        let clamped = clamp_state_dimensions([10.0, 20.0, 1.0, 0.5, 0.0, 0.0, -0.0_f64, -2.0]);
        assert_eq!(clamped[2], 1.0);
        assert_eq!(clamped[3], 1.0);
        assert_eq!(clamped[6].to_bits(), 0.0_f64.to_bits());
        assert_eq!(clamped[7].to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn initiate_predict_update_match_scale_proportional_and_nsa() {
        let kf = KalmanEngine::new(KalmanConfig::default()).unwrap();
        let (m0, c0) = kf.initiate([100.0, 150.0, 200.0, 100.0]).unwrap();
        assert_eq!(m0, [100.0, 150.0, 200.0, 100.0, 0.0, 0.0, 0.0, 0.0]);
        assert!((c0[0][0] - (2.0 * 0.05 * 200.0_f64).powi(2)).abs() < 1e-12);

        let (m1, c1) = kf.predict(m0, c0, false, None).unwrap();
        assert_eq!(m1[0], 100.0);
        assert!(c1[0][0] > c0[0][0]);

        let (m_high, _) = kf
            .update(m1, c1, [110.0, 155.0, 200.0, 100.0], 0.9)
            .unwrap();
        let (m_low, _) = kf
            .update(m1, c1, [110.0, 155.0, 200.0, 100.0], 0.2)
            .unwrap();
        assert!((m_high[0] - 110.0).abs() < (m_low[0] - 110.0).abs());
    }

    #[test]
    fn update_handles_singular_s_matrix_with_regularization_and_svd_pinv() {
        let cfg = KalmanConfig {
            sigma_p: 1e-12,
            sigma_s: 1e-12,
            use_nsa_kalman: false,
            ..Default::default()
        };
        let kf = KalmanEngine::new(cfg).unwrap();
        let zero_cov = [[0.0; 8]; 8];
        let (m, c) = kf
            .update(
                [10.0, 20.0, 30.0, 40.0, 0.0, 0.0, 0.0, 0.0],
                zero_cov,
                [11.0, 21.0, 30.0, 40.0],
                1.0,
            )
            .unwrap();
        assert!(m.iter().all(|v| v.is_finite()));
        assert!(c.iter().flatten().all(|v| v.is_finite()));

        // Rank-deficient S with exact 0 covariance and zero sigma on one axis fallback test
        let rank_def_s = [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ];
        let rhs = [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0; 8],
            [0.0; 8],
        ];
        let sol = super::jacobi_svd_pinv_solve_4x4(rank_def_s, rhs);
        assert!((sol[0][0] - 0.5).abs() < 1e-12);
        assert!((sol[1][0] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn warp_handles_identity_similarity_and_rejects_singular() {
        let m = [10.0, 20.0, 40.0, 20.0, 3.0, -4.0, 2.0, -1.0];
        let c = eye8();
        let near_id = [[1.0 + 1e-8, 0.0, -1e-8], [0.0, 1.0 - 1e-8, 1e-8]];
        let (m_id, _) = warp_kalman_state(m, c, near_id).unwrap();
        assert_eq!(m_id, m);

        let trans = [[1.0, 0.0, 12.0], [0.0, 1.0, -8.0]];
        let (m_tr, _) = warp_kalman_state(m, c, trans).unwrap();
        assert!((m_tr[0] - 22.0).abs() < 1e-12);
        assert!((m_tr[1] - 12.0).abs() < 1e-12);

        let singular = [[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]];
        assert!(warp_kalman_state(m, c, singular).is_err());
    }
}
