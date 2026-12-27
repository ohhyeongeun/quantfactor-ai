//! Lightweight, zero-dependency dense linear algebra and statistics utilities.

use serde::{Deserialize, Serialize};

/// Row-major dense 2D matrix of `f64`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn full(rows: usize, cols: usize, val: f64) -> Self {
        Self {
            rows,
            cols,
            data: vec![val; rows * cols],
        }
    }

    pub fn eye(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m[(i, i)] = 1.0;
        }
        m
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows * cols, data.len(), "Matrix dimension mismatch");
        Self { rows, cols, data }
    }

    pub fn from_rows(rows_data: &[Vec<f64>]) -> Self {
        let rows = rows_data.len();
        let cols = if rows > 0 { rows_data[0].len() } else { 0 };
        let mut data = Vec::with_capacity(rows * cols);
        for r in rows_data {
            assert_eq!(r.len(), cols);
            data.extend_from_slice(r);
        }
        Self { rows, cols, data }
    }

    pub fn from_cols(cols_data: &[Vec<f64>]) -> Self {
        let cols = cols_data.len();
        let rows = if cols > 0 { cols_data[0].len() } else { 0 };
        let mut m = Self::zeros(rows, cols);
        for (j, col) in cols_data.iter().enumerate() {
            assert_eq!(col.len(), rows);
            for (i, &v) in col.iter().enumerate() {
                m[(i, j)] = v;
            }
        }
        m
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    pub fn col(&self, c: usize) -> Vec<f64> {
        (0..self.rows).map(|r| self.get(r, c)).collect()
    }

    pub fn slice_rows(&self, start: usize, end: usize) -> Self {
        let s = start.min(self.rows);
        let e = end.min(self.rows).max(s);
        Self {
            rows: e - s,
            cols: self.cols,
            data: self.data[s * self.cols..e * self.cols].to_vec(),
        }
    }

    pub fn select_cols(&self, indices: &[usize]) -> Self {
        let mut out = Self::zeros(self.rows, indices.len());
        for r in 0..self.rows {
            for (new_c, &old_c) in indices.iter().enumerate() {
                out.set(r, new_c, self.get(r, old_c));
            }
        }
        out
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.set(c, r, self.get(r, c));
            }
        }
        out
    }

    pub fn matmul(&self, rhs: &Self) -> Self {
        assert_eq!(self.cols, rhs.rows, "matmul dimension mismatch");
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.get(i, k);
                if a == 0.0 {
                    continue;
                }
                let out_row = &mut out.data[i * rhs.cols..(i + 1) * rhs.cols];
                let rhs_row = &rhs.data[k * rhs.cols..(k + 1) * rhs.cols];
                for j in 0..rhs.cols {
                    out_row[j] += a * rhs_row[j];
                }
            }
        }
        out
    }

    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(self.cols, x.len(), "matvec dimension mismatch");
        let mut out = vec![0.0; self.rows];
        for i in 0..self.rows {
            let r = self.row(i);
            let mut s = 0.0;
            for j in 0..self.cols {
                s += r[j] * x[j];
            }
            out[i] = s;
        }
        out
    }

    pub fn diag(&self) -> Vec<f64> {
        let n = self.rows.min(self.cols);
        (0..n).map(|i| self.get(i, i)).collect()
    }

    pub fn to_nested_vec(&self) -> Vec<Vec<f64>> {
        (0..self.rows).map(|r| self.row(r).to_vec()).collect()
    }
}

impl std::ops::Index<(usize, usize)> for Matrix {
    type Output = f64;
    #[inline]
    fn index(&self, index: (usize, usize)) -> &Self::Output {
        &self.data[index.0 * self.cols + index.1]
    }
}

impl std::ops::IndexMut<(usize, usize)> for Matrix {
    #[inline]
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        &mut self.data[index.0 * self.cols + index.1]
    }
}

#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
pub fn round_dp(val: f64, dp: i32) -> f64 {
    let factor = 10_f64.powi(dp);
    let r = (val * factor).round() / factor;
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

pub fn variance(xs: &[f64], ddof: usize) -> f64 {
    if xs.len() <= ddof {
        return 0.0;
    }
    let m = mean(xs);
    let ss: f64 = xs.iter().map(|&x| (x - m) * (x - m)).sum();
    ss / (xs.len() - ddof) as f64
}

pub fn std_dev(xs: &[f64], ddof: usize) -> f64 {
    variance(xs, ddof).max(0.0).sqrt()
}

/// Linear interpolation quantile matching `numpy.quantile` default method.
pub fn quantile(xs: &[f64], q: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = xs.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let q_clamped = q.clamp(0.0, 1.0);
    let pos = q_clamped * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub fn median(xs: &[f64]) -> f64 {
    quantile(xs, 0.5)
}

pub fn argsort_asc(xs: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..xs.len()).collect();
    idx.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    idx
}

pub fn argsort_desc(xs: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..xs.len()).collect();
    idx.sort_by(|&a, &b| xs[b].total_cmp(&xs[a]));
    idx
}

pub fn pearson_corr(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 0.0;
    }
    let mx = mean(&x[..n]);
    let my = mean(&y[..n]);
    let mut num = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        num += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = (vx * vy).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

pub fn spearman_corr(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 3 {
        return 0.0;
    }
    // Average (fractional) ranks: tied values share the mean of their ranks,
    // otherwise arbitrary ordering within a tie distorts the correlation.
    fn average_ranks(values: &[f64]) -> Vec<f64> {
        let order = argsort_asc(values);
        let mut ranks = vec![0.0; values.len()];
        let mut start = 0;
        while start < order.len() {
            let mut end = start + 1;
            while end < order.len() && values[order[end]] == values[order[start]] {
                end += 1;
            }
            let avg = (start + end - 1) as f64 / 2.0;
            for &i in &order[start..end] {
                ranks[i] = avg;
            }
            start = end;
        }
        ranks
    }
    pearson_corr(&average_ranks(&x[..n]), &average_ranks(&y[..n]))
}

/// Lower-triangular Cholesky decomposition L such that L * L^T = A.
pub fn cholesky(a: &Matrix) -> Matrix {
    assert_eq!(a.rows, a.cols, "Cholesky requires square matrix");
    let n = a.rows;
    let mut l = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in 0..j {
                sum += l[(i, k)] * l[(j, k)];
            }
            if i == j {
                let diag = (a[(i, i)] - sum).max(1e-12);
                l[(i, j)] = diag.sqrt();
            } else {
                l[(i, j)] = (a[(i, j)] - sum) / l[(j, j)].max(1e-12);
            }
        }
    }
    l
}

/// Symmetric eigendecomposition via Cyclic Jacobi rotations.
/// Returns `(eigenvalues, eigenvectors)` where columns of `eigenvectors` are eigenvectors.
pub fn eigh_symmetric(mat: &Matrix) -> (Vec<f64>, Matrix) {
    assert_eq!(mat.rows, mat.cols, "eigh_symmetric requires square matrix");
    let n = mat.rows;
    if n == 0 {
        return (vec![], Matrix::zeros(0, 0));
    }
    if n == 1 {
        return (vec![mat[(0, 0)]], Matrix::eye(1));
    }

    // Symmetrize input
    let mut a = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] = 0.5 * (mat[(i, j)] + mat[(j, i)]);
        }
    }
    let mut v = Matrix::eye(n);
    let max_sweeps = 60;

    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[(p, q)];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-13 {
                    continue;
                }
                let app = a[(p, p)];
                let aqq = a[(q, q)];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[(p, p)] = app - t * apq;
                a[(q, q)] = aqq + t * apq;
                a[(p, q)] = 0.0;
                a[(q, p)] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[(r, p)];
                        let arq = a[(r, q)];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[(r, p)] = nrp;
                        a[(p, r)] = nrp;
                        a[(r, q)] = nrq;
                        a[(q, r)] = nrq;
                    }
                    let vrp = v[(r, p)];
                    let vrq = v[(r, q)];
                    v[(r, p)] = c * vrp - s * vrq;
                    v[(r, q)] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }

    let eigvals: Vec<f64> = (0..n).map(|i| a[(i, i)]).collect();
    (eigvals, v)
}

/// Reconstruct symmetric matrix `V * diag(vals) * V^T`.
pub fn reconstruct_symmetric(vals: &[f64], vecs: &Matrix) -> Matrix {
    let n = vals.len();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            for k in 0..n {
                s += vecs[(i, k)] * vals[k] * vecs[(j, k)];
            }
            out[(i, j)] = s;
            out[(j, i)] = s;
        }
    }
    out
}

/// Solve `A * x = b` via Gaussian elimination with partial pivoting.
pub fn solve_linear(a: &Matrix, b: &[f64]) -> Vec<f64> {
    let n = a.rows;
    assert_eq!(a.cols, n);
    assert_eq!(b.len(), n);
    if n == 0 {
        return vec![];
    }

    let mut aug = vec![vec![0.0; n + 1]; n];
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = a[(i, j)];
        }
        aug[i][n] = b[i];
    }

    for col in 0..n {
        let mut pivot = col;
        let mut max_val = aug[col][col].abs();
        for row in (col + 1)..n {
            let v = aug[row][col].abs();
            if v > max_val {
                max_val = v;
                pivot = row;
            }
        }
        if pivot != col {
            aug.swap(col, pivot);
        }
        let diag = aug[col][col];
        if diag.abs() < 1e-14 {
            aug[col][col] = 1e-14;
        }
        let diag = aug[col][col];
        for row in (col + 1)..n {
            let factor = aug[row][col] / diag;
            aug[row][col] = 0.0;
            for j in (col + 1)..=n {
                aug[row][j] -= factor * aug[col][j];
            }
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = aug[i][n];
        for j in (i + 1)..n {
            sum -= aug[i][j] * x[j];
        }
        x[i] = sum / aug[i][i];
    }
    x
}

/// Solve multi-RHS linear system `A * X = B` where `A` is (n, n) and `B` is (n, m).
pub fn solve_linear_matrix(a: &Matrix, b: &Matrix) -> Matrix {
    let n = a.rows;
    let m = b.cols;
    assert_eq!(a.cols, n);
    assert_eq!(b.rows, n);
    let mut out = Matrix::zeros(n, m);
    for col in 0..m {
        let rhs = b.col(col);
        let sol = solve_linear(a, &rhs);
        for row in 0..n {
            out[(row, col)] = sol[row];
        }
    }
    out
}

/// Least squares `min ||X * B - Y||_F^2` via stabilized normal equations `(X^T X + eps I) B = X^T Y`.
pub fn lstsq_matrix(x: &Matrix, y: &Matrix) -> Matrix {
    let xt = x.transpose();
    let mut xtx = xt.matmul(x);
    for i in 0..xtx.rows {
        xtx[(i, i)] += 1e-10;
    }
    let xty = xt.matmul(y);
    solve_linear_matrix(&xtx, &xty)
}
