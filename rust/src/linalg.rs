//! Zero-dependency dense matrix & symmetric eigendecomposition (Jacobi) utilities.

#[derive(Debug, Clone)]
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

    pub fn eye(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        m
    }

    pub fn from_rows(rows: &[Vec<f64>]) -> Self {
        let r = rows.len();
        let c = if r > 0 { rows[0].len() } else { 0 };
        let mut data = Vec::with_capacity(r * c);
        for row in rows {
            data.extend_from_slice(row);
        }
        Self { rows: r, cols: c, data }
    }

    #[inline(always)]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline(always)]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    pub fn diag(&self) -> Vec<f64> {
        let n = self.rows.min(self.cols);
        (0..n).map(|i| self.get(i, i)).collect()
    }

    pub fn mul_vec(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.rows];
        for r in 0..self.rows {
            let mut sum = 0.0;
            for c in 0..self.cols {
                sum += self.get(r, c) * v[c];
            }
            out[r] = sum;
        }
        out
    }

    pub fn col_means(&self) -> Vec<f64> {
        if self.rows == 0 {
            return vec![0.0; self.cols];
        }
        let mut means = vec![0.0; self.cols];
        for r in 0..self.rows {
            for c in 0..self.cols {
                means[c] += self.get(r, c);
            }
        }
        let inv = 1.0 / self.rows as f64;
        for m in &mut means {
            *m *= inv;
        }
        means
    }

    /// Return `(eigenvalues, eigenvectors_columns)` for a symmetric matrix using cyclic Jacobi rotations.
    pub fn sym_eigh(&self) -> (Vec<f64>, Matrix) {
        let n = self.rows;
        let mut a = self.clone();
        // Symmetrize
        for i in 0..n {
            for j in (i + 1)..n {
                let avg = 0.5 * (a.get(i, j) + a.get(j, i));
                a.set(i, j, avg);
                a.set(j, i, avg);
            }
        }
        let mut v = Matrix::eye(n);

        for _ in 0..(100 * n * n).max(50) {
            // Find largest off-diagonal entry
            let mut p = 0usize;
            let mut q = 1usize;
            let mut max_off = 0.0_f64;
            for i in 0..n {
                for j in (i + 1)..n {
                    let val = a.get(i, j).abs();
                    if val > max_off {
                        max_off = val;
                        p = i;
                        q = j;
                    }
                }
            }
            if max_off < 1e-15 {
                break;
            }
            let app = a.get(p, p);
            let aqq = a.get(q, q);
            let apq = a.get(p, q);
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            for k in 0..n {
                if k != p && k != q {
                    let akp = a.get(k, p);
                    let akq = a.get(k, q);
                    a.set(k, p, c * akp - s * akq);
                    a.set(p, k, a.get(k, p));
                    a.set(k, q, s * akp + c * akq);
                    a.set(q, k, a.get(k, q));
                }
            }
            a.set(p, p, c * c * app - 2.0 * s * c * apq + s * s * aqq);
            a.set(q, q, s * s * app + 2.0 * s * c * apq + c * c * aqq);
            a.set(p, q, 0.0);
            a.set(q, p, 0.0);

            for k in 0..n {
                let vkp = v.get(k, p);
                let vkq = v.get(k, q);
                v.set(k, p, c * vkp - s * vkq);
                v.set(k, q, s * vkp + c * vkq);
            }
        }

        let eigvals: Vec<f64> = (0..n).map(|i| a.get(i, i)).collect();
        (eigvals, v)
    }

    /// Reconstruct symmetric PSD matrix with eigenvalues floored at `min_eig`.
    pub fn floor_eigenvalues(&self, min_eig: f64) -> Matrix {
        let n = self.rows;
        let (eigvals, vecs) = self.sym_eigh();
        let clamped: Vec<f64> = eigvals.into_iter().map(|e| e.max(min_eig)).collect();
        let mut out = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let mut sum = 0.0;
                for k in 0..n {
                    sum += vecs.get(i, k) * clamped[k] * vecs.get(j, k);
                }
                out.set(i, j, sum);
                out.set(j, i, sum);
            }
        }
        out
    }

    pub fn add_diag(&self, eps: f64) -> Matrix {
        let mut out = self.clone();
        for i in 0..out.rows.min(out.cols) {
            out.set(i, i, out.get(i, i) + eps);
        }
        out
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

pub fn l1_norm_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).sum()
}

pub fn l2_norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}
