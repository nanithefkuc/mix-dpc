//! Mixed GF(256) residual solver.
//!
//! Given the missing source symbols (`unknowns`, the columns) and a set of
//! linear equations over them — unresolved LDPC rows (GF(2) coefficients) and
//! HDPC rows (Cauchy GF(256) coefficients), all embedded in GF(256) — this
//! reduces the system to RREF and reports:
//!
//! * every uniquely determined unknown (partial recovery — an unknown can be
//!   solved without completing any single generation), and
//! * the exact `deficiency = |unknowns| - rank`: the number of additional
//!   independent symbols still needed, and which unknowns remain undetermined.
//!
//! Coefficient arithmetic uses [`scrs::gf256`]; symbol row operations use the
//! crate's scalar GF(256) kernels (SIMD deferred).

use scrs::gf256::GfElem;

use crate::internals::symbol::{plan, scale_inplace, scale_xor_into_with_plan};

/// One equation: `sum(coeff * unknown) = rhs`, over the residual unknowns.
///
/// Both sides are borrowed: the caller owns the term list and the reduced RHS
/// (see `codec::RowScratch`), so building a system allocates nothing.
pub struct Row<'a> {
    /// `(source_index, coefficient)` terms; indices must be in `unknowns`.
    pub terms: &'a [(u64, u8)],
    /// Right-hand side symbol, already reduced against known sources.
    pub rhs: &'a [u8],
}

/// Outcome of a residual solve.
pub struct Solution {
    /// Uniquely determined unknowns: `(source_index, value)`.
    pub recovered: Vec<(u64, Vec<u8>)>,
    /// `|unknowns| - rank`: additional independent symbols still needed.
    pub deficiency: usize,
    /// Unknowns that remain undetermined (a superset partition of `deficiency`).
    pub undetermined: Vec<u64>,
}

/// Solve the residual system over `unknowns` (assumed distinct).
pub fn solve(unknowns: &[u64], rows: &[Row<'_>], symbol_len: usize) -> Solution {
    let n_cols = unknowns.len();
    if n_cols == 0 {
        return Solution {
            recovered: Vec::new(),
            deficiency: 0,
            undetermined: Vec::new(),
        };
    }

    // Dense coefficient matrix `a` (row stride `n_cols`) and symbol RHS matrix
    // `b` (row stride `symbol_len`), both flat so pivot rows can be borrowed
    // with `split_at_mut` instead of cloned.
    let plan = plan();
    let n_rows = rows.len();
    let mut a = vec![0u8; n_rows * n_cols];
    let mut b = vec![0u8; n_rows * symbol_len];
    for (r, row) in rows.iter().enumerate() {
        let coeffs = &mut a[r * n_cols..][..n_cols];
        for &(idx, c) in row.terms {
            // `unknowns` is sorted (it comes from a `BTreeSet`).
            if let Ok(col) = unknowns.binary_search(&idx) {
                coeffs[col] ^= c;
            }
        }
        debug_assert_eq!(row.rhs.len(), symbol_len);
        b[r * symbol_len..][..symbol_len].copy_from_slice(row.rhs);
    }

    // Gaussian elimination to reduced row-echelon form, applying every row
    // operation to both the coefficient row and its symbol RHS.
    let mut pivot_row = 0usize;
    let mut pivot_of_col = vec![usize::MAX; n_cols];
    for col in 0..n_cols {
        let Some(sel) = (pivot_row..n_rows).find(|&r| a[r * n_cols + col] != 0) else {
            continue;
        };
        if sel != pivot_row {
            swap_rows(&mut a, n_cols, sel, pivot_row);
            swap_rows(&mut b, symbol_len, sel, pivot_row);
        }

        let piv = a[pivot_row * n_cols + col];
        if piv != 1 {
            let inv = GfElem(piv).inv().to_byte();
            scale_inplace(&mut a[pivot_row * n_cols..][..n_cols], inv);
            scale_inplace(&mut b[pivot_row * symbol_len..][..symbol_len], inv);
        }

        let (a_head, a_tail) = a.split_at_mut(pivot_row * n_cols);
        let (piv_coeffs, a_rest) = a_tail.split_at_mut(n_cols);
        let (b_head, b_tail) = b.split_at_mut(pivot_row * symbol_len);
        let (piv_sym, b_rest) = b_tail.split_at_mut(symbol_len);
        for r in 0..n_rows {
            if r == pivot_row {
                continue;
            }
            let (crow, srow) = if r < pivot_row {
                (
                    &mut a_head[r * n_cols..][..n_cols],
                    &mut b_head[r * symbol_len..][..symbol_len],
                )
            } else {
                let k = r - pivot_row - 1;
                (
                    &mut a_rest[k * n_cols..][..n_cols],
                    &mut b_rest[k * symbol_len..][..symbol_len],
                )
            };
            let f = crow[col];
            if f == 0 {
                continue;
            }
            scale_xor_into_with_plan(plan, crow, piv_coeffs, f);
            scale_xor_into_with_plan(plan, srow, piv_sym, f);
        }

        pivot_of_col[col] = pivot_row;
        pivot_row += 1;
        if pivot_row == n_rows {
            break;
        }
    }
    let rank = pivot_row;

    // A pivot column whose row has a single nonzero (the pivot itself) is
    // uniquely determined.
    let mut recovered = Vec::new();
    let mut undetermined = Vec::new();
    for (col, &idx) in unknowns.iter().enumerate() {
        let pr = pivot_of_col[col];
        let determined = pr != usize::MAX
            && a[pr * n_cols..][..n_cols]
                .iter()
                .filter(|&&x| x != 0)
                .count()
                == 1;
        if determined {
            recovered.push((idx, b[pr * symbol_len..][..symbol_len].to_vec()));
        } else {
            undetermined.push(idx);
        }
    }

    Solution {
        recovered,
        deficiency: n_cols - rank,
        undetermined,
    }
}

/// Swap rows `i` and `j` of a flat row-major matrix with row length `stride`.
#[inline]
fn swap_rows(m: &mut [u8], stride: usize, i: usize, j: usize) {
    debug_assert_ne!(i, j);
    let (lo, hi) = if i < j { (i, j) } else { (j, i) };
    let (head, tail) = m.split_at_mut(hi * stride);
    head[lo * stride..][..stride].swap_with_slice(&mut tail[..stride]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::internals::symbol::scale_xor_into;

    fn sym(byte: u8, len: usize) -> Vec<u8> {
        vec![byte; len]
    }

    #[test]
    fn solves_full_rank_gf2_system() {
        // Unknowns x0,x1. Rows: x0+x1 = a, x1 = b  => x0 = a^b, x1 = b.
        let len = 4;
        let (r0, r1) = (sym(0b1010, len), sym(0b0110, len));
        let rows = vec![
            Row {
                terms: &[(0, 1), (1, 1)],
                rhs: &r0,
            },
            Row {
                terms: &[(1, 1)],
                rhs: &r1,
            },
        ];
        let s = solve(&[0, 1], &rows, len);
        assert_eq!(s.deficiency, 0);
        assert!(s.undetermined.is_empty());
        let map: std::collections::HashMap<_, _> = s.recovered.into_iter().collect();
        assert_eq!(map[&0], sym(0b1100, len)); // a ^ b
        assert_eq!(map[&1], sym(0b0110, len));
    }

    #[test]
    fn reports_deficiency_and_partial_recovery() {
        // x1 = b is determined; x0,x2 coupled by one row -> underdetermined.
        let len = 2;
        let (r0, r1) = (sym(0x33, len), sym(0x55, len));
        let rows = vec![
            Row {
                terms: &[(1, 1)],
                rhs: &r0,
            },
            Row {
                terms: &[(0, 1), (2, 1)],
                rhs: &r1,
            },
        ];
        let s = solve(&[0, 1, 2], &rows, len);
        assert_eq!(s.deficiency, 1); // 3 unknowns, rank 2
        assert_eq!(s.recovered.len(), 1);
        assert_eq!(s.recovered[0].0, 1);
        assert_eq!(s.recovered[0].1, sym(0x33, len));
        assert_eq!(s.undetermined.len(), 2);
    }

    #[test]
    fn solves_gf256_weighted_system() {
        // Two GF(256)-weighted rows over x0,x1 with an invertible 2x2:
        //   3*x0 + 5*x1 = r0
        //   7*x0 + 1*x1 = r1
        // Pick x0,x1 then derive r0,r1, and check the solver inverts it.
        let len = 3;
        let x0 = sym(0xA1, len);
        let x1 = sym(0x4E, len);
        let mut r0 = vec![0u8; len];
        scale_xor_into(&mut r0, &x0, 3);
        scale_xor_into(&mut r0, &x1, 5);
        let mut r1 = vec![0u8; len];
        scale_xor_into(&mut r1, &x0, 7);
        scale_xor_into(&mut r1, &x1, 1);
        let rows = vec![
            Row {
                terms: &[(0, 3), (1, 5)],
                rhs: &r0,
            },
            Row {
                terms: &[(0, 7), (1, 1)],
                rhs: &r1,
            },
        ];
        let s = solve(&[0, 1], &rows, len);
        assert_eq!(s.deficiency, 0);
        let map: std::collections::HashMap<_, _> = s.recovered.into_iter().collect();
        assert_eq!(map[&0], x0);
        assert_eq!(map[&1], x1);
    }
}
