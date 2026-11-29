import { rowsOf, Relaxed } from "./token";

export function mul_mat_vec_sb(xout: usize, xq: usize, xs: usize, w: usize, tab: usize, n: i32, r0: i32, r1: i32, type: i32): void {
  rowsOf<Relaxed>(xout, xq, xs, w, tab, n, r0, r1, type);
}

// ---- what a token's activations need besides quantize_x(xq, xs, x, n, 0): after their n / 32 scales at xs, the int16
// sums of each 16 of the n int8 at xq (n / 16 of them), then of each 8 (n / 8). n: a multiple of 32.
