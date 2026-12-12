// blocks/token_relaxed.ts (T363.4, T1107): single-source-of-truth Relaxed SIMD instantiation of token.ts's rowsOf<R>.
import { rowsOf, Relaxed } from "./token";

export function mul_mat_vec_sb(xout: usize, xq: usize, xs: usize, w: usize, tab: usize, n: i32, r0: i32, r1: i32, type: i32): void {
  rowsOf<Relaxed>(xout, xq, xs, w, tab, n, r0, r1, type);
}
