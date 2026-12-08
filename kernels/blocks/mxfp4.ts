// kernels/blocks/mxfp4.ts (T886.1.1): OCP MXFP4 (FP4 E2M1 + E8M0 shared exponent, block size 32)
// WASM SIMD row-vector multiply using i8x16.swizzle LUT expansion and bit-shift E8M0 scaling.
// Zero data segments (uses v128.const only, safe for Emscripten/plain/shared/memory64 builds).

@inline
function e8m0HalfScale(e: u32): f32 {
  if (e == 255) return 0.0;
  if (e == 0) return reinterpret<f32>(0x00400000) * 0.5;
  return reinterpret<f32>(e << 23) * 0.5;
}

@inline
function dot4(wI32: v128, xAt: usize): v128 {
  return f32x4.mul(f32x4.convert_i32x4_s(wI32), v128.load(xAt));
}

/** Multiply rows [row0, row1) of split MXFP4 matrix (w: [rows, n/2] u8, scales: [rows, n/32] u8) by f32 vector x[n]. */
export function mul_mat_vec_mxfp4(
  out: usize,
  x: usize,
  w: usize,
  scales: usize,
  n: i32,
  row0: i32,
  row1: i32,
): void {
  const blocksPerRow: usize = <usize>(n >> 5);
  const wRowBytes: usize = blocksPerRow << 4;
  // Exact 2x E2M1 signed integer table (eliminates float LUT loads & data segments)
  const lut2 = i8x16(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const maskLo = i8x16.splat(0x0f);

  for (let row = row0; row < row1; row++) {
    let wAt: usize = w + (<usize>row) * wRowBytes;
    let sAt: usize = scales + (<usize>row) * blocksPerRow;
    let xAt: usize = x;
    let acc: f64 = 0.0;

    for (let b: usize = 0; b < blocksPerRow; b++) {
      const e: u32 = <u32>load<u8>(sAt + b);
      const halfScale: f32 = e8m0HalfScale(e);
      if (halfScale != 0.0) {
        const raw = v128.load(wAt);
        const loNib = v128.and(raw, maskLo);
        const hiNib = v128.and(i8x16.shr_u(raw, 4), maskLo);
        const loI8 = i8x16.swizzle(lut2, loNib);
        const hiI8 = i8x16.swizzle(lut2, hiNib);
        const w0 = i8x16.shuffle(loI8, hiI8, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const w1 = i8x16.shuffle(loI8, hiI8, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);

        const w0Lo16 = i16x8.extend_low_i8x16_s(w0);
        const w0Hi16 = i16x8.extend_high_i8x16_s(w0);
        const w1Lo16 = i16x8.extend_low_i8x16_s(w1);
        const w1Hi16 = i16x8.extend_high_i8x16_s(w1);

        let sum4 = dot4(i32x4.extend_low_i16x8_s(w0Lo16), xAt);
        sum4 = f32x4.add(sum4, dot4(i32x4.extend_high_i16x8_s(w0Lo16), xAt + 16));
        sum4 = f32x4.add(sum4, dot4(i32x4.extend_low_i16x8_s(w0Hi16), xAt + 32));
        sum4 = f32x4.add(sum4, dot4(i32x4.extend_high_i16x8_s(w0Hi16), xAt + 48));
        sum4 = f32x4.add(sum4, dot4(i32x4.extend_low_i16x8_s(w1Lo16), xAt + 64));
        sum4 = f32x4.add(sum4, dot4(i32x4.extend_high_i16x8_s(w1Lo16), xAt + 80));
        sum4 = f32x4.add(sum4, dot4(i32x4.extend_low_i16x8_s(w1Hi16), xAt + 96));
        sum4 = f32x4.add(sum4, dot4(i32x4.extend_high_i16x8_s(w1Hi16), xAt + 112));

        const blockSum: f32 =
          f32x4.extract_lane(sum4, 0) +
          f32x4.extract_lane(sum4, 1) +
          f32x4.extract_lane(sum4, 2) +
          f32x4.extract_lane(sum4, 3);
        acc += (<f64>blockSum) * (<f64>halfScale);
      }
      wAt += 16;
      xAt += 128;
    }
    store<f32>(out + (<usize>row << 2), <f32>acc);
  }
}
