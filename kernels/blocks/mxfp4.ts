// kernels/blocks/mxfp4.ts (T886.1.1, T3007.3): OCP MXFP4 (FP4 E2M1 + E8M0 shared exponent, block size 32)
// WASM SIMD row-vector multiply using i8x16.swizzle LUT expansion and bit-shift E8M0 scaling.
// Supports both split format (w: [rows, n/2] u8, scales: [rows, n/32] u8) and GGML type 39
// interleaved 17-byte blocks (1-byte E8M0 + 16-byte packed FP4 nibbles).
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

@inline
function dotBlock32(raw: v128, xAt: usize, lut2: v128, maskLo: v128): f32 {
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

  return (
    f32x4.extract_lane(sum4, 0) +
    f32x4.extract_lane(sum4, 1) +
    f32x4.extract_lane(sum4, 2) +
    f32x4.extract_lane(sum4, 3)
  );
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
        const blockSum: f32 = dotBlock32(v128.load(wAt), xAt, lut2, maskLo);
        acc += (<f64>blockSum) * (<f64>halfScale);
      }
      wAt += 16;
      xAt += 128;
    }
    store<f32>(out + (<usize>row << 2), <f32>acc);
  }
}

/** Multiply rows [row0, row1) of GGML type 39 interleaved MXFP4 matrix (17 bytes/block) by f32 vector x[n]. */
export function mul_mat_vec_mxfp4_interleaved(
  out: usize,
  x: usize,
  w: usize,
  n: i32,
  row0: i32,
  row1: i32,
): void {
  const blocksPerRow: usize = <usize>(n >> 5);
  const wRowBytes: usize = blocksPerRow * 17;
  const lut2 = i8x16(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const maskLo = i8x16.splat(0x0f);

  for (let row = row0; row < row1; row++) {
    let wAt: usize = w + (<usize>row) * wRowBytes;
    let xAt: usize = x;
    let acc: f64 = 0.0;

    for (let b: usize = 0; b < blocksPerRow; b++) {
      const e: u32 = <u32>load<u8>(wAt);
      const halfScale: f32 = e8m0HalfScale(e);
      if (halfScale != 0.0) {
        const blockSum: f32 = dotBlock32(v128.load(wAt + 1), xAt, lut2, maskLo);
        acc += (<f64>blockSum) * (<f64>halfScale);
      }
      wAt += 17;
      xAt += 128;
    }
    store<f32>(out + (<usize>row << 2), <f32>acc);
  }
}

/** Dequantize one row of GGML type 39 interleaved MXFP4 weights (17 bytes per 32 elements) to float32 at out. */
export function mxfp4_row(out: usize, w: usize, n: i32): void {
  const blocksPerRow: usize = <usize>(n >> 5);
  const lut2 = i8x16(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const maskLo = i8x16.splat(0x0f);
  const zero = f32x4.splat(0.0);

  let wAt: usize = w;
  let outAt: usize = out;
  for (let b: usize = 0; b < blocksPerRow; b++) {
    const e: u32 = <u32>load<u8>(wAt);
    const halfScale: f32 = e8m0HalfScale(e);
    if (halfScale == 0.0) {
      v128.store(outAt, zero);
      v128.store(outAt + 16, zero);
      v128.store(outAt + 32, zero);
      v128.store(outAt + 48, zero);
      v128.store(outAt + 64, zero);
      v128.store(outAt + 80, zero);
      v128.store(outAt + 96, zero);
      v128.store(outAt + 112, zero);
    } else {
      const scaleVec = f32x4.splat(halfScale);
      const raw = v128.load(wAt + 1);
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

      v128.store(outAt, f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_low_i16x8_s(w0Lo16)), scaleVec));
      v128.store(outAt + 16, f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_high_i16x8_s(w0Lo16)), scaleVec));
      v128.store(outAt + 32, f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_low_i16x8_s(w0Hi16)), scaleVec));
      v128.store(outAt + 48, f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_high_i16x8_s(w0Hi16)), scaleVec));
      v128.store(outAt + 64, f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_low_i16x8_s(w1Lo16)), scaleVec));
      v128.store(outAt + 80, f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_high_i16x8_s(w1Lo16)), scaleVec));
      v128.store(outAt + 96, f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_low_i16x8_s(w1Hi16)), scaleVec));
      v128.store(outAt + 112, f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_high_i16x8_s(w1Hi16)), scaleVec));
    }
    wAt += 17;
    outAt += 128;
  }
}
