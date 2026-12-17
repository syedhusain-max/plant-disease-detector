// Exact port of Pillow's Image.resize(size, Image.BILINEAR) for 8-bit RGB images.
// The model was trained and evaluated on images resized this way, so the browser must match it.
const PRECISION_BITS = 22; // 32 - 8 - 2, as in Pillow's Resample.c

function coeffs(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = 1.0 * filterscale; // bilinear filter support is 1
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kk = new Int32Array(outSize * ksize);
  const tmp = new Float64Array(ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const ss = 1.0 / filterscale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      let t = (x + xmin - center + 0.5) * ss;
      if (t < 0) t = -t;
      const w = t < 1 ? 1 - t : 0;
      tmp[x] = w;
      ww += w;
    }
    for (let x = 0; x < ksize; x++) {
      const v = x < xmax && ww !== 0 ? tmp[x] / ww : 0;
      kk[xx * ksize + x] = Math.trunc(v * (1 << PRECISION_BITS) + (v < 0 ? -0.5 : 0.5));
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { ksize, bounds, kk };
}

const clip8 = (v) => {
  v = Math.floor(v / (1 << PRECISION_BITS));
  return v < 0 ? 0 : v > 255 ? 255 : v;
};

function horizontal(src, w, h, outW) {
  // src: RGB uint8 (w*h*3) -> RGB uint8 (outW*h*3)
  const C = coeffs(w, outW), out = new Uint8Array(outW * h * 3);
  for (let y = 0; y < h; y++) {
    for (let xx = 0; xx < outW; xx++) {
      const xmin = C.bounds[xx * 2], xmax = C.bounds[xx * 2 + 1], k = xx * C.ksize;
      let r = 1 << (PRECISION_BITS - 1), g = r, b = r;
      for (let x = 0; x < xmax; x++) {
        const p = (y * w + xmin + x) * 3, c = C.kk[k + x];
        r += src[p] * c; g += src[p + 1] * c; b += src[p + 2] * c;
      }
      const o = (y * outW + xx) * 3;
      out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b);
    }
  }
  return out;
}

function vertical(src, w, h, outH) {
  // src: RGB uint8 (w*h*3) -> RGB uint8 (w*outH*3)
  const C = coeffs(h, outH), out = new Uint8Array(w * outH * 3);
  for (let yy = 0; yy < outH; yy++) {
    const ymin = C.bounds[yy * 2], ymax = C.bounds[yy * 2 + 1], k = yy * C.ksize;
    for (let x = 0; x < w; x++) {
      let r = 1 << (PRECISION_BITS - 1), g = r, b = r;
      for (let y = 0; y < ymax; y++) {
        const p = ((ymin + y) * w + x) * 3, c = C.kk[k + y];
        r += src[p] * c; g += src[p + 1] * c; b += src[p + 2] * c;
      }
      const o = (yy * w + x) * 3;
      out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b);
    }
  }
  return out;
}

// rgba: Uint8ClampedArray (w*h*4, as from canvas getImageData). Returns Uint8Array RGB (outW*outH*3).
export function pilBilinearResize(rgba, w, h, outW, outH) {
  let img = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < w * h; i++, j += 4) {
    img[i * 3] = rgba[j]; img[i * 3 + 1] = rgba[j + 1]; img[i * 3 + 2] = rgba[j + 2];
  }
  const needH = outW !== w, needV = outH !== h;
  // Pillow 13 (Resample.c): run the vertical pass first only if the height shrinks
  // by more than twice as much as the width does.
  const horizontalFirst = !((h - outH) > 0 && (h - outH) > (w - outW) * 2);
  if (horizontalFirst) {
    if (needH) { img = horizontal(img, w, h, outW); w = outW; }
    if (needV) { img = vertical(img, w, h, outH); h = outH; }
  } else {
    if (needV) { img = vertical(img, w, h, outH); h = outH; }
    if (needH) { img = horizontal(img, w, h, outW); w = outW; }
  }
  return img;
}
