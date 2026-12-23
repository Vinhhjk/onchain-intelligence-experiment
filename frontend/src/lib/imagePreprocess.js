/**
 * Browser-side image preprocessor matching `cat_model/test_cat_image.py`:
 *   - Supports any JPG / PNG / WEBP / GIF file of any width & height
 *   - Crop modes:
 *       'smart'   -> center-crop landscape; upper-biased square crop (20% from top) on portraits
 *       'center'  -> dead-center square crop
 *       'stretch' -> resize entire frame directly to 32x32
 *   - Packs 32x32 RGB pixels into exact 3,072-byte CHW calldata hex (`[R:1024][G:1024][B:1024]`)
 */

function loadImageElement(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => resolve({ img, url });
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Could not decode image file. Please try a JPG, PNG, or WEBP."));
    };
    img.src = url;
  });
}

export async function preprocessImageFile(file, cropMode = "smart") {
  const { img, url } = await loadImageElement(file);

  const w = img.naturalWidth;
  const h = img.naturalHeight;

  let sx = 0;
  let sy = 0;
  let sw = w;
  let sh = h;

  if (cropMode !== "stretch" && w !== h) {
    const side = Math.min(w, h);
    sx = Math.floor((w - side) / 2);
    if (cropMode === "smart" && h > w) {
      // Matches Python `int((img.height - side) * 0.2)` so tall animal portraits keep the face
      sy = Math.floor((h - side) * 0.2);
    } else {
      sy = Math.floor((h - side) / 2);
    }
    sw = side;
    sh = side;
  }

  const canvas = document.createElement("canvas");
  canvas.width = 32;
  canvas.height = 32;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, 32, 32);

  const { data: rgba } = ctx.getImageData(0, 0, 32, 32);
  const preview32Url = canvas.toDataURL("image/png");

  // Pack RGBA (32x32x4) -> CHW RGB bytes (3 x 32 x 32 = 3,072 bytes)
  const chw = new Uint8Array(3072);
  for (let i = 0; i < 1024; i++) {
    chw[i] = rgba[i * 4];              // R plane [0..1023]
    chw[1024 + i] = rgba[i * 4 + 1];   // G plane [1024..2047]
    chw[2048 + i] = rgba[i * 4 + 2];   // B plane [2048..3071]
  }

  let hex = "0x";
  for (let i = 0; i < chw.length; i++) {
    hex += chw[i].toString(16).padStart(2, "0");
  }

  return {
    originalUrl: url,
    preview32Url,
    hex,
    bytesLength: chw.length,
    width: w,
    height: h,
    fileName: file.name,
  };
}
