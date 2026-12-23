"""
Test any image against the exported Monad quantized CNN (`monad_cat_cnn.bin`).

Supports MCNN v1 (7-conv binary), v2 (7-conv 10-class argmax), and v3 (9-conv distilled binary).
Reads weights, big-endian biases, and bit-shifts directly from `monad_cat_cnn.bin`
and runs pure int64 integer-only math (zero floats, zero PyTorch startup delay)
matching what the Monad Solidity/Yul contract executes bit-for-bit.

Usage:
  py test_cat_image.py path/to/my_cat.jpg
  py test_cat_image.py test_cat_img_1.jpg dog_img_1.jpg --save-32x32 --hex
  py test_cat_image.py --demo-cifar
"""

import argparse
import json
import pickle
import warnings
from pathlib import Path
import numpy as np
from PIL import Image

warnings.filterwarnings("ignore", message=".*align should be passed.*")

SCRIPT_DIR = Path(__file__).resolve().parent
BIN_PATH = SCRIPT_DIR / "monad_cat_cnn.bin"
META_PATH = SCRIPT_DIR / "monad_cat_cnn_meta.json"
CIFAR_TEST_BATCH = SCRIPT_DIR / "data" / "cifar-10-batches-py" / "test_batch"

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def load_monad_bin(bin_path: Path, meta_path: Path):
    """Unpack header, int8 weights, and big-endian int32 biases directly from monad_cat_cnn.bin."""
    if not bin_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {bin_path.name} or {meta_path.name}. Run `py train_cat_cnn_model.py` first."
        )

    blob = bin_path.read_bytes()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Parse 16-byte header
    magic = blob[0:4]
    version = blob[4]
    assert magic == b"MCNN", f"Invalid magic bytes: {magic!r}"
    assert version in (1, 2, 3), f"Unsupported version: {version}"

    if version == 3:
        num_conv = blob[5]
        header_shifts = list(blob[6 : 6 + num_conv])
        num_classes = 1
        cat_class = 0
    elif version == 2:
        header_shifts = list(blob[5:12])
        num_classes = blob[12]
        cat_class = blob[13]
    else:
        header_shifts = list(blob[5:12])
        num_classes = 1
        cat_class = 0

    conv_layers = []
    fc_layer = None
    conv_idx = 0

    for spec in meta["layers"]:
        w_start = spec["w_offset"]
        w_end = w_start + spec["w_bytes"]
        w_q = np.frombuffer(blob[w_start:w_end], dtype=np.int8).reshape(spec["w_shape"]).astype(np.int64)

        b_start = spec["b_offset"]
        b_end = b_start + spec["b_bytes"]
        b_q = np.frombuffer(blob[b_start:b_end], dtype=">i4").astype(np.int64)  # big-endian int32

        if spec["type"] in ("conv2d", "depthwise_conv2d"):
            shift = header_shifts[conv_idx]
            assert shift == spec["shift"], f"Header shift mismatch on {spec['name']}"
            conv_idx += 1
            conv_layers.append({
                "name": spec["name"],
                "w_q": w_q,
                "b_q": b_q,
                "stride": spec["stride"],
                "padding": spec["padding"],
                "groups": spec["groups"],
                "shift": shift,
            })
        elif spec["type"] == "linear":
            fc_layer = {"w_q": w_q, "b_q": b_q}

    assert fc_layer is not None, "Missing final linear layer in manifest"
    header_info = {"version": version, "num_classes": num_classes, "cat_class": cat_class}
    return conv_layers, fc_layer, meta, header_info


def preprocess_image(image_path: Path, crop_mode: str = "smart", save_preview: bool = False) -> np.ndarray:
    """Load any image file -> (3, 32, 32) uint8 RGB array in CHW order (exact Solidity calldata)."""
    img = Image.open(image_path).convert("RGB")

    if crop_mode != "stretch" and img.width != img.height:
        side = min(img.width, img.height)
        left = (img.width - side) // 2
        if crop_mode == "smart" and img.height > img.width:
            top = int((img.height - side) * 0.2)
        else:
            top = (img.height - side) // 2
        img = img.crop((left, top, left + side, top + side))

    img_32 = img.resize((32, 32), Image.Resampling.BILINEAR)

    if save_preview:
        preview_path = image_path.with_name(f"{image_path.stem}_32x32_preview.png")
        img_32.save(preview_path)
        print(f"  Saved 32x32 model input preview -> {preview_path}")

    arr_hwc = np.asarray(img_32, dtype=np.uint8)   # shape (32, 32, 3)
    arr_chw = arr_hwc.transpose(2, 0, 1).copy()    # shape (3, 32, 32)
    return arr_chw


def conv2d_int64(x: np.ndarray, w_q: np.ndarray, b_q: np.ndarray, stride: int, padding: int, groups: int) -> np.ndarray:
    """Exact pure-int64 2D convolution (standard, depthwise, or 1x1 pointwise) — zero floats."""
    c_out, c_in_g, k, _ = w_q.shape
    if padding > 0:
        x = np.pad(x, ((0, 0), (padding, padding), (padding, padding)), mode="constant", constant_values=0)

    if k == 1 and stride == 1 and groups == 1:
        _, h_out, w_out = x.shape
        out = (w_q.reshape(c_out, -1) @ x.reshape(c_in_g, -1)).reshape(c_out, h_out, w_out)
        return out + b_q[:, None, None]

    windows = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))[:, ::stride, ::stride]
    if groups == 1:
        out = np.einsum("ihwuv,oiuv->ohw", windows, w_q, optimize=True)
    else:
        out = np.einsum("ohwuv,ouv->ohw", windows, w_q[:, 0], optimize=True)
    return out + b_q[:, None, None]


def infer_int_solidity(img_chw_uint8: np.ndarray, conv_layers, fc_layer) -> np.ndarray:
    """Pure int64 integer-only inference matching Monad Solidity/Yul int256 execution bit-for-bit."""
    x = img_chw_uint8.astype(np.int64)  # shape (3, 32, 32)

    for layer in conv_layers:
        z = conv2d_int64(x, layer["w_q"], layer["b_q"], layer["stride"], layer["padding"], layer["groups"])
        a = np.maximum(0, z)           # ReLU
        x = a >> layer["shift"]        # Exact Solidity `shr(shift, a)`

    pooled = x.sum(axis=(1, 2))
    scores = fc_layer["w_q"] @ pooled + fc_layer["b_q"]
    return scores


def softmax_from_scores(scores: np.ndarray, score_scale: float) -> np.ndarray:
    logits = scores.astype(np.float64) / score_scale
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def print_result(label: str, img_chw: np.ndarray, scores: np.ndarray, meta: dict, header: dict, show_hex: bool = False):
    score_scale = meta.get("score_scale")
    if header["version"] == 2:
        cat_idx = header["cat_class"]
        classes = meta.get("classes", CIFAR10_CLASSES)
        top_idx = int(np.argmax(scores))
        is_cat = top_idx == cat_idx
        action = "CAT -> Action A" if is_cat else "NOT CAT -> Action B"
        if score_scale:
            probs = softmax_from_scores(scores, score_scale)
            order = np.argsort(probs)[::-1][:3]
            top3 = ", ".join(f"{classes[i]} {probs[i] * 100:.1f}%" for i in order)
            cat_margin = int(scores[cat_idx] - np.max(np.delete(scores, cat_idx)))
            print(
                f"[{action}] | Top: {classes[top_idx]} ({probs[top_idx] * 100:4.1f}%) | "
                f"Cat Prob: {probs[cat_idx] * 100:4.1f}% | Cat Margin: {cat_margin:+d} | {label}"
            )
            print(f"    Top-3: {top3}")
        else:
            print(f"[{action}] | Top: {classes[top_idx]} | Cat Score: {int(scores[cat_idx]):+d} | {label}")
    else:
        score = int(scores[0])
        is_cat = score > 0
        action = "CAT -> Action A" if is_cat else "NOT CAT -> Action B"
        if score_scale:
            logit = score / score_scale
            cat_prob = (
                float(1.0 / (1.0 + np.exp(-logit)))
                if logit >= 0
                else float(np.exp(logit) / (1.0 + np.exp(logit)))
            )
            conf = cat_prob if is_cat else (1.0 - cat_prob)
            print(
                f"[{action}] | Confidence: {conf * 100:5.1f}% (Cat Prob: {cat_prob * 100:5.1f}%, "
                f"Logit: {logit:+.2f}, Int Score: {score:+d}) | {label}"
            )
        else:
            print(f"[{action}] | Raw Int Score: {score:+d} | {label}")

    if show_hex:
        raw_bytes = img_chw.tobytes()
        print(f"    Calldata ({len(raw_bytes)} bytes): 0x{raw_bytes[:24].hex()}... (total hex chars={len(raw_bytes) * 2 + 2})")


def run_demo_cifar(conv_layers, fc_layer, meta: dict, header: dict, show_hex: bool = False):
    """Run instant demo on 6 real CIFAR-10 test images (3 cats + 3 non-cats)."""
    if not CIFAR_TEST_BATCH.exists():
        raise FileNotFoundError(f"CIFAR-10 test_batch not found at {CIFAR_TEST_BATCH}")

    with open(CIFAR_TEST_BATCH, "rb") as f:
        batch = pickle.load(f, encoding="bytes")

    data_nchw = batch[b"data"].reshape(-1, 3, 32, 32)
    labels = np.array(batch[b"labels"])

    cat_indices = np.where(labels == 3)[0][:3]
    other_indices = [
        int(np.where(labels == 5)[0][0]),  # dog
        int(np.where(labels == 1)[0][0]),  # automobile
        int(np.where(labels == 6)[0][0]),  # frog
    ]

    print("\n--- Demo on 6 CIFAR-10 Test Images (3 cats + 3 non-cats) ---")
    for idx in list(cat_indices) + other_indices:
        img_chw = data_nchw[idx]
        true_name = CIFAR10_CLASSES[int(labels[idx])]
        scores = infer_int_solidity(img_chw, conv_layers, fc_layer)
        print_result(f"CIFAR-10 test[{idx}] (true: {true_name})", img_chw, scores, meta, header, show_hex=show_hex)


def main():
    parser = argparse.ArgumentParser(
        description="Test images with the quantized Monad on-chain cat CNN (monad_cat_cnn.bin)."
    )
    parser.add_argument("images", nargs="*", help="Path(s) to image files (jpg, png, webp, ...)")
    parser.add_argument(
        "--crop",
        choices=["smart", "center", "stretch"],
        default="smart",
        help="Crop mode for non-square photos (default: smart upper-biased portrait crop)",
    )
    parser.add_argument("--save-32x32", action="store_true", help="Save a 32x32 preview PNG of what the model sees")
    parser.add_argument("--hex", action="store_true", help="Print calldata hex summary for Monad tx input")
    parser.add_argument("--demo-cifar", action="store_true", help="Test 6 built-in CIFAR-10 test images")
    args = parser.parse_args()

    conv_layers, fc_layer, meta, header = load_monad_bin(BIN_PATH, META_PATH)
    print(
        f"Loaded {BIN_PATH.name} (MCNN v{header['version']}, {meta['total_bytes']:,} bytes, {meta['total_macs']:,} MACs)"
    )

    if args.demo_cifar or not args.images:
        if not args.images and not args.demo_cifar:
            print("No image path provided — running `--demo-cifar`. Pass an image path to test your own photo!")
        run_demo_cifar(conv_layers, fc_layer, meta, header, show_hex=args.hex)

    for img_arg in args.images:
        img_path = Path(img_arg)
        if not img_path.exists():
            print(f"[ERROR] File not found: {img_path}")
            continue
        img_chw = preprocess_image(img_path, crop_mode=args.crop, save_preview=args.save_32x32)
        scores = infer_int_solidity(img_chw, conv_layers, fc_layer)
        print_result(str(img_path), img_chw, scores, meta, header, show_hex=args.hex)


if __name__ == "__main__":
    main()
