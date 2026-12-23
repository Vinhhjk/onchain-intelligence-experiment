"""
Monad Layer 1 On-Chain Cat Classifier — MCNN v3
(Real-World Multi-Dataset + Cross-Resolution ConvNeXt-Tiny Distillation + Post-Folding QAT)

Target Monad L1 Budgets (1 transaction):
  - Max contract size (SSTORE2): 128 KB  -> This model: 14.96 KB (15,316 bytes)
  - Max tx gas limit:            30M gas -> This model: 414,336 MACs (~16-22M gas in Yul)
  - Input calldata:              32x32x3 RGB = 3,072 bytes (~49k gas)

On-Chain Decision (clean 1-output binary head):
  - score > 0          => CAT (Action A)   [or `score > threshold` for 75%/85% confidence!]
  - score <= 0         => NOT CAT (Action B)
  A training-only 3-class `[Other, Dog, Cat]` distillation head guides the CNN backbone
  using an ImageNet-pretrained ConvNeXt-Tiny teacher (224x224 -> 32x32 cross-resolution KD),
  then is discarded completely before export (0 extra bytes, 0 extra gas on Monad).

Architecture (all hidden channels are powers of 2 for 32-byte word-aligned Yul unpacking):
  1. conv1:  Conv2d 3 -> 16   (3x3, s=2, p=1) + ReLU + >>s0  -> 16 x 16 x 16
  2. dw2:    DWConv 16        (3x3, s=2, p=1) + ReLU + >>s1  -> 16 x  8 x  8
  3. pw2:    PWConv 16 -> 32  (1x1, s=1, p=0) + ReLU + >>s2  -> 32 x  8 x  8
  4. dw2b:   DWConv 32        (3x3, s=1, p=1) + ReLU + >>s3  -> 32 x  8 x  8
  5. pw2b:   PWConv 32 -> 32  (1x1, s=1, p=0) + ReLU + >>s4  -> 32 x  8 x  8
  6. dw3:    DWConv 32        (3x3, s=2, p=1) + ReLU + >>s5  -> 32 x  4 x  4
  7. pw3:    PWConv 32 -> 64  (1x1, s=1, p=0) + ReLU + >>s6  -> 64 x  4 x  4
  8. dw4:    DWConv 64        (3x3, s=1, p=1) + ReLU + >>s7  -> 64 x  4 x  4
  9. pw4:    PWConv 64 -> 128 (1x1, s=1, p=0) + ReLU + >>s8  -> 128 x 4 x 4
  Pool:      Global Sum Pool  (sum over 4x4 = 16 cells)      -> 128
  Head:      Linear 128 -> 1  (score > 0 => Cat / Action A)  -> 1
"""

import json
import time
import warnings
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, models

warnings.filterwarnings("ignore", message=".*align should be passed.*")

# 1. Setup NVIDIA GPU (CUDA) + fast TensorCore/cuDNN flags
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

print(
    f"Using device: {device}"
    + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
)

torch.manual_seed(42)
np.random.seed(42)

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
CACHE_PATH = DATA_DIR / "v3_teacher_cache.pt"
BIN_PATH = SCRIPT_DIR / "monad_cat_cnn.bin"
META_PATH = SCRIPT_DIR / "monad_cat_cnn_meta.json"

# 3-class teacher / auxiliary taxonomy: 0 = Other, 1 = Dog, 2 = Cat
CLS_OTHER, CLS_DOG, CLS_CAT = 0, 1, 2

# ImageNet-1K indices for ConvNeXt-Tiny teacher:
#   281..285 = domestic cats (tabby, tiger cat, Persian, Siamese, Egyptian cat)
#   151..268 = 118 dog breeds (Chihuahua .. Golden Retriever (207) .. Mexican hairless)
IMAGENET_CAT_SLICE = slice(281, 286)
IMAGENET_DOG_SLICE = slice(151, 269)
CIFAR100_EXCLUDE = {"leopard", "lion", "tiger", "wolf", "fox"}

# ImageNet normalization constants for ConvNeXt-Tiny
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def smart_crop_pil(img: Image.Image, portrait_bias: float = 0.2) -> Image.Image:
    """Match test_cat_image.py smart crop: center-crop landscape, upper-biased crop on portraits."""
    if img.width == img.height:
        return img
    side = min(img.width, img.height)
    left = (img.width - side) // 2
    if img.height > img.width:
        top = int((img.height - side) * portrait_bias)
    else:
        top = (img.height - side) // 2
    return img.crop((left, top, left + side, top + side))


@torch.no_grad()
def teacher_probs_from_224(teacher: nn.Module, batch_uint8_nchw: torch.Tensor, temp: float = 1.5) -> torch.Tensor:
    """Run ConvNeXt-Tiny on (B, 3, 224, 224) uint8 tensor -> (B, 3) soft [Other, Dog, Cat] probs."""
    x = batch_uint8_nchw.to(device, dtype=torch.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits_1000 = teacher(x)
    probs_1000 = F.softmax(logits_1000.float() / temp, dim=1)
    p_cat = probs_1000[:, IMAGENET_CAT_SLICE].sum(dim=1)
    p_dog = probs_1000[:, IMAGENET_DOG_SLICE].sum(dim=1)
    p_other = (1.0 - p_cat - p_dog).clamp(min=1e-6)
    p3 = torch.stack([p_other, p_dog, p_cat], dim=1)
    return (p3 / p3.sum(dim=1, keepdim=True)).cpu()


def extract_oxford_pets(split: str, teacher: nn.Module | None, multi_crop: bool = False):
    """Load Oxford-IIIT Pet -> (imgs_32_nchw uint8, labels_3cls int64, teacher_soft float32 or None)."""
    ds = datasets.OxfordIIITPet(root=str(DATA_DIR), split=split, target_types="binary-category", download=False)
    # In torchvision OxfordIIITPet: binary-category 0 = Cat, 1 = Dog
    crops = [("smart", 0.2), ("center", 0.5)] if multi_crop else [("smart", 0.2)]

    imgs_32 = []
    labels = []
    teacher_batches_224 = []
    teacher_probs_all = []

    def flush_teacher():
        if not teacher_batches_224:
            return
        b224 = torch.from_numpy(np.stack(teacher_batches_224, axis=0))
        teacher_probs_all.append(teacher_probs_from_224(teacher, b224))
        teacher_batches_224.clear()

    for idx in range(len(ds)):
        pil_img = Image.open(ds._images[idx]).convert("RGB")
        bin_lbl = ds._bin_labels[idx]  # 0 = Cat, 1 = Dog
        cls3 = CLS_CAT if bin_lbl == 0 else CLS_DOG

        for _, bias in crops:
            sq = smart_crop_pil(pil_img, portrait_bias=bias)
            im32 = np.asarray(sq.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8).transpose(2, 0, 1)
            imgs_32.append(im32)
            labels.append(cls3)

            if teacher is not None:
                im224 = np.asarray(sq.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8).transpose(2, 0, 1)
                teacher_batches_224.append(im224)
                if len(teacher_batches_224) >= 128:
                    flush_teacher()

    if teacher is not None:
        flush_teacher()
        t_probs = torch.cat(teacher_probs_all, dim=0).numpy().astype(np.float32)
    else:
        t_probs = None

    return np.stack(imgs_32, axis=0), np.array(labels, dtype=np.int64), t_probs


@torch.no_grad()
def teacher_probs_from_32_cifar(teacher: nn.Module, imgs_32_nchw: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Upsample 32x32 CIFAR images on GPU -> 224x224 and run ConvNeXt-Tiny teacher."""
    out = []
    for start in range(0, len(imgs_32_nchw), batch_size):
        b32 = torch.from_numpy(imgs_32_nchw[start : start + batch_size]).to(device, dtype=torch.float32) / 255.0
        b224 = F.interpolate(b32, size=(224, 224), mode="bilinear", align_corners=False)
        b224 = (b224 - IMAGENET_MEAN) / IMAGENET_STD
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits_1000 = teacher(b224)
        probs_1000 = F.softmax(logits_1000.float() / 1.5, dim=1)
        p_cat = probs_1000[:, IMAGENET_CAT_SLICE].sum(dim=1)
        p_dog = probs_1000[:, IMAGENET_DOG_SLICE].sum(dim=1)
        p_other = (1.0 - p_cat - p_dog).clamp(min=1e-6)
        p3 = torch.stack([p_other, p_dog, p_cat], dim=1)
        out.append((p3 / p3.sum(dim=1, keepdim=True)).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def build_or_load_dataset_cache():
    """Prepare Oxford-IIIT Pet + CIFAR-10 + CIFAR-100 with cached ConvNeXt-Tiny soft teacher targets."""
    if CACHE_PATH.exists():
        print(f"Loading cached multi-dataset + ConvNeXt-Tiny teacher targets from {CACHE_PATH.name}...")
        return torch.load(CACHE_PATH, weights_only=False)

    t0 = time.time()
    print("Building dataset + running ConvNeXt-Tiny teacher (one-time cache on GPU)...")
    teacher = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT).to(device).eval()

    # 1. Oxford-IIIT Pet (real high-res cat & dog photos!)
    # Trainval split gets 2 crops per photo (smart + center) -> ~7,360 high-res real pet views
    pet_tr_imgs, pet_tr_lbls, pet_tr_teacher = extract_oxford_pets("trainval", teacher, multi_crop=True)
    pet_te_imgs, pet_te_lbls, _ = extract_oxford_pets("test", teacher=None, multi_crop=False)

    # Blend 75% crisp 224x224 Teacher + 25% ground-truth one-hot for Oxford-IIIT Pet
    pet_tr_oh = np.eye(3, dtype=np.float32)[pet_tr_lbls]
    pet_tr_soft = 0.75 * pet_tr_teacher + 0.25 * pet_tr_oh
    print(f"  Oxford-IIIT Pet: {len(pet_tr_imgs):,} train views, {len(pet_te_imgs):,} test photos")

    # 2. CIFAR-10 (class 3 = Cat, class 5 = Dog, rest = Other)
    c10_tr = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=False)
    c10_te = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False)
    c10_tr_imgs = c10_tr.data.transpose(0, 3, 1, 2).copy()
    c10_te_imgs = c10_te.data.transpose(0, 3, 1, 2).copy()
    c10_tr_raw_y = np.array(c10_tr.targets)
    c10_te_raw_y = np.array(c10_te.targets)

    c10_tr_lbls = np.where(c10_tr_raw_y == 3, CLS_CAT, np.where(c10_tr_raw_y == 5, CLS_DOG, CLS_OTHER)).astype(np.int64)
    c10_te_lbls = np.where(c10_te_raw_y == 3, CLS_CAT, np.where(c10_te_raw_y == 5, CLS_DOG, CLS_OTHER)).astype(np.int64)

    c10_tr_teacher = teacher_probs_from_32_cifar(teacher, c10_tr_imgs)
    c10_tr_oh = np.eye(3, dtype=np.float32)[c10_tr_lbls]
    # Blend 35% upsampled Teacher + 65% ground-truth one-hot for low-res 32x32 CIFAR-10
    c10_tr_soft = 0.35 * c10_tr_teacher + 0.65 * c10_tr_oh
    print(f"  CIFAR-10:        {len(c10_tr_imgs):,} train, {len(c10_te_imgs):,} test")

    # 3. CIFAR-100 (everyday objects, people, furniture, food, buildings -> Other; exclude wild cats/canines)
    c100_tr = datasets.CIFAR100(root=str(DATA_DIR), train=True, download=False)
    c100_te = datasets.CIFAR100(root=str(DATA_DIR), train=False, download=False)
    excl_ids = {c100_tr.class_to_idx[name] for name in CIFAR100_EXCLUDE if name in c100_tr.class_to_idx}

    c100_tr_keep = np.array([y not in excl_ids for y in c100_tr.targets])
    c100_te_keep = np.array([y not in excl_ids for y in c100_te.targets])
    c100_tr_imgs = c100_tr.data[c100_tr_keep].transpose(0, 3, 1, 2).copy()
    c100_te_imgs = c100_te.data[c100_te_keep].transpose(0, 3, 1, 2).copy()
    c100_tr_lbls = np.full(len(c100_tr_imgs), CLS_OTHER, dtype=np.int64)

    # Light teacher distillation on CIFAR-100 Other images (20% teacher + 80% pure Other)
    c100_tr_teacher = teacher_probs_from_32_cifar(teacher, c100_tr_imgs)
    c100_tr_oh = np.eye(3, dtype=np.float32)[c100_tr_lbls]
    c100_tr_soft = 0.20 * c100_tr_teacher + 0.80 * c100_tr_oh
    print(f"  CIFAR-100 Other: {len(c100_tr_imgs):,} train, {len(c100_te_imgs):,} test")

    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cache = {
        "pet_tr_imgs": pet_tr_imgs, "pet_tr_lbls": pet_tr_lbls, "pet_tr_soft": pet_tr_soft,
        "pet_te_imgs": pet_te_imgs, "pet_te_lbls": pet_te_lbls,
        "c10_tr_imgs": c10_tr_imgs, "c10_tr_lbls": c10_tr_lbls, "c10_tr_soft": c10_tr_soft,
        "c10_te_imgs": c10_te_imgs, "c10_te_lbls": c10_te_lbls, "c10_te_raw_y": c10_te_raw_y,
        "c100_tr_imgs": c100_tr_imgs, "c100_tr_soft": c100_tr_soft,
        "c100_te_imgs": c100_te_imgs,
    }
    torch.save(cache, CACHE_PATH)
    print(f"Saved teacher cache -> {CACHE_PATH} in {time.time() - t0:.1f}s")
    return cache


# 2. Load multi-dataset + teacher cache and split into train / validation pools on GPU
cache = build_or_load_dataset_cache()

# Split Oxford-IIIT Pet trainval by photo pairs (2 crops/photo -> keep pairs in same split to prevent leakage!)
n_pet_photos = len(cache["pet_tr_imgs"]) // 2
rng = np.random.default_rng(42)
pet_photo_perm = rng.permutation(n_pet_photos)
n_pet_val_photos = int(n_pet_photos * 0.12)
pet_val_photos = pet_photo_perm[:n_pet_val_photos]
pet_tr_photos = pet_photo_perm[n_pet_val_photos:]

# Train uses both crops; validation uses only the smart crop (even indices)
pet_tr_idx = np.concatenate([pet_tr_photos * 2, pet_tr_photos * 2 + 1])
pet_val_idx = pet_val_photos * 2

# Split CIFAR-10 train 90/10
c10_perm = rng.permutation(len(cache["c10_tr_imgs"]))
c10_val_idx = c10_perm[:5000]
c10_tr_idx = c10_perm[5000:]

# Split CIFAR-100 train 95/5
c100_perm = rng.permutation(len(cache["c100_tr_imgs"]))
c100_val_idx = c100_perm[:2500]
c100_tr_idx = c100_perm[2500:]


def to_gpu_pool(imgs_u8: np.ndarray, soft_f32: np.ndarray):
    return (
        torch.from_numpy(imgs_u8).to(device, dtype=torch.uint8),
        torch.from_numpy(soft_f32).to(device, dtype=torch.float32),
    )


# 6 balanced GPU sampling pools (stored as compact uint8 in VRAM -> only ~320 MB total!)
pet_tr_x, pet_tr_y, pet_tr_s = cache["pet_tr_imgs"][pet_tr_idx], cache["pet_tr_lbls"][pet_tr_idx], cache["pet_tr_soft"][pet_tr_idx]
c10_tr_x, c10_tr_y, c10_tr_s = cache["c10_tr_imgs"][c10_tr_idx], cache["c10_tr_lbls"][c10_tr_idx], cache["c10_tr_soft"][c10_tr_idx]
c100_tr_x, c100_tr_s = cache["c100_tr_imgs"][c100_tr_idx], cache["c100_tr_soft"][c100_tr_idx]

pools = {
    "pet_cat":    to_gpu_pool(pet_tr_x[pet_tr_y == CLS_CAT], pet_tr_s[pet_tr_y == CLS_CAT]),
    "c10_cat":    to_gpu_pool(c10_tr_x[c10_tr_y == CLS_CAT], c10_tr_s[c10_tr_y == CLS_CAT]),
    "pet_dog":    to_gpu_pool(pet_tr_x[pet_tr_y == CLS_DOG], pet_tr_s[pet_tr_y == CLS_DOG]),
    "c10_dog":    to_gpu_pool(c10_tr_x[c10_tr_y == CLS_DOG], c10_tr_s[c10_tr_y == CLS_DOG]),
    "c10_other":  to_gpu_pool(c10_tr_x[c10_tr_y == CLS_OTHER], c10_tr_s[c10_tr_y == CLS_OTHER]),
    "c100_other": to_gpu_pool(c100_tr_x, c100_tr_s),
}
print("Training pool sizes:", {k: int(v[0].size(0)) for k, v in pools.items()})

# Validation tensors (float32 on GPU)
val_pet_x = torch.from_numpy(cache["pet_tr_imgs"][pet_val_idx]).to(device, dtype=torch.float32) / 255.0
val_pet_y = torch.from_numpy(cache["pet_tr_lbls"][pet_val_idx]).to(device)
val_c10_x = torch.from_numpy(cache["c10_tr_imgs"][c10_val_idx]).to(device, dtype=torch.float32) / 255.0
val_c10_y = torch.from_numpy(cache["c10_tr_lbls"][c10_val_idx]).to(device)
val_c100_x = torch.from_numpy(cache["c100_tr_imgs"][c100_val_idx]).to(device, dtype=torch.float32) / 255.0


def augment_rgb_batch_gpu(imgs: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU augmentation: flip + shift + brightness/contrast/color jitter + 6x6 cutout."""
    bsz = imgs.size(0)
    dev = imgs.device

    # Random horizontal flip (p=0.5)
    flip_mask = torch.rand(bsz, 1, 1, 1, device=dev) < 0.5
    imgs = torch.where(flip_mask, torch.flip(imgs, dims=[3]), imgs)

    # Random crop with 4-pixel reflection padding
    padded = F.pad(imgs, (4, 4, 4, 4), mode="reflect")
    dy = int(torch.randint(0, 9, (1,)).item())
    dx = int(torch.randint(0, 9, (1,)).item())
    imgs = padded[:, :, dy : dy + 32, dx : dx + 32]

    # Mild per-channel color/contrast + brightness jitter
    contrast = 0.88 + 0.24 * torch.rand(bsz, 3, 1, 1, device=dev)
    brightness = -0.06 + 0.12 * torch.rand(bsz, 1, 1, 1, device=dev)
    imgs = (imgs * contrast + brightness).clamp(0.0, 1.0)

    # Light 6x6 Cutout (p=0.35)
    if torch.rand(1).item() < 0.35:
        cy = int(torch.randint(0, 27, (1,)).item())
        cx = int(torch.randint(0, 27, (1,)).item())
        imgs = imgs.clone()
        imgs[:, :, cy : cy + 6, cx : cx + 6] = 0.5
    return imgs


# Balanced batch composition (256 images/batch):
#   ~44% Cats (60 real Oxford-IIIT cats + 52 CIFAR-10 cats = 112 cats)
#   ~31% Hard-Negative Dogs (48 real Oxford-IIIT dogs + 32 CIFAR-10 dogs = 80 dogs)
#   ~25% Diverse Other Objects (36 CIFAR-100 everyday objects + 28 CIFAR-10 non-pets = 64 other)
BATCH_MIX = [
    ("pet_cat", 60, CLS_CAT),
    ("c10_cat", 52, CLS_CAT),
    ("pet_dog", 48, CLS_DOG),
    ("c10_dog", 32, CLS_DOG),
    ("c100_other", 36, CLS_OTHER),
    ("c10_other", 28, CLS_OTHER),
]


def sample_balanced_batch():
    xs, softs, lbls = [], [], []
    for name, count, cls_id in BATCH_MIX:
        pool_x, pool_s = pools[name]
        idx = torch.randint(0, pool_x.size(0), (count,), device=device)
        xs.append(pool_x[idx].to(dtype=torch.float32) / 255.0)
        softs.append(pool_s[idx])
        lbls.append(torch.full((count,), cls_id, dtype=torch.long, device=device))
    imgs = augment_rgb_batch_gpu(torch.cat(xs, dim=0))
    return imgs, torch.cat(softs, dim=0), torch.cat(lbls, dim=0)


# 3. Define MonadCatCNN v3 (9 conv blocks: 16 -> 32 -> 32 -> 64 -> 128) + Post-Folding QAT wrapper
LAYER_SPECS = [
    # (name, in_ch, out_ch, k, stride, pad, groups)
    ("conv1", 3,   16,  3, 2, 1, 1),    # 32x32 -> 16x16
    ("dw2",   16,  16,  3, 2, 1, 16),   # 16x16 -> 8x8
    ("pw2",   16,  32,  1, 1, 0, 1),    # 8x8   -> 8x8
    ("dw2b",  32,  32,  3, 1, 1, 32),   # 8x8   -> 8x8 (extra real-photo refinement block)
    ("pw2b",  32,  32,  1, 1, 0, 1),    # 8x8   -> 8x8
    ("dw3",   32,  32,  3, 2, 1, 32),   # 8x8   -> 4x4
    ("pw3",   32,  64,  1, 1, 0, 1),    # 4x4   -> 4x4
    ("dw4",   64,  64,  3, 1, 1, 64),   # 4x4   -> 4x4
    ("pw4",   64,  128, 1, 1, 0, 1),    # 4x4   -> 4x4
]


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k, stride, pad, groups):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=pad, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class MonadCatCNNv3(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_blocks = nn.ModuleList([
            ConvBNReLU(in_ch, out_ch, k, s, p, g) for _, in_ch, out_ch, k, s, p, g in LAYER_SPECS
        ])
        self.dropout = nn.Dropout(p=0.1)
        self.fc = nn.Linear(128, 1)       # Exported binary cat head (score > 0 => Cat)
        self.aux_fc = nn.Linear(128, 3)   # Training-only 3-class [Other, Dog, Cat] KD head

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        for block in self.conv_blocks:
            x = block(x)
        feat = self.dropout(x.mean(dim=(2, 3)))
        cat_logit = self.fc(feat).squeeze(-1)
        if return_aux:
            return cat_logit, self.aux_fc(feat)
        return cat_logit


def fake_quant_int8_ste(w: torch.Tensor) -> torch.Tensor:
    """Simulate exact per-tensor signed int8 quantization with Straight-Through Estimator (STE)."""
    scale = 127.0 / w.detach().abs().max().clamp(min=1e-8)
    w_q = torch.round(w * scale).clamp(-127.0, 127.0) / scale
    return w + (w_q - w).detach()


class QATFoldedMonadCNN(nn.Module):
    """BN-folded Conv+ReLU network for Quantization-Aware Training (matches exported weights 1-to-1)."""

    def __init__(self, trained_model: MonadCatCNNv3):
        super().__init__()
        self.convs = nn.ModuleList()
        for (_, in_ch, out_ch, k, s, p, g), block in zip(LAYER_SPECS, trained_model.conv_blocks):
            w_eff, b_eff = fold_conv_bn_tensors(block)
            conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, groups=g, bias=True)
            with torch.no_grad():
                conv.weight.copy_(w_eff)
                conv.bias.copy_(b_eff)
            self.convs.append(conv)

        self.dropout = nn.Dropout(p=0.05)
        self.fc = nn.Linear(128, 1)
        self.aux_fc = nn.Linear(128, 3)
        with torch.no_grad():
            self.fc.weight.copy_(trained_model.fc.weight)
            self.fc.bias.copy_(trained_model.fc.bias)
            self.aux_fc.weight.copy_(trained_model.aux_fc.weight)
            self.aux_fc.bias.copy_(trained_model.aux_fc.bias)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        for conv in self.convs:
            w_fq = fake_quant_int8_ste(conv.weight)
            x = F.relu(
                F.conv2d(x, w_fq, conv.bias, stride=conv.stride, padding=conv.padding, groups=conv.groups)
            )
            # Simulate ~8-bit fractional rounding after bit-shift requantization (TARGET_ACT_SCALE=256)
            x_q = torch.floor(x * 256.0) / 256.0
            x = x + (x_q - x).detach()

        feat = self.dropout(x.mean(dim=(2, 3)))
        w_fc_fq = fake_quant_int8_ste(self.fc.weight)
        cat_logit = F.linear(feat, w_fc_fq, self.fc.bias).squeeze(-1)
        if return_aux:
            return cat_logit, self.aux_fc(feat)
        return cat_logit


def fold_conv_bn_tensors(block: ConvBNReLU):
    conv, bn = block.conv, block.bn
    gamma = bn.weight.detach().double()
    beta = bn.bias.detach().double()
    mean = bn.running_mean.detach().double()
    var = bn.running_var.detach().double()
    scale = gamma / torch.sqrt(var + bn.eps)
    w = conv.weight.detach().double() * scale.view(-1, 1, 1, 1)
    b_conv = conv.bias.detach().double() if conv.bias is not None else torch.zeros_like(mean)
    b = (b_conv - mean) * scale + beta
    return w.float(), b.float()


@torch.no_grad()
def evaluate_validation(net: nn.Module):
    """Evaluate across Real Oxford-IIIT Pets + CIFAR-10 + CIFAR-100 Other."""
    net.eval()

    def predict(x_t):
        outs = []
        for s in range(0, x_t.size(0), 512):
            outs.append(net(x_t[s : s + 512]) > 0.0)
        return torch.cat(outs)

    p_pet = predict(val_pet_x)
    pet_cat_rec = (p_pet[val_pet_y == CLS_CAT]).float().mean().item()
    pet_dog_rej = (~p_pet[val_pet_y == CLS_DOG]).float().mean().item()
    pet_bal = 0.5 * (pet_cat_rec + pet_dog_rej)

    p_c10 = predict(val_c10_x)
    c10_cat_rec = (p_c10[val_c10_y == CLS_CAT]).float().mean().item()
    c10_dog_rej = (~p_c10[val_c10_y == CLS_DOG]).float().mean().item()
    c10_oth_rej = (~p_c10[val_c10_y == CLS_OTHER]).float().mean().item()

    p_c100 = predict(val_c100_x)
    c100_rej = (~p_c100).float().mean().item()

    # Composite validation score emphasizing real-photo pets + CIFAR cats/dogs + everyday non-cats
    score = 0.45 * pet_bal + 0.25 * (0.5 * (c10_cat_rec + c10_dog_rej)) + 0.15 * c10_oth_rej + 0.15 * c100_rej
    return score, pet_cat_rec, pet_dog_rej, c10_cat_rec, c10_dog_rej, c100_rej


def distillation_loss(cat_logit: torch.Tensor, aux_logits: torch.Tensor, soft_3cls: torch.Tensor, hard_3cls: torch.Tensor):
    """Blended binary cat loss + soft ConvNeXt-Tiny 3-class KL distillation."""
    hard_cat = (hard_3cls == CLS_CAT).float()
    soft_cat = soft_3cls[:, CLS_CAT].clamp(0.01, 0.99)

    # Binary head learns from both hard ground truth and high-res teacher's soft P(cat)
    loss_bin = 0.55 * F.binary_cross_entropy_with_logits(cat_logit, hard_cat) + \
               0.45 * F.binary_cross_entropy_with_logits(cat_logit, soft_cat)

    # Training-only 3-class [Other, Dog, Cat] head distills full teacher distribution (T=2.0)
    log_p_student = F.log_softmax(aux_logits / 2.0, dim=1)
    p_teacher_t = F.softmax(torch.log(soft_3cls.clamp(min=1e-6)) / 2.0, dim=1)
    loss_kd3 = F.kl_div(log_p_student, p_teacher_t, reduction="batchmean") * (2.0 ** 2)

    return loss_bin + 0.4 * loss_kd3


# 4. Stage 1: Train Float32 ConvBNReLU with Cross-Resolution Knowledge Distillation
model = MonadCatCNNv3().to(device)
export_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("aux_fc"))
print(f"\nMonadCatCNN v3 exported float params: {export_params:,} (+387 training-only 3-class aux params)")

STAGE1_EPOCHS = 150
STEPS_PER_EPOCH = 200  # 200 * 256 = 51,200 balanced samples/epoch
optimizer = optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STAGE1_EPOCHS)

best_val_score = 0.0
best_state = None
t_train0 = time.time()

print("\n--- Stage 1: Knowledge Distillation Training (150 epochs) ---")
for epoch in range(1, STAGE1_EPOCHS + 1):
    model.train()
    running_loss = 0.0
    for _ in range(STEPS_PER_EPOCH):
        imgs, soft_3, hard_3 = sample_balanced_batch()
        optimizer.zero_grad(set_to_none=True)
        cat_logit, aux_logits = model(imgs, return_aux=True)
        loss = distillation_loss(cat_logit, aux_logits, soft_3, hard_3)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    scheduler.step()
    v_score, p_cat, p_dog, c_cat, c_dog, c100_r = evaluate_validation(model)
    if v_score > best_val_score:
        best_val_score = v_score
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if epoch == 1 or epoch % 25 == 0 or epoch == STAGE1_EPOCHS:
        print(
            f"Epoch {epoch:3d}/{STAGE1_EPOCHS} | Loss: {running_loss / STEPS_PER_EPOCH:.4f} | "
            f"Pet(Cat {p_cat*100:4.1f}% / DogRej {p_dog*100:4.1f}%) | "
            f"C10(Cat {c_cat*100:4.1f}% / DogRej {c_dog*100:4.1f}%) | C100Rej {c100_r*100:4.1f}%"
        )

model.load_state_dict(best_state)
model.to(device).eval()

# 5. Stage 2: Post-Folding Quantization-Aware Training (30 epochs)
print("\n--- Stage 2: Post-Folding QAT Fine-Tuning (30 epochs, int8 STE) ---")
qat_model = QATFoldedMonadCNN(model).to(device)
QAT_EPOCHS = 30
qat_opt = optim.AdamW(qat_model.parameters(), lr=3e-4, weight_decay=2e-4)
qat_sched = optim.lr_scheduler.CosineAnnealingLR(qat_opt, T_max=QAT_EPOCHS)

best_qat_score, _, _, _, _, _ = evaluate_validation(qat_model)
best_qat_state = {k: v.detach().cpu().clone() for k, v in qat_model.state_dict().items()}

for epoch in range(1, QAT_EPOCHS + 1):
    qat_model.train()
    running_loss = 0.0
    for _ in range(STEPS_PER_EPOCH):
        imgs, soft_3, hard_3 = sample_balanced_batch()
        qat_opt.zero_grad(set_to_none=True)
        cat_logit, aux_logits = qat_model(imgs, return_aux=True)
        loss = distillation_loss(cat_logit, aux_logits, soft_3, hard_3)
        loss.backward()
        qat_opt.step()
        running_loss += loss.item()

    qat_sched.step()
    v_score, p_cat, p_dog, c_cat, c_dog, c100_r = evaluate_validation(qat_model)
    if v_score > best_qat_score:
        best_qat_score = v_score
        best_qat_state = {k: v.detach().cpu().clone() for k, v in qat_model.state_dict().items()}

    if epoch == 1 or epoch % 10 == 0 or epoch == QAT_EPOCHS:
        print(
            f"QAT {epoch:2d}/{QAT_EPOCHS}   | Loss: {running_loss / STEPS_PER_EPOCH:.4f} | "
            f"Pet(Cat {p_cat*100:4.1f}% / DogRej {p_dog*100:4.1f}%) | "
            f"C10(Cat {c_cat*100:4.1f}% / DogRej {c_dog*100:4.1f}%) | C100Rej {c100_r*100:4.1f}%"
        )

qat_model.load_state_dict(best_qat_state)
qat_model.to(device).eval()
print(f"Total training + QAT time on RTX 4050: {time.time() - t_train0:.1f}s")

# 6. Quantize Folded QAT Weights -> Int8 weights + Int32 biases + Power-of-2 Shifts
TARGET_ACT_SCALE = 256.0
act_scale = 255.0  # Solidity inputs are uint8 [0..255]

quant_conv_layers = []
total_macs = 0
cur_h, cur_w = 32, 32

for (name, _, _, k, stride, padding, groups), conv in zip(LAYER_SPECS, qat_model.convs):
    w_eff = conv.weight.detach().cpu().double().numpy()
    b_eff = conv.bias.detach().cpu().double().numpy()
    c_out, c_in_per_group = w_eff.shape[0], w_eff.shape[1]

    s_w = 127.0 / max(float(np.max(np.abs(w_eff))), 1e-12)
    w_q = np.round(w_eff * s_w).astype(np.int8)

    acc_scale = act_scale * s_w
    b_q_raw = np.round(b_eff * acc_scale)
    assert np.all(np.abs(b_q_raw) < 2**31), f"{name} bias overflowed int32!"
    b_q = b_q_raw.astype(np.int32)

    shift = max(0, int(round(np.log2(max(acc_scale / TARGET_ACT_SCALE, 1.0)))))
    act_scale = acc_scale / (2**shift)

    out_h = (cur_h + 2 * padding - k) // stride + 1
    out_w = (cur_w + 2 * padding - k) // stride + 1
    layer_macs = out_h * out_w * c_out * c_in_per_group * k * k
    total_macs += layer_macs
    cur_h, cur_w = out_h, out_w

    quant_conv_layers.append({
        "name": name,
        "w_q": w_q,
        "b_q": b_q,
        "stride": stride,
        "padding": padding,
        "groups": groups,
        "kernel_size": k,
        "shift": shift,
        "out_shape": [c_out, out_h, out_w],
        "macs": layer_macs,
    })

# Quantize exported binary head (128 -> 1)
w_fc = qat_model.fc.weight.detach().cpu().double().numpy()  # (1, 128)
b_fc = qat_model.fc.bias.detach().cpu().double().numpy()    # (1,)
s_fc = 127.0 / max(float(np.max(np.abs(w_fc))), 1e-12)
w_fc_q = np.round(w_fc * s_fc).astype(np.int8)

pool_cells = cur_h * cur_w  # 4 * 4 = 16
score_scale = float(pool_cells * act_scale * s_fc)
b_fc_q_raw = np.round(b_fc * score_scale)
assert np.all(np.abs(b_fc_q_raw) < 2**31), f"fc bias overflowed int32: {b_fc_q_raw}"
b_fc_q = b_fc_q_raw.astype(np.int32)
total_macs += int(w_fc.shape[1])


# 7. Exact Integer-Only Verification (bit-exact match to Solidity int256 math)
def run_quantized_fast(imgs_uint8_nchw: np.ndarray) -> np.ndarray:
    """Fast vectorized bit-exact integer inference -> shape (N,) int64 scores."""
    scores_all = []
    w_fc_t = torch.from_numpy(w_fc_q.astype(np.int64)).T
    b_fc_int = int(b_fc_q[0])

    for start in range(0, len(imgs_uint8_nchw), 512):
        x = torch.from_numpy(imgs_uint8_nchw[start : start + 512].astype(np.int64))
        for layer in quant_conv_layers:
            w = torch.from_numpy(layer["w_q"].astype(np.int64))
            b = torch.from_numpy(layer["b_q"].astype(np.int64))
            z = F.conv2d(
                x.to(torch.float64),
                w.to(torch.float64),
                b.to(torch.float64),
                stride=layer["stride"],
                padding=layer["padding"],
                groups=layer["groups"],
            )
            a = torch.clamp(torch.round(z).to(torch.int64), min=0)
            x = torch.bitwise_right_shift(a, layer["shift"])
        pooled = x.sum(dim=(2, 3))
        scores_all.append((pooled @ w_fc_t + b_fc_int).squeeze(-1).numpy())
    return np.concatenate(scores_all, axis=0)


def run_quantized_solidity_reference(single_img_uint8_chw: np.ndarray) -> int:
    """Explicit pure-integer nested loop (zero floats) matching Solidity/Yul bit-for-bit."""
    x = single_img_uint8_chw.astype(np.int64)
    for layer in quant_conv_layers:
        w_q = layer["w_q"].astype(np.int64)
        b_q = layer["b_q"].astype(np.int64)
        s, p, g, k, shift = layer["stride"], layer["padding"], layer["groups"], layer["kernel_size"], layer["shift"]
        c_in, h_in, w_in = x.shape
        c_out = w_q.shape[0]
        h_out = (h_in + 2 * p - k) // s + 1
        w_out = (w_in + 2 * p - k) // s + 1
        out = np.zeros((c_out, h_out, w_out), dtype=np.int64)
        for co in range(c_out):
            for oy in range(h_out):
                for ox in range(w_out):
                    acc = int(b_q[co])
                    if g == 1:
                        for ci in range(c_in):
                            for ky in range(k):
                                iy = oy * s + ky - p
                                if 0 <= iy < h_in:
                                    for kx in range(k):
                                        ix = ox * s + kx - p
                                        if 0 <= ix < w_in:
                                            acc += int(x[ci, iy, ix]) * int(w_q[co, ci, ky, kx])
                    else:
                        for ky in range(k):
                            iy = oy * s + ky - p
                            if 0 <= iy < h_in:
                                for kx in range(k):
                                    ix = ox * s + kx - p
                                    if 0 <= ix < w_in:
                                        acc += int(x[co, iy, ix]) * int(w_q[co, 0, ky, kx])
                    if acc > 0:
                        out[co, oy, ox] = acc >> shift
        x = out
    pooled = x.sum(axis=(1, 2))
    score = int(b_fc_q[0])
    for i in range(len(pooled)):
        score += int(pooled[i]) * int(w_fc_q[0, i])
    return score


# Evaluate quantized Int8 model across ALL 3 held-out test benchmarks!
pet_te_scores = run_quantized_fast(cache["pet_te_imgs"])
for i in range(3):
    assert int(pet_te_scores[i]) == run_quantized_solidity_reference(cache["pet_te_imgs"][i]), "Bit-exact mismatch!"

c10_te_scores = run_quantized_fast(cache["c10_te_imgs"])
c100_te_scores = run_quantized_fast(cache["c100_te_imgs"])

pet_te_lbls = cache["pet_te_lbls"]
c10_te_lbls = cache["c10_te_lbls"]

pet_cat_rec = float((pet_te_scores[pet_te_lbls == CLS_CAT] > 0).mean())
pet_dog_rej = float((pet_te_scores[pet_te_lbls == CLS_DOG] <= 0).mean())
c10_cat_rec = float((c10_te_scores[c10_te_lbls == CLS_CAT] > 0).mean())
c10_dog_rej = float((c10_te_scores[c10_te_lbls == CLS_DOG] <= 0).mean())
c10_oth_rej = float((c10_te_scores[c10_te_lbls == CLS_OTHER] <= 0).mean())
c100_oth_rej = float((c100_te_scores <= 0).mean())

print("\n=== Quantized Int8 Held-Out Test Benchmarks (Bit-Exact Solidity Sim Verified!) ===")
print(f"1. Oxford-IIIT Pet Test ({len(pet_te_lbls):,} real photos):")
print(f"   - Real Cat Recall (Action A):      {pet_cat_rec * 100:.2f}%")
print(f"   - Real Dog Rejection (Action B):   {pet_dog_rej * 100:.2f}% (Dog->Cat FP: {(1 - pet_dog_rej) * 100:.2f}%)")
print(f"   - Balanced Cat vs Dog Accuracy:    {0.5 * (pet_cat_rec + pet_dog_rej) * 100:.2f}%")
print(f"2. CIFAR-10 Test (10,000 images):")
print(f"   - Cat Recall (Action A):           {c10_cat_rec * 100:.2f}%")
print(f"   - Dog Rejection (Action B):        {c10_dog_rej * 100:.2f}% (Dog->Cat FP: {(1 - c10_dog_rej) * 100:.2f}%)")
print(f"   - Other 8 Classes Rejection:       {c10_oth_rej * 100:.2f}%")
print(f"3. CIFAR-100 Test ({len(c100_te_scores):,} everyday objects/people/food/furniture):")
print(f"   - Non-Cat Rejection (Action B):    {c100_oth_rej * 100:.2f}%")

# 8. Export Packed Binary Blob (MCNN v3) for Monad SSTORE2 + JSON Manifest
# Header (16 bytes):
#   [0..3]  Magic "MCNN" (4B)
#   [4]     Version = 3 (1B) — 9-conv binary head
#   [5]     num_conv_layers = 9 (1B)
#   [6..14] 9x uint8 shifts (9B)
#   [15]    Reserved 0x00 (1B)
blob = bytearray()
blob.extend(b"MCNN")
blob.append(3)
blob.append(len(quant_conv_layers))
for layer in quant_conv_layers:
    blob.append(layer["shift"])
blob.append(0)
assert len(blob) == 16

manifest = {
    "format": "MCNN_v3",
    "num_conv_layers": len(quant_conv_layers),
    "input_shape_chw": [3, 32, 32],
    "input_bytes": 3 * 32 * 32,
    "total_macs": total_macs,
    "score_scale": round(score_scale, 4),
    "layers": [],
}

for layer in quant_conv_layers:
    w_offset = len(blob)
    w_bytes = layer["w_q"].tobytes()
    blob.extend(w_bytes)

    b_offset = len(blob)
    for val in layer["b_q"]:
        blob.extend(int(val).to_bytes(4, byteorder="big", signed=True))

    manifest["layers"].append({
        "name": layer["name"],
        "type": "depthwise_conv2d" if layer["groups"] > 1 else "conv2d",
        "w_shape": list(layer["w_q"].shape),
        "stride": layer["stride"],
        "padding": layer["padding"],
        "groups": layer["groups"],
        "shift": layer["shift"],
        "w_offset": w_offset,
        "w_bytes": len(w_bytes),
        "b_offset": b_offset,
        "b_bytes": len(layer["b_q"]) * 4,
        "out_shape": layer["out_shape"],
        "macs": layer["macs"],
    })

fc_w_offset = len(blob)
fc_w_bytes = w_fc_q.tobytes()
blob.extend(fc_w_bytes)
fc_b_offset = len(blob)
blob.extend(int(b_fc_q[0]).to_bytes(4, byteorder="big", signed=True))

manifest["layers"].append({
    "name": "fc",
    "type": "linear",
    "w_shape": list(w_fc_q.shape),
    "w_offset": fc_w_offset,
    "w_bytes": len(fc_w_bytes),
    "b_offset": fc_b_offset,
    "b_bytes": 4,
    "macs": int(w_fc_q.shape[1]),
})
manifest["total_bytes"] = len(blob)

with open(BIN_PATH, "wb") as f:
    f.write(blob)
with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

print("\n--- Monad L1 Resource Summary (MCNN v3) ---")
print(f"Weights Blob Size:    {len(blob):,} bytes ({len(blob) / 1024:.2f} KB / 128 KB SSTORE2 limit)")
print(f"Total Inference MACs: {total_macs:,} (~16-22M gas in optimized Yul / 30M tx gas limit)")
print(f"Calldata Input Size:  3,072 bytes (32x32x3 RGB uint8, ~49k gas)")
print(f"Score Scale:          {score_scale:,.2f} (logit = score / score_scale)")
print(f"Saved binary:         {BIN_PATH}")
print(f"Saved manifest:       {META_PATH}")
print("Hex prefix:", "0x" + blob[:32].hex() + "...")
