# %%
# pip install -U torch torchvision segmentation-models-pytorch albumentations opencv-python tqdm

# %%
# !unzip coco.zip

# %%
import json
import os
import re
import pandas as pd

COCO_JSON = "Coco/train/_annotations.coco.json"  # change if needed

with open(COCO_JSON, "r") as f:
    coco = json.load(f)

images = coco["images"]
annotations = coco["annotations"]

# count anns per coco image_id
ann_count = {}
for a in annotations:
    ann_count[a["image_id"]] = ann_count.get(a["image_id"], 0) + 1

rows = []
for im in images:
    coco_image_id = im["id"]
    rf_file = im.get("file_name", "")
    extra_name = im.get("extra", {}).get("name", "")  # expected: RGB_1.png

    # robust parse of numeric image_id from extra name
    # RGB_123.png -> 123
    m = re.search(r"RGB_(\d+)\.png", extra_name)
    image_id = int(m.group(1)) if m else None

    rows.append({
        "coco_image_id": coco_image_id,
        "image_id": image_id,
        "extra_name": extra_name,
        "roboflow_file": rf_file,
        "height": im.get("height"),
        "width": im.get("width"),
        "num_annotations": ann_count.get(coco_image_id, 0),
    })

df_map = pd.DataFrame(rows).sort_values("image_id", na_position="last").reset_index(drop=True)

print("Total COCO images:", len(df_map))
print("Mapped image_id rows:", df_map["image_id"].notna().sum())
print("Rows with >=1 annotation:", (df_map["num_annotations"] > 0).sum())
print("\nSample:")
print(df_map.head(10))

# optional: save mapping for reuse
df_map.to_csv("coco_image_mapping.csv", index=False)
print("\nSaved: coco_image_mapping.csv")

# %%
import json
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

COCO_JSON = "Coco/train/_annotations.coco.json"   # change if needed
MASK_DIR = "Coco/train/masks"
os.makedirs(MASK_DIR, exist_ok=True)

with open(COCO_JSON, "r") as f:
    coco = json.load(f)

# index annotations by image_id
anns_by_img = {}
for ann in coco["annotations"]:
    anns_by_img.setdefault(ann["image_id"], []).append(ann)

# helper: extra.name -> numeric image_id
def parse_image_id(extra_name):
    # expects RGB_123.png
    return int(extra_name.replace("RGB_", "").replace(".png", ""))

saved = 0
for im in coco["images"]:
    coco_img_id = im["id"]
    H, W = im["height"], im["width"]
    extra_name = im.get("extra", {}).get("name", "")
    if not extra_name:
        continue

    image_id = parse_image_id(extra_name)
    anns = anns_by_img.get(coco_img_id, [])
    if not anns:
        continue

    mask = np.zeros((H, W), dtype=np.uint8)

    for ann in anns:
        # each ann["segmentation"] is list of polygons
        for poly in ann["segmentation"]:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            pts = np.round(pts).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)

    out_path = os.path.join(MASK_DIR, f"mask_{image_id}.png")
    cv2.imwrite(out_path, mask * 255)  # save as 0/255 png
    saved += 1

print("Masks saved:", saved)
print("Mask folder:", MASK_DIR)

# quick visual check for one sample
sample_id = 28
sample_mask_path = os.path.join(MASK_DIR, f"mask_{sample_id}.png")
m = cv2.imread(sample_mask_path, cv2.IMREAD_GRAYSCALE)

print("Sample mask exists:", os.path.exists(sample_mask_path))
print("Sample mask shape:", None if m is None else m.shape)
print("Sample mask unique values:", None if m is None else np.unique(m))


# %%
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

TRAIN_RGB_IMGS_DIR = "./Training/RGBImages"   # update if needed
MASK_DIR = "Coco/train/masks"

def show_overlay(image_id, alpha=0.35):
    rgb_path = os.path.join(TRAIN_RGB_IMGS_DIR, f"RGB_{image_id}.png")
    mask_path = os.path.join(MASK_DIR, f"mask_{image_id}.png")

    rgb = cv2.cvtColor(cv2.imread(rgb_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if rgb is None:
        raise FileNotFoundError(rgb_path)
    if mask is None:
        raise FileNotFoundError(mask_path)

    mask_bin = (mask > 0).astype(np.uint8)

    overlay = rgb.copy()
    overlay[mask_bin == 1] = (0.7 * overlay[mask_bin == 1] + 0.3 * np.array([255, 0, 0])).astype(np.uint8)

    plt.figure(figsize=(14, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(rgb)
    plt.title(f"RGB {image_id}")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title("Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    print("Mask coverage %:", round(100 * mask_bin.mean(), 2))

# check a few
for i in [28, 275, 285]:
    show_overlay(i)


# %%
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

TRAIN_RGB_IMGS_DIR = "./Training/RGBImages"
TRAIN_DEPTH_IMGS_DIR = "./Training/DepthImages"
MASK_DIR = "Coco/train/masks"

def load_masked_rgbd_crop(image_id, pad=20):
    rgb_path = os.path.join(TRAIN_RGB_IMGS_DIR, f"RGB_{image_id}.png")
    depth_path = os.path.join(TRAIN_DEPTH_IMGS_DIR, f"Depth_{image_id}.png")
    mask_path = os.path.join(MASK_DIR, f"mask_{image_id}.png")

    rgb = cv2.cvtColor(cv2.imread(rgb_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)  # uint16
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if rgb is None or depth is None or mask is None:
        raise FileNotFoundError(f"Missing file for image_id={image_id}")

    mask_bin = (mask > 0).astype(np.uint8)

    # masked images
    rgb_masked = rgb.copy()
    rgb_masked[mask_bin == 0] = 0

    depth_masked = depth.copy()
    depth_masked[mask_bin == 0] = 0

    # bbox from mask
    ys, xs = np.where(mask_bin > 0)
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()

    # add padding
    y1 = max(0, y1 - pad)
    y2 = min(mask_bin.shape[0] - 1, y2 + pad)
    x1 = max(0, x1 - pad)
    x2 = min(mask_bin.shape[1] - 1, x2 + pad)

    rgb_crop = rgb_masked[y1:y2+1, x1:x2+1]
    depth_crop = depth_masked[y1:y2+1, x1:x2+1]
    mask_crop = mask_bin[y1:y2+1, x1:x2+1]

    return rgb_crop, depth_crop, mask_crop, (x1, y1, x2, y2)

# quick test
image_id = 28
rgb_crop, depth_crop, mask_crop, bbox = load_masked_rgbd_crop(image_id, pad=20)

plt.figure(figsize=(14, 4))
plt.subplot(1, 3, 1)
plt.imshow(rgb_crop)
plt.title("RGB masked crop")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(depth_crop, cmap="viridis")
plt.title("Depth masked crop")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(mask_crop, cmap="gray")
plt.title("Mask crop")
plt.axis("off")

plt.tight_layout()
plt.show()

print("bbox:", bbox)
print("rgb_crop shape:", rgb_crop.shape)
print("depth_crop shape:", depth_crop.shape)
print("valid depth in crop:", int(np.count_nonzero(depth_crop)))


# %%
# train_segmentation.py
# pip install -U torch torchvision segmentation-models-pytorch albumentations opencv-python tqdm

import os
import re
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm
from dataclasses import dataclass
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import albumentations as A


@dataclass
class CFG:
    seed: int = 42
    device: str = "cuda"
    num_workers: int = 8
    batch_size: int = 4
    epochs: int = 50
    lr: float = 3e-4
    img_size: int = 768
    threshold: float = 0.5

    train_rgb_dir: str = "./Training/RGBImages"
    train_mask_dir: str = "./Coco/train/masks"
    test_rgb_dir: str = "./Test/RGBImages"
    final_rgb_dir: str = "./Final/RGBImages"

    save_dir: str = "./seg_ckpt"
    best_path: str = "./seg_ckpt/best_unetpp.pth"
    test_out_dir: str = "./Coco/test_pred_masks"
    final_out_dir: str = "./Coco/final_pred_masks"


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_id_from_name(path):
    # RGB_123.png or mask_123.png
    m = re.search(r"_(\d+)\.png$", os.path.basename(path))
    return int(m.group(1)) if m else None


class LettuceSegDataset(Dataset):
    def __init__(self, ids, rgb_dir, mask_dir, aug=None):
        self.ids = ids
        self.rgb_dir = rgb_dir
        self.mask_dir = mask_dir
        self.aug = aug

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        image_id = self.ids[i]
        rgb_path = os.path.join(self.rgb_dir, f"RGB_{image_id}.png")
        mask_path = os.path.join(self.mask_dir, f"mask_{image_id}.png")

        img = cv2.cvtColor(cv2.imread(rgb_path), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.float32)

        if self.aug:
            out = self.aug(image=img, mask=mask)
            img, mask = out["image"], out["mask"]

        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # C,H,W
        mask = np.expand_dims(mask, 0)      # 1,H,W

        return torch.tensor(img), torch.tensor(mask)


def get_augs(size):
    train_aug = A.Compose([
        A.Resize(size, size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomRotate90(p=0.3),
        A.ShiftScaleRotate(shift_limit=0.06, scale_limit=0.15, rotate_limit=20, p=0.6, border_mode=cv2.BORDER_REFLECT),
        A.RandomBrightnessContrast(p=0.4),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    ])
    val_aug = A.Compose([A.Resize(size, size)])
    return train_aug, val_aug


def dice_iou_from_logits(logits, targets, thr=0.5, eps=1e-7):
    probs = torch.sigmoid(logits)
    preds = (probs > thr).float()

    inter = (preds * targets).sum(dim=(1,2,3))
    union = (preds + targets - preds * targets).sum(dim=(1,2,3))
    iou = ((inter + eps) / (union + eps)).mean().item()

    den = preds.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3))
    dice = ((2 * inter + eps) / (den + eps)).mean().item()
    return dice, iou


def train_one_epoch(model, loader, optimizer, scaler, bce, dice_loss, device):
    model.train()
    total_loss = 0.0
    for x, y in tqdm(loader, leave=False):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            logits = model(x)
            loss = 0.5 * bce(logits, y) + 0.5 * dice_loss(logits, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, bce, dice_loss, device, thr):
    model.eval()
    total_loss, dices, ious = 0.0, [], []
    for x, y in tqdm(loader, leave=False):
        x, y = x.to(device), y.to(device)
        with torch.cuda.amp.autocast():
            logits = model(x)
            loss = 0.5 * bce(logits, y) + 0.5 * dice_loss(logits, y)

        d, i = dice_iou_from_logits(logits, y, thr)
        dices.append(d)
        ious.append(i)
        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset), float(np.mean(dices)), float(np.mean(ious))


def build_model():
    return smp.UnetPlusPlus(
        encoder_name="timm-efficientnet-b5",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    )


@torch.no_grad()
def predict_folder(model, rgb_dir, out_dir, size, thr, device):
    os.makedirs(out_dir, exist_ok=True)
    rgb_paths = sorted(glob(os.path.join(rgb_dir, "RGB_*.png")))

    for p in tqdm(rgb_paths, desc=f"Predict {os.path.basename(out_dir)}"):
        image_id = parse_id_from_name(p)
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        x = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None]
        x = torch.tensor(x, device=device)

        logits = model(x)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        mask = (prob > thr).astype(np.uint8) * 255
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # cleanup
        k = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

        cv2.imwrite(os.path.join(out_dir, f"mask_{image_id}.png"), mask)


def main():
    cfg = CFG()
    os.makedirs(cfg.save_dir, exist_ok=True)
    set_seed(cfg.seed)

    mask_paths = sorted(glob(os.path.join(cfg.train_mask_dir, "mask_*.png")))
    ids = sorted([parse_id_from_name(p) for p in mask_paths if parse_id_from_name(p) is not None])

    tr_ids, va_ids = train_test_split(ids, test_size=0.2, random_state=cfg.seed)
    train_aug, val_aug = get_augs(cfg.img_size)

    tr_ds = LettuceSegDataset(tr_ids, cfg.train_rgb_dir, cfg.train_mask_dir, aug=train_aug)
    va_ds = LettuceSegDataset(va_ids, cfg.train_rgb_dir, cfg.train_mask_dir, aug=val_aug)

    tr_loader = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

    model = build_model().to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    bce = nn.BCEWithLogitsLoss()
    dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)
    scaler = torch.cuda.amp.GradScaler()

    best_iou = -1.0
    patience, bad = 12, 0

    for epoch in range(1, cfg.epochs + 1):
        tr_loss = train_one_epoch(model, tr_loader, optimizer, scaler, bce, dice_loss, cfg.device)
        va_loss, va_dice, va_iou = validate(model, va_loader, bce, dice_loss, cfg.device, cfg.threshold)
        scheduler.step()

        print(f"Epoch {epoch:02d} | tr_loss {tr_loss:.4f} | va_loss {va_loss:.4f} | va_dice {va_dice:.4f} | va_iou {va_iou:.4f}")

        if va_iou > best_iou:
            best_iou = va_iou
            bad = 0
            torch.save(model.state_dict(), cfg.best_path)
            print(f"Saved best: {cfg.best_path} (IoU={best_iou:.4f})")
        else:
            bad += 1
            if bad >= patience:
                print("Early stopping.")
                break

    # inference on test/final
    model.load_state_dict(torch.load(cfg.best_path, map_location=cfg.device))
    model.eval()

    predict_folder(model, cfg.test_rgb_dir, cfg.test_out_dir, cfg.img_size, cfg.threshold, cfg.device)
    predict_folder(model, cfg.final_rgb_dir, cfg.final_out_dir, cfg.img_size, cfg.threshold, cfg.device)

    print("Done.")
    print("Test masks ->", cfg.test_out_dir)
    print("Final masks ->", cfg.final_out_dir)


if __name__ == "__main__":
    main()


# %%
import os
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt

TEST_RGB_IMGS_DIR = "./Test/RGBImages"
FINAL_RGB_IMGS_DIR = "./Final/RGBImages"
TEST_MASK_DIR = "./Coco/test_pred_masks"
FINAL_MASK_DIR = "./Coco/final_pred_masks"

def show_overlay(split="test", image_id=61, alpha=0.35):
    if split == "test":
        rgb_path = os.path.join(TEST_RGB_IMGS_DIR, f"RGB_{image_id}.png")
        mask_path = os.path.join(TEST_MASK_DIR, f"mask_{image_id}.png")
    else:
        rgb_path = os.path.join(FINAL_RGB_IMGS_DIR, f"RGB_{image_id}.png")
        mask_path = os.path.join(FINAL_MASK_DIR, f"mask_{image_id}.png")

    rgb = cv2.cvtColor(cv2.imread(rgb_path), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    m = (mask > 127)

    over = rgb.copy()
    over[m] = (0.7 * over[m] + 0.3 * np.array([255, 0, 0])).astype(np.uint8)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1); plt.imshow(rgb); plt.title(f"{split} RGB {image_id}"); plt.axis("off")
    plt.subplot(1, 3, 2); plt.imshow(mask, cmap="gray"); plt.title("Pred Mask"); plt.axis("off")
    plt.subplot(1, 3, 3); plt.imshow(over); plt.title("Overlay"); plt.axis("off")
    plt.tight_layout(); plt.show()

    print("coverage %:", round(100 * m.mean(), 2))

# examples
show_overlay("test", 61)
show_overlay("test", 314)
show_overlay("final", 45)
show_overlay("final", 52)


# %%
import os
import cv2
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# ---------------- paths ----------------
TRAIN_CSV = "./Training/Train.csv"
TEST_CSV = "./Test/Test.csv"
FINAL_CSV = "./Final/final.csv"

TRAIN_RGB = "./Training/RGBImages"
TRAIN_DEPTH = "./Training/DepthImages"
TRAIN_MASK = "./Coco/train/masks"

TEST_RGB = "./Test/RGBImages"
TEST_DEPTH = "./Test/DepthImages"
TEST_MASK = "./Coco/test_pred_masks"

FINAL_RGB = "./Final/RGBImages"
FINAL_DEPTH = "./Final/DepthImages"
FINAL_MASK = "./Coco/final_pred_masks"

# ---------------- feature extraction ----------------
def extract_masked_features(image_id, rgb_dir, depth_dir, mask_dir, pad=20):
    rgb_path = os.path.join(rgb_dir, f"RGB_{image_id}.png")
    depth_path = os.path.join(depth_dir, f"Depth_{image_id}.png")
    mask_path = os.path.join(mask_dir, f"mask_{image_id}.png")

    rgb = cv2.cvtColor(cv2.imread(rgb_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if rgb is None or depth is None or mask is None:
        return None

    m = (mask > 127).astype(np.uint8)
    ys, xs = np.where(m > 0)
    if len(xs) == 0:
        return None

    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()
    y1 = max(0, y1 - pad); y2 = min(m.shape[0] - 1, y2 + pad)
    x1 = max(0, x1 - pad); x2 = min(m.shape[1] - 1, x2 + pad)

    rgb = rgb[y1:y2+1, x1:x2+1]
    depth = depth[y1:y2+1, x1:x2+1]
    m = m[y1:y2+1, x1:x2+1]

    rgb_masked = rgb.copy()
    rgb_masked[m == 0] = 0
    depth_valid = depth[(m > 0) & (depth > 0)]

    # geometry
    area = float(m.sum())
    h, w = m.shape
    bbox_area = float(h * w)
    fill = area / (bbox_area + 1e-8)

    # RGB stats in mask
    pix = rgb[m > 0].astype(np.float32)
    r, g, b = pix[:, 0], pix[:, 1], pix[:, 2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hsv_pix = hsv[m > 0].astype(np.float32)

    feat = {
        "image_id": image_id,
        "mask_area": area,
        "bbox_w": float(w),
        "bbox_h": float(h),
        "bbox_aspect": float(w / (h + 1e-8)),
        "fill_ratio": float(fill),

        "r_mean": float(r.mean()), "g_mean": float(g.mean()), "b_mean": float(b.mean()),
        "r_std": float(r.std()),   "g_std": float(g.std()),   "b_std": float(b.std()),
        "h_mean": float(hsv_pix[:,0].mean()), "s_mean": float(hsv_pix[:,1].mean()), "v_mean": float(hsv_pix[:,2].mean()),
        "h_std": float(hsv_pix[:,0].std()),   "s_std": float(hsv_pix[:,1].std()),   "v_std": float(hsv_pix[:,2].std()),
    }

    if len(depth_valid) == 0:
        feat.update({
            "depth_valid_ratio": 0.0,
            "depth_mean": np.nan, "depth_std": np.nan, "depth_median": np.nan,
            "depth_p10": np.nan, "depth_p90": np.nan, "depth_min": np.nan, "depth_max": np.nan,
        })
    else:
        d = depth_valid.astype(np.float32)
        feat.update({
            "depth_valid_ratio": float(len(d) / (area + 1e-8)),
            "depth_mean": float(d.mean()),
            "depth_std": float(d.std()),
            "depth_median": float(np.median(d)),
            "depth_p10": float(np.percentile(d, 10)),
            "depth_p90": float(np.percentile(d, 90)),
            "depth_min": float(d.min()),
            "depth_max": float(d.max()),
        })

    return feat

def build_feat(df_ids, rgb_dir, depth_dir, mask_dir):
    rows = []
    for image_id in df_ids["image_id"].astype(int).tolist():
        f = extract_masked_features(image_id, rgb_dir, depth_dir, mask_dir, pad=20)
        if f is not None:
            rows.append(f)
    return pd.DataFrame(rows)

train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)
final_df = pd.read_csv(FINAL_CSV)
train_df = train_df[train_df["image_id"] != 332].copy()

train_feat = build_feat(train_df[["image_id"]], TRAIN_RGB, TRAIN_DEPTH, TRAIN_MASK)
test_feat  = build_feat(test_df[["image_id"]], TEST_RGB, TEST_DEPTH, TEST_MASK)
final_feat = build_feat(final_df[["image_id"]], FINAL_RGB, FINAL_DEPTH, FINAL_MASK)

# ---------------- train/eval ----------------
df = train_df[["image_id", "DryWeightShoot"]].merge(train_feat, on="image_id", how="inner")
y = df["DryWeightShoot"].values
feature_cols = [c for c in df.columns if c not in ["image_id", "DryWeightShoot"]]
X = df[feature_cols]

models = {
    "hgb": HistGradientBoostingRegressor(random_state=42, max_depth=6, learning_rate=0.05, max_iter=800),
    "rf": RandomForestRegressor(n_estimators=800, random_state=42, n_jobs=-1),
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof = {k: np.zeros(len(X), dtype=np.float32) for k in models}

for fold, (tr, va) in enumerate(kf.split(X), 1):
    X_tr, X_va = X.iloc[tr], X.iloc[va]
    y_tr, y_va = y[tr], y[va]

    for name, m in models.items():
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", m),
        ])
        pipe.fit(X_tr, y_tr)
        p = pipe.predict(X_va)
        oof[name][va] = p

blend = 0.6 * oof["hgb"] + 0.4 * oof["rf"]
print("CV MAE hgb :", mean_absolute_error(y, oof["hgb"]))
print("CV MAE rf  :", mean_absolute_error(y, oof["rf"]))
print("CV MAE blend:", mean_absolute_error(y, blend))

# ---------------- fit full + predict ----------------
X_test = test_df[["image_id"]].merge(test_feat, on="image_id", how="left")[feature_cols]
X_final = final_df[["image_id"]].merge(final_feat, on="image_id", how="left")[feature_cols]

full_preds_test = {}
full_preds_final = {}
for name, m in models.items():
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("m", m),
    ])
    pipe.fit(X, y)
    full_preds_test[name] = pipe.predict(X_test)
    full_preds_final[name] = pipe.predict(X_final)

pred_test = 0.6 * full_preds_test["hgb"] + 0.4 * full_preds_test["rf"]
pred_final = 0.6 * full_preds_final["hgb"] + 0.4 * full_preds_final["rf"]

ymin, ymax = y.min(), y.max()
pred_test = np.clip(pred_test, ymin, ymax)
pred_final = np.clip(pred_final, ymin, ymax)

sub_test = test_df.copy()
sub_test["DryWeightShoot"] = pred_test
sub_final = final_df.copy()
sub_final["DryWeightShoot"] = pred_final

sub_test.to_csv("submission_test_masked.csv", index=False)
sub_final.to_csv("submission_final_masked.csv", index=False)

print("Saved: submission_test_masked.csv", sub_test.shape)
print("Saved: submission_final_masked.csv", sub_final.shape)
print(sub_test.head())


# %%
import os
import cv2
import numpy as np
import pandas as pd

# ---------------- Paths ----------------
TRAIN_RGB = "./Training/RGBImages"
TRAIN_DEPTH = "./Training/DepthImages"
TRAIN_MASK = "./Coco/train/masks"

TEST_RGB = "./Test/RGBImages"
TEST_DEPTH = "./Test/DepthImages"
TEST_MASK = "./Coco/test_pred_masks"

FINAL_RGB = "./Final/RGBImages"
FINAL_DEPTH = "./Final/DepthImages"
FINAL_MASK = "./Coco/final_pred_masks"

TRAIN_CSV = "./Training/Train.csv"
TEST_CSV = "./Test/Test.csv"
FINAL_CSV = "./Final/final.csv"

DEPTH_SCALE = 0.001  # mm -> m (from dataset info)


def safe_stats(arr, prefix):
    if arr.size == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_p10": np.nan,
            f"{prefix}_p90": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
        }
    return {
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_std": float(np.std(arr)),
        f"{prefix}_median": float(np.median(arr)),
        f"{prefix}_p10": float(np.percentile(arr, 10)),
        f"{prefix}_p90": float(np.percentile(arr, 90)),
        f"{prefix}_min": float(np.min(arr)),
        f"{prefix}_max": float(np.max(arr)),
    }


def extract_features(image_id, rgb_dir, depth_dir, mask_dir):
    rgb_path = os.path.join(rgb_dir, f"RGB_{image_id}.png")
    depth_path = os.path.join(depth_dir, f"Depth_{image_id}.png")
    mask_path = os.path.join(mask_dir, f"mask_{image_id}.png")

    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if rgb is None or depth is None or mask is None:
        return None

    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    mask_bin = (mask > 127).astype(np.uint8)

    ys, xs = np.where(mask_bin > 0)
    if len(xs) == 0:
        return None

    # Geometry
    area = float(mask_bin.sum())
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()
    bbox_w = float(x2 - x1 + 1)
    bbox_h = float(y2 - y1 + 1)
    bbox_area = bbox_w * bbox_h
    fill_ratio = area / (bbox_area + 1e-8)
    aspect_ratio = bbox_w / (bbox_h + 1e-8)

    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 0:
        c = max(contours, key=cv2.contourArea)
        perimeter = float(cv2.arcLength(c, True))
        hull = cv2.convexHull(c)
        hull_area = float(cv2.contourArea(hull))
    else:
        perimeter, hull_area = 0.0, 0.0

    circularity = (4.0 * np.pi * area) / (perimeter * perimeter + 1e-8)
    solidity = area / (hull_area + 1e-8)

    # RGB pixels in mask
    pix = rgb[mask_bin > 0].astype(np.float32)
    r, g, b = pix[:, 0], pix[:, 1], pix[:, 2]

    # Color indices
    rg_ratio = float(np.mean(r / (g + 1e-6)))
    gb_ratio = float(np.mean(g / (b + 1e-6)))
    exg = 2 * g - r - b
    exr = 1.4 * r - g
    ndi = (g - r) / (g + r + 1e-6)

    # HSV
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h = hsv[..., 0][mask_bin > 0]
    s = hsv[..., 1][mask_bin > 0]
    v = hsv[..., 2][mask_bin > 0]

    # Edges (on grayscale masked crop)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_masked = gray.copy()
    gray_masked[mask_bin == 0] = 0
    edges = cv2.Canny(gray_masked, 60, 120)
    edge_density = float(np.sum(edges > 0) / (area + 1e-8))

    # Depth in mask
    depth_valid = depth[(mask_bin > 0) & (depth > 0)].astype(np.float32)
    depth_m = depth_valid * DEPTH_SCALE

    # Volume proxy (background - depth)
    if depth_valid.size > 0:
        bg_ref = float(np.percentile(depth_valid, 95))
        volume_proxy = float(np.sum(np.clip(bg_ref - depth_valid, 0, None)))
        valid_depth_ratio = float(depth_valid.size / (area + 1e-8))
    else:
        volume_proxy = np.nan
        valid_depth_ratio = 0.0

    feats = {
        "image_id": int(image_id),

        "mask_area_px": area,
        "bbox_w_px": bbox_w,
        "bbox_h_px": bbox_h,
        "bbox_aspect": aspect_ratio,
        "fill_ratio": fill_ratio,
        "perimeter_px": perimeter,
        "circularity": float(circularity),
        "solidity": float(solidity),
        "edge_density": edge_density,

        "rg_ratio": rg_ratio,
        "gb_ratio": gb_ratio,
        "exg_mean": float(np.mean(exg)),
        "exr_mean": float(np.mean(exr)),
        "ndi_mean": float(np.mean(ndi)),

        "depth_valid_ratio": valid_depth_ratio,
        "volume_proxy": volume_proxy,
    }

    feats.update(safe_stats(r, "r"))
    feats.update(safe_stats(g, "g"))
    feats.update(safe_stats(b, "b"))
    feats.update(safe_stats(h, "h"))
    feats.update(safe_stats(s, "s"))
    feats.update(safe_stats(v, "v"))
    feats.update(safe_stats(depth_m, "depth_m"))

    return feats


def build_features(df_ids, rgb_dir, depth_dir, mask_dir):
    rows = []
    for image_id in df_ids["image_id"].astype(int).tolist():
        f = extract_features(image_id, rgb_dir, depth_dir, mask_dir)
        if f is not None:
            rows.append(f)
    return pd.DataFrame(rows)


# IDs from provided csvs
train_ids = pd.read_csv(TRAIN_CSV)[["image_id"]]
train_ids = train_ids[train_ids["image_id"] != 332].reset_index(drop=True)

test_ids = pd.read_csv(TEST_CSV)[["image_id"]]
final_ids = pd.read_csv(FINAL_CSV)[["image_id"]]

# Extract
train_feat = build_features(train_ids, TRAIN_RGB, TRAIN_DEPTH, TRAIN_MASK)
test_feat = build_features(test_ids, TEST_RGB, TEST_DEPTH, TEST_MASK)
final_feat = build_features(final_ids, FINAL_RGB, FINAL_DEPTH, FINAL_MASK)

# Save
train_feat.to_csv("train_mask_image_features.csv", index=False)
test_feat.to_csv("test_mask_image_features.csv", index=False)
final_feat.to_csv("final_mask_image_features.csv", index=False)

print("Saved train_mask_image_features.csv:", train_feat.shape)
print("Saved test_mask_image_features.csv :", test_feat.shape)
print("Saved final_mask_image_features.csv:", final_feat.shape)
print("\nNaNs in train:")
print(train_feat.isna().sum().sort_values(ascending=False).head(10))
print("\nHead:")
print(train_feat.head(3))



