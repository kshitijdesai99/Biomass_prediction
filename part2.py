# %%
# ============================================================
# 0) Imports + Config
# ============================================================
import os
import random
import joblib
from copy import deepcopy
import numpy as np
import pandas as pd
import cv2
import albumentations as A

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import timm

torch.backends.cudnn.benchmark = True

CFG = {
    "seeds": [52],
    "n_splits": 5,
    "batch_size": 4,
    "epochs": 100,
    "l1_finetune_last": 8,       # last N epochs use pure L1
    "num_workers": 4,

    "img_global": 384,
    "img_local": 512,

    "global_backbone": "convnext_small",   # if available: convnextv2_small
    "local_backbone": "resnet18",

    "lr_adapter": 2e-4,
    "lr_backbone": 2e-5,
    "weight_decay": 1e-5,

    "early_patience": 20,
    "min_delta": 0.001,
    "grad_clip": 1.0,

    "lambda_s1": 0.8,
    "lambda_mape": 0.2,
    "mape_eps": 0.1,
    "aux_ce_w": 0.15,

    "mixup_alpha": 0.4,
    "mixup_p": 0.5,
    "mixup_off_last": 8,         # disable mixup in final epochs

    "aux_ce_off_last": 8,        # disable aux CE in final epochs
    "use_target_log1p": False,   # keep training in original target space
    "use_target_zscore": False,
    "use_ema": False,
    "ema_decay": 0.9995,
    "use_tta": True,   # simple horizontal flip TTA for infer
    "ckpt_root": "./checkpoints_full_v3",
}

PATHS = {
    "train_csv": "./Training/Train.csv",
    "test_csv": "./Test/Test.csv",
    "final_csv": "./Final/final.csv",

    "train_rgb": "./Training/RGBImages",
    "train_depth": "./Training/DepthImages",
    "train_mask": "./Coco/train/masks",

    "test_rgb": "./Test/RGBImages",
    "test_depth": "./Test/DepthImages",
    "test_mask": "./Coco/test_pred_masks",

    "final_rgb": "./Final/RGBImages",
    "final_depth": "./Final/DepthImages",
    "final_mask": "./Coco/final_pred_masks",

    "train_feat": "train_mask_image_features.csv",
    "test_feat": "test_mask_image_features.csv",
    "final_feat": "final_mask_image_features.csv",
}

device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"
print("device:", device)


# ============================================================
# 1) Utils
# ============================================================
def seed_all(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def normalize_depth(depth_u16: np.ndarray) -> np.ndarray:
    d = depth_u16.astype(np.float32)
    valid = d > 0
    if np.any(valid):
        p99 = np.percentile(d[valid], 99)
        d = np.clip(d, 0, p99) / (p99 + 1e-6)
    else:
        d = np.zeros_like(d, dtype=np.float32)
    return d

def loader_kwargs():
    kw = dict(num_workers=CFG["num_workers"], pin_memory=True)
    if CFG["num_workers"] > 0:
        kw["persistent_workers"] = True
        kw["prefetch_factor"] = 2
    return kw

def sample_mixup_lambda(alpha: float):
    if alpha <= 0:
        return 1.0
    lam = np.random.beta(alpha, alpha)
    return float(max(lam, 1.0 - lam))


def encode_target(y: torch.Tensor, mu: float, sigma: float) -> torch.Tensor:
    if CFG["use_target_log1p"]:
        y = torch.log1p(torch.clamp(y, min=0.0))
    if CFG["use_target_zscore"]:
        y = (y - mu) / sigma
    return y


def decode_target(y: torch.Tensor, mu: float, sigma: float) -> torch.Tensor:
    if CFG["use_target_zscore"]:
        y = y * sigma + mu
    if CFG["use_target_log1p"]:
        y = torch.expm1(y)
    return torch.clamp(y, min=0.0)


# ============================================================
# 2) DataFrames
# ============================================================
train_y = pd.read_csv(PATHS["train_csv"])
train_y = train_y[train_y["image_id"] != 332].copy()  # required

test_ids = pd.read_csv(PATHS["test_csv"])[["image_id"]].copy()
final_ids = pd.read_csv(PATHS["final_csv"])[["image_id"]].copy()

train_feat = pd.read_csv(PATHS["train_feat"])
test_feat = pd.read_csv(PATHS["test_feat"])
final_feat = pd.read_csv(PATHS["final_feat"])

train_df = train_y[["image_id", "DryWeightShoot"]].merge(train_feat, on="image_id", how="inner")
test_df = test_ids.merge(test_feat, on="image_id", how="inner")
final_df = final_ids.merge(final_feat, on="image_id", how="inner")

# feature alignment
feature_cols = [c for c in train_df.columns if c not in ["image_id", "DryWeightShoot"]]
for c in feature_cols:
    if c not in test_df.columns:
        test_df[c] = 0.0
    if c not in final_df.columns:
        final_df[c] = 0.0

test_df = test_df[["image_id"] + feature_cols]
final_df = final_df[["image_id"] + feature_cols]
train_df = train_df[["image_id", "DryWeightShoot"] + feature_cols]

# bins for stratification and aux head
n_bins = min(10, max(2, len(train_df) // CFG["n_splits"]))
train_df["target_bin"] = pd.qcut(train_df["DryWeightShoot"], q=n_bins, labels=False, duplicates="drop")
num_bins = int(train_df["target_bin"].nunique())

ymin, ymax = float(train_df["DryWeightShoot"].min()), float(train_df["DryWeightShoot"].max())

print("train:", train_df.shape, "test:", test_df.shape, "final:", final_df.shape)
print("features:", len(feature_cols), "bins:", num_bins)


# ============================================================
# 3) Augmentations (aspect ratio preserving)
# ============================================================
global_geo_train = A.Compose(
    [
        A.LongestMaxSize(max_size=CFG["img_global"], interpolation=cv2.INTER_LINEAR),
        A.PadIfNeeded(
            min_height=CFG["img_global"],
            min_width=CFG["img_global"],
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=0,
        ),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.RandomRotate90(p=0.2),
    ],
    additional_targets={"depth": "image", "mask": "mask"},
)

global_geo_val = A.Compose(
    [
        A.LongestMaxSize(max_size=CFG["img_global"], interpolation=cv2.INTER_LINEAR),
        A.PadIfNeeded(
            min_height=CFG["img_global"],
            min_width=CFG["img_global"],
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=0,
        ),
    ],
    additional_targets={"depth": "image", "mask": "mask"},
)

local_geo_train = A.Compose(
    [
        A.LongestMaxSize(max_size=CFG["img_local"], interpolation=cv2.INTER_LINEAR),
        A.PadIfNeeded(
            min_height=CFG["img_local"],
            min_width=CFG["img_local"],
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=0,
        ),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.RandomRotate90(p=0.2),
    ],
    additional_targets={"depth": "image", "mask": "mask"},
)

local_geo_val = A.Compose(
    [
        A.LongestMaxSize(max_size=CFG["img_local"], interpolation=cv2.INTER_LINEAR),
        A.PadIfNeeded(
            min_height=CFG["img_local"],
            min_width=CFG["img_local"],
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=0,
        ),
    ],
    additional_targets={"depth": "image", "mask": "mask"},
)

rgb_color_aug = A.Compose([
    A.RandomBrightnessContrast(p=0.3),
])


# ============================================================
# 4) Dataset
# ============================================================
class LettuceDataset(Dataset):
    def __init__(
        self,
        df_rows: pd.DataFrame,
        tab_scaled: np.ndarray,
        rgb_dir: str,
        depth_dir: str,
        mask_dir: str,
        is_train: bool = True,
        has_target: bool = True,
    ):
        self.df = df_rows.reset_index(drop=True)
        self.tab = tab_scaled.astype(np.float32)
        self.rgb_dir = rgb_dir
        self.depth_dir = depth_dir
        self.mask_dir = mask_dir
        self.is_train = is_train
        self.has_target = has_target

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_id = int(row["image_id"])

        rgb = cv2.imread(os.path.join(self.rgb_dir, f"RGB_{image_id}.png"), cv2.IMREAD_COLOR)
        depth_u16 = cv2.imread(os.path.join(self.depth_dir, f"Depth_{image_id}.png"), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(os.path.join(self.mask_dir, f"mask_{image_id}.png"), cv2.IMREAD_GRAYSCALE)

        if rgb is None or depth_u16 is None:
            raise FileNotFoundError(f"Missing RGB/Depth for image_id={image_id}")

        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        depth = normalize_depth(depth_u16)

        if mask is None:
            mask = np.ones((rgb.shape[0], rgb.shape[1]), dtype=np.uint8) * 255
        mask = (mask > 127).astype(np.uint8)

        rgb_masked = rgb.copy()
        rgb_masked[mask == 0] = 0

        depth_masked = depth.copy()
        depth_masked[mask == 0] = 0

        if self.is_train:
            g = global_geo_train(image=rgb, depth=depth, mask=mask)
            l = local_geo_train(image=rgb_masked, depth=depth_masked, mask=mask)
        else:
            g = global_geo_val(image=rgb, depth=depth, mask=mask)
            l = local_geo_val(image=rgb_masked, depth=depth_masked, mask=mask)

        rgb_global = g["image"]
        depth_global = g["depth"]
        rgb_local = l["image"]
        depth_local = l["depth"]

        if self.is_train:
            rgb_global = rgb_color_aug(image=rgb_global)["image"]
            rgb_local = rgb_color_aug(image=rgb_local)["image"]

        sample = {
            "rgb_global": torch.tensor(rgb_global.transpose(2, 0, 1) / 255.0, dtype=torch.float32),  # 3,H,W
            "depth_global": torch.tensor(depth_global[None, ...], dtype=torch.float32),              # 1,H,W
            "rgb_local": torch.tensor(rgb_local.transpose(2, 0, 1) / 255.0, dtype=torch.float32),    # 3,H,W
            "depth_local": torch.tensor(depth_local[None, ...], dtype=torch.float32),                # 1,H,W
            "tab": torch.tensor(self.tab[idx], dtype=torch.float32),
            "image_id": image_id,
        }

        if self.has_target:
            sample["target"] = torch.tensor(np.float32(row["DryWeightShoot"]), dtype=torch.float32)
            sample["target_bin"] = torch.tensor(int(row["target_bin"]), dtype=torch.long)

        return sample


# ============================================================
# 5) Model
# ============================================================
class LettuceNet(nn.Module):
    def __init__(self, tab_dim: int, num_bins: int):
        super().__init__()

        # Global encoders
        self.rgb_backbone = timm.create_model(
            CFG["global_backbone"], pretrained=True, num_classes=0, global_pool="avg", in_chans=3
        )
        self.depth_backbone = timm.create_model(
            CFG["global_backbone"], pretrained=True, num_classes=0, global_pool="avg", in_chans=1
        )

        rgb_g_dim = self.rgb_backbone.num_features
        dep_g_dim = self.depth_backbone.num_features

        # Local encoders (pretrained)
        self.local_rgb = timm.create_model(
            CFG["local_backbone"], pretrained=True, num_classes=0, global_pool="avg", in_chans=3
        )
        self.local_depth = timm.create_model(
            CFG["local_backbone"], pretrained=True, num_classes=0, global_pool="avg", in_chans=1
        )
        local_rgb_dim = self.local_rgb.num_features
        local_dep_dim = self.local_depth.num_features

        self.local_rgb_proj = nn.Linear(local_rgb_dim, 256)
        self.local_dep_proj = nn.Linear(local_dep_dim, 256)

        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
        )

        # channel-wise gates
        self.g_rgb_g = nn.Linear(rgb_g_dim, rgb_g_dim)
        self.g_dep_g = nn.Linear(dep_g_dim, dep_g_dim)
        self.g_rgb_l = nn.Linear(256, 256)
        self.g_dep_l = nn.Linear(256, 256)
        self.g_tab = nn.Linear(64, 64)

        fusion_dim = rgb_g_dim + dep_g_dim + 256 + 256 + 64

        self.reg_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        self.cls_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, 256),
            nn.GELU(),
            nn.Linear(256, num_bins),
        )

    def forward(self, rgb_g, dep_g, rgb_l, dep_l, tab):
        frg = self.rgb_backbone(rgb_g)
        fdg = self.depth_backbone(dep_g)

        frl = self.local_rgb(rgb_l)
        fdl = self.local_depth(dep_l)
        frl = self.local_rgb_proj(frl)
        fdl = self.local_dep_proj(fdl)

        ft = self.tab_mlp(tab)

        frg = frg * torch.sigmoid(self.g_rgb_g(frg))
        fdg = fdg * torch.sigmoid(self.g_dep_g(fdg))
        frl = frl * torch.sigmoid(self.g_rgb_l(frl))
        fdl = fdl * torch.sigmoid(self.g_dep_l(fdl))
        ft = ft * torch.sigmoid(self.g_tab(ft))

        fused = torch.cat([frg, fdg, frl, fdl, ft], dim=1)
        reg = self.reg_head(fused).squeeze(1)
        cls = self.cls_head(fused)
        return reg, cls


def make_optimizer(model: LettuceNet):
    backbone = (
        list(model.rgb_backbone.parameters())
        + list(model.depth_backbone.parameters())
        + list(model.local_rgb.parameters())
        + list(model.local_depth.parameters())
    )
    backbone_ids = set(id(p) for p in backbone)
    adapter = [p for p in model.parameters() if id(p) not in backbone_ids]

    return torch.optim.AdamW(
        [
            {"params": backbone, "lr": CFG["lr_backbone"]},
            {"params": adapter, "lr": CFG["lr_adapter"]},
        ],
        weight_decay=CFG["weight_decay"],
    )


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9995):
        self.decay = decay
        self.ema = deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        model_sd = model.state_dict()
        ema_sd = self.ema.state_dict()
        for k, v in ema_sd.items():
            mv = model_sd[k]
            if torch.is_floating_point(v):
                v.mul_(self.decay).add_(mv.detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(mv)


# ============================================================
# 6) Losses
# ============================================================
class HybridRegLoss(nn.Module):
    def __init__(self, lambda_s1=0.8, lambda_mape=0.2, beta=0.5, eps=0.1):
        super().__init__()
        self.lambda_s1 = lambda_s1
        self.lambda_mape = lambda_mape
        self.s1 = nn.SmoothL1Loss(beta=beta)
        self.eps = eps

    def forward(self, pred, target):
        s1 = self.s1(pred, target)
        mape = torch.mean(torch.abs(pred - target) / torch.clamp(torch.abs(target), min=self.eps))
        return self.lambda_s1 * s1 + self.lambda_mape * mape


@torch.no_grad()
def predict_reg(
    model: LettuceNet,
    loader: DataLoader,
    use_tta: bool = True,
    target_mu: float = 0.0,
    target_sigma: float = 1.0,
):
    model.eval()
    out = []
    for b in loader:
        rg = b["rgb_global"].to(device, non_blocking=True)
        dg = b["depth_global"].to(device, non_blocking=True)
        rl = b["rgb_local"].to(device, non_blocking=True)
        dl = b["depth_local"].to(device, non_blocking=True)
        tb = b["tab"].to(device, non_blocking=True)

        p, _ = model(rg, dg, rl, dl, tb)

        if use_tta:
            p_flip, _ = model(
                torch.flip(rg, dims=[-1]),
                torch.flip(dg, dims=[-1]),
                torch.flip(rl, dims=[-1]),
                torch.flip(dl, dims=[-1]),
                tb,
            )
            p = 0.5 * (p + p_flip)

        p = decode_target(p, target_mu, target_sigma)
        out.append(p.cpu().numpy())

    return np.concatenate(out)


# ============================================================
# 7) One-seed training (5-fold CV) + checkpoints + predictions
# ============================================================
def run_seed(seed: int):
    seed_all(seed)
    skf = StratifiedKFold(n_splits=CFG["n_splits"], shuffle=True, random_state=seed)

    oof = np.zeros(len(train_df), dtype=np.float32)
    seed_test_pred = np.zeros(len(test_df), dtype=np.float32)
    seed_final_pred = np.zeros(len(final_df), dtype=np.float32)
    fold_maes = []

    seed_ckpt_dir = os.path.join(CFG["ckpt_root"], f"seed_{seed}")
    os.makedirs(seed_ckpt_dir, exist_ok=True)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_df, train_df["target_bin"]), 1):
        tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
        va_df = train_df.iloc[va_idx].reset_index(drop=True)

        # fold-level target transform stats
        tr_y = tr_df["DryWeightShoot"].values.astype(np.float32)
        tr_y_log = np.log1p(np.clip(tr_y, a_min=0.0, a_max=None))
        target_mu = float(tr_y_log.mean())
        target_sigma = float(tr_y_log.std() + 1e-6)

        # fold scaler
        scaler = StandardScaler()
        tr_tab = scaler.fit_transform(tr_df[feature_cols].values)
        va_tab = scaler.transform(va_df[feature_cols].values)
        te_tab = scaler.transform(test_df[feature_cols].values)
        fa_tab = scaler.transform(final_df[feature_cols].values)

        # datasets
        tr_ds = LettuceDataset(
            tr_df, tr_tab, PATHS["train_rgb"], PATHS["train_depth"], PATHS["train_mask"],
            is_train=True, has_target=True
        )
        va_ds = LettuceDataset(
            va_df, va_tab, PATHS["train_rgb"], PATHS["train_depth"], PATHS["train_mask"],
            is_train=False, has_target=True
        )
        te_ds = LettuceDataset(
            test_df, te_tab, PATHS["test_rgb"], PATHS["test_depth"], PATHS["test_mask"],
            is_train=False, has_target=False
        )
        fa_ds = LettuceDataset(
            final_df, fa_tab, PATHS["final_rgb"], PATHS["final_depth"], PATHS["final_mask"],
            is_train=False, has_target=False
        )

        tr_loader = DataLoader(tr_ds, batch_size=CFG["batch_size"], shuffle=True, **loader_kwargs())
        va_loader = DataLoader(va_ds, batch_size=CFG["batch_size"], shuffle=False, **loader_kwargs())
        te_loader = DataLoader(te_ds, batch_size=CFG["batch_size"], shuffle=False, **loader_kwargs())
        fa_loader = DataLoader(fa_ds, batch_size=CFG["batch_size"], shuffle=False, **loader_kwargs())

        model = LettuceNet(tab_dim=len(feature_cols), num_bins=num_bins).to(device)

        # losses
        hybrid_loss = HybridRegLoss(
            lambda_s1=CFG["lambda_s1"],
            lambda_mape=CFG["lambda_mape"],
            beta=0.5,
            eps=CFG["mape_eps"],
        )
        smooth_l1_loss = nn.SmoothL1Loss(beta=0.5)
        l1_loss = nn.L1Loss()
        ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05)

        # train all modules from epoch 1, with lower LR for backbones
        optimizer = make_optimizer(model)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, CFG["epochs"]))
        scaler_amp = torch.amp.GradScaler(enabled=use_amp)
        ema_model = ModelEMA(model, decay=CFG["ema_decay"]) if CFG["use_ema"] else None

        best_mae = np.inf
        bad_epochs = 0
        ckpt_path = os.path.join(seed_ckpt_dir, f"fold_{fold}_best.pth")
        scaler_path = os.path.join(seed_ckpt_dir, f"fold_{fold}_scaler.pkl")

        for epoch in range(1, CFG["epochs"] + 1):
            # switch reg loss
            use_pure_l1 = epoch > (CFG["epochs"] - CFG["l1_finetune_last"])
            if use_pure_l1:
                reg_criterion = l1_loss
            elif CFG["use_target_log1p"] or CFG["use_target_zscore"]:
                reg_criterion = smooth_l1_loss
            else:
                reg_criterion = hybrid_loss
            mixup_active = epoch <= (CFG["epochs"] - CFG["mixup_off_last"])
            aux_w = CFG["aux_ce_w"] if epoch <= (CFG["epochs"] - CFG["aux_ce_off_last"]) else 0.0

            model.train()
            tr_losses = []

            for b in tr_loader:
                rg = b["rgb_global"].to(device, non_blocking=True)
                dg = b["depth_global"].to(device, non_blocking=True)
                rl = b["rgb_local"].to(device, non_blocking=True)
                dl = b["depth_local"].to(device, non_blocking=True)
                tb = b["tab"].to(device, non_blocking=True)
                y_raw = b["target"].to(device, non_blocking=True)
                y = encode_target(y_raw, target_mu, target_sigma)
                yb = b["target_bin"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                do_mix = mixup_active and (np.random.rand() < CFG["mixup_p"])
                if do_mix:
                    lam = sample_mixup_lambda(CFG["mixup_alpha"])
                    perm = torch.randperm(rg.size(0), device=rg.device)

                    rg_m = lam * rg + (1.0 - lam) * rg[perm]
                    dg_m = lam * dg + (1.0 - lam) * dg[perm]
                    rl_m = lam * rl + (1.0 - lam) * rl[perm]
                    dl_m = lam * dl + (1.0 - lam) * dl[perm]
                    tb_m = lam * tb + (1.0 - lam) * tb[perm]

                    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                        pred, cls_logits = model(rg_m, dg_m, rl_m, dl_m, tb_m)
                        reg_loss = lam * reg_criterion(pred, y) + (1.0 - lam) * reg_criterion(pred, y[perm])
                        cls_l = lam * ce_loss(cls_logits, yb) + (1.0 - lam) * ce_loss(cls_logits, yb[perm])
                        loss = reg_loss + aux_w * cls_l
                else:
                    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                        pred, cls_logits = model(rg, dg, rl, dl, tb)
                        reg_loss = reg_criterion(pred, y)
                        cls_l = ce_loss(cls_logits, yb)
                        loss = reg_loss + aux_w * cls_l

                scaler_amp.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
                scaler_amp.step(optimizer)
                scaler_amp.update()
                if ema_model is not None:
                    ema_model.update(model)

                tr_losses.append(loss.item())

            scheduler.step()

            # validation
            val_model = ema_model.ema if ema_model is not None else model
            val_model.eval()
            val_preds, val_true = [], []
            with torch.no_grad():
                for b in va_loader:
                    rg = b["rgb_global"].to(device, non_blocking=True)
                    dg = b["depth_global"].to(device, non_blocking=True)
                    rl = b["rgb_local"].to(device, non_blocking=True)
                    dl = b["depth_local"].to(device, non_blocking=True)
                    tb = b["tab"].to(device, non_blocking=True)
                    y = b["target"].to(device, non_blocking=True)

                    p, _ = val_model(rg, dg, rl, dl, tb)
                    p = decode_target(p, target_mu, target_sigma)
                    val_preds.append(p.cpu().numpy())
                    val_true.append(y.cpu().numpy())

            val_preds = np.concatenate(val_preds)
            val_true = np.concatenate(val_true)
            val_mae = mean_absolute_error(val_true, val_preds)

            print(
                f"Seed {seed} | Fold {fold} | Epoch {epoch:02d} | "
                f"train_loss {np.mean(tr_losses):.4f} | val_MAE {val_mae:.4f} | best {best_mae:.4f}"
            )

            if val_mae < (best_mae - CFG["min_delta"]):
                best_mae = val_mae
                bad_epochs = 0

                # save best checkpoint + scaler
                torch.save(
                    {
                        "seed": seed,
                        "fold": fold,
                        "best_mae": best_mae,
                        "model_state_dict": val_model.state_dict(),
                        "target_mu": target_mu,
                        "target_sigma": target_sigma,
                        "feature_cols": feature_cols,
                        "cfg": CFG,
                    },
                    ckpt_path,
                )
                joblib.dump(scaler, scaler_path)
            else:
                bad_epochs += 1
                if bad_epochs >= CFG["early_patience"]:
                    print(f"Seed {seed} | Fold {fold} early stop at epoch {epoch}")
                    break

        # load best checkpoint
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        target_mu = float(ckpt.get("target_mu", target_mu))
        target_sigma = float(ckpt.get("target_sigma", target_sigma))

        # OOF from best model
        val_pred_best = predict_reg(
            model,
            va_loader,
            use_tta=CFG["use_tta"],
            target_mu=target_mu,
            target_sigma=target_sigma,
        )
        oof[va_idx] = val_pred_best
        fold_mae = mean_absolute_error(va_df["DryWeightShoot"].values, val_pred_best)
        fold_maes.append(fold_mae)

        # test/final preds (fold average)
        p_test = predict_reg(
            model,
            te_loader,
            use_tta=CFG["use_tta"],
            target_mu=target_mu,
            target_sigma=target_sigma,
        )
        p_final = predict_reg(
            model,
            fa_loader,
            use_tta=CFG["use_tta"],
            target_mu=target_mu,
            target_sigma=target_sigma,
        )
        seed_test_pred += p_test / CFG["n_splits"]
        seed_final_pred += p_final / CFG["n_splits"]

        print(f"Seed {seed} | Fold {fold} BEST MAE: {fold_mae:.4f} | ckpt: {ckpt_path}")

    oof_mae = mean_absolute_error(train_df["DryWeightShoot"].values, oof)
    print(f"\nSeed {seed} summary -> CV mean {np.mean(fold_maes):.4f}, std {np.std(fold_maes):.4f}, OOF {oof_mae:.4f}")
    return oof_mae, oof, seed_test_pred, seed_final_pred


# ============================================================
# 8) Multi-seed run + final submissions
# ============================================================
seed_all(42)
os.makedirs(CFG["ckpt_root"], exist_ok=True)

seed_maes = []
all_test_preds = []
all_final_preds = []

for s in CFG["seeds"]:
    oof_mae_s, oof_s, test_s, final_s = run_seed(seed=s)
    seed_maes.append(oof_mae_s)
    all_test_preds.append(test_s)
    all_final_preds.append(final_s)

pred_test = np.mean(np.stack(all_test_preds, axis=0), axis=0)
pred_final = np.mean(np.stack(all_final_preds, axis=0), axis=0)

# clip to train range
pred_test = np.clip(pred_test, ymin, ymax)
pred_final = np.clip(pred_final, ymin, ymax)

sub_test = test_ids.copy()
sub_final = final_ids.copy()

sub_test["DryWeightShoot"] = pred_test
sub_final["DryWeightShoot"] = pred_final

sub_test_path = "submission_test_full_v3.csv"
sub_final_path = "submission_final_full_v3.csv"

sub_test.to_csv(sub_test_path, index=False)
sub_final.to_csv(sub_final_path, index=False)

print("\nSeed OOF MAEs:", [round(x, 4) for x in seed_maes])
print("Mean OOF:", round(float(np.mean(seed_maes)), 4))
print("Saved:", sub_test_path, sub_test.shape)
print("Saved:", sub_final_path, sub_final.shape)
print(sub_test.head())


# %% [markdown]
# # Submitted this


