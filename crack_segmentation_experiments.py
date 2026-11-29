#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Segmentacja semantyczna rys w betonie - porównanie 3 architektur w 2 konfiguracjach.

Zbiór: Concrete Crack Conglomerate Dataset (Virginia Tech)
       https://data.lib.vt.edu/articles/dataset/Concrete_Crack_Conglomerate_Dataset/16625056

Plan eksperymentu (6 treningów):
  Architektury : U-Net, FPN, DeepLabV3+ (wszystkie z enkoderem ResNet34, segmentation_models_pytorch)
  Konfiguracja 1 ("pretrained"): enkoder z wagami ImageNet
  Konfiguracja 2 ("scratch")   : JEDNA zmiana - losowa inicjalizacja (ta sama liczba epok, reszta identyczna)
  Wspólne: seed, podział train/val, rozdzielczość, epoki, augmentacja, strata (BCE + Dice), AdamW,
           harmonogram LR, metryki, normalizacja ImageNet.

Po każdym treningu (bez dodatkowych treningów):
  * dobór progu binaryzacji na walidacji (maksymalizacja Dice/F1),
  * ewaluacja na zbiorze testowym: IoU, Dice/F1, precision, recall, mIoU, F1 z tolerancją +-N px,
  * klasyfikacja obrazu "rysa / brak rysy" wyprowadzona z segmentacji (jeśli są obrazy bez rys),
  * geometria rys ze szkieletyzacji: długość, średnia i maks. szerokość (GT vs predykcja).

Na końcu raport: tabela zbiorcza (CSV + Markdown), krzywe uczenia, wykresy, siatki predykcji
(losowe i najgorsze przypadki), wykresy geometrii.

Uruchomienie (najpierw pomiar czasu, potem pełny plan):
    python crack_segmentation_experiments.py --benchmark
    python crack_segmentation_experiments.py
Skrypt można przerwać (Ctrl+C / restart) i uruchomić ponownie tą samą komendą - wznowi od ostatniej epoki,
ukończone treningi pomija.
"""

import argparse
import csv
import json
import logging
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import segmentation_models_pytorch as smp
except ImportError:  # pragma: no cover
    print("Brak biblioteki segmentation_models_pytorch: pip install segmentation-models-pytorch")
    raise

# --------------------------------------------------------------------------------------
# Stałe
# --------------------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = SCRIPT_DIR / "Conglomerate Concrete Crack Detection"
DEFAULT_OUT = SCRIPT_DIR / "wyniki"

ARCHS = {
    "unet": ("U-Net", "Unet"),
    "fpn": ("FPN", "FPN"),
    "deeplabv3plus": ("DeepLabV3+", "DeepLabV3Plus"),
}
CONFIGS = {
    "pretrained": ("pretrening ImageNet", "imagenet"),
    "scratch": ("od zera", None),
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Kolory wykresów (kolor = architektura, styl linii / kreskowanie = konfiguracja)
ARCH_COLORS = {"unet": "#257de0", "fpn": "#f47230", "deeplabv3plus": "#00b894"}
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
ERR_TP = (1.0, 1.0, 1.0)            # trafiona rysa
ERR_FP = (0.925, 0.275, 0.278)      # fałszywy alarm   (#ec4647)
ERR_FN = (0.596, 0.529, 0.937)      # przeoczona rysa  (#9887ef)

# Parametry, które muszą być identyczne przy wznawianiu (inaczej porównanie jest nieuczciwe)
CRITICAL_PARAMS = ["img_size", "epochs", "batch_size", "lr", "weight_decay", "seed",
                   "val_split", "subset", "encoder", "tolerance"]

log = logging.getLogger("cracks")


# --------------------------------------------------------------------------------------
# Narzędzia ogólne
# --------------------------------------------------------------------------------------
def setup_logging(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(out_dir / "log.txt", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_json(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_torch_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fmt_time(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}min" if h else f"{m}min {s:02d}s"


def sdiv(a, b):
    return float(a) / float(b) if b else float("nan")


def make_autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return torch.autocast(device_type="cpu", enabled=False)


def make_scaler(device: torch.device, enabled: bool):
    enabled = enabled and device.type == "cuda"
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # starsze wersje PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


# --------------------------------------------------------------------------------------
# Dane: listowanie, cache (memmap), podział, Dataset
# --------------------------------------------------------------------------------------
def find_subdir(parent: Path, name: str) -> Path:
    for p in parent.iterdir():
        if p.is_dir() and p.name.lower() == name.lower():
            return p
    raise FileNotFoundError(f"Brak folderu '{name}' w {parent}")


def list_pairs(split_dir: Path):
    """Zwraca posortowaną listę (nazwa, ścieżka_obrazu, ścieżka_maski). Obrazy i maski parowane po nazwie
    (bez rozszerzenia) - a nie po kolejności os.listdir, która nie jest gwarantowana."""
    img_dir = find_subdir(split_dir, "images")
    msk_dir = find_subdir(split_dir, "masks")
    masks = {p.stem: p for p in msk_dir.iterdir() if p.suffix.lower() in IMG_EXT}
    pairs, missing = [], []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        if p.stem in masks:
            pairs.append((p.name, p, masks[p.stem]))
        else:
            missing.append(p.name)
    if missing:
        log.warning(f"{split_dir.name}: {len(missing)} obrazów bez maski (pominięte), np. {missing[:3]}")
    if not pairs:
        raise RuntimeError(f"Nie znaleziono par obraz-maska w {split_dir}")
    return pairs


def _load_pair(item, size):
    _, ip, mp = item
    img = Image.open(ip).convert("RGB")
    msk = Image.open(mp).convert("L")
    orig = img.size
    size_mismatch = msk.size != img.size
    img = img.resize((size, size), Image.BILINEAR)
    # Maska: uśrednienie pola (BOX) + próg 25% pokrycia piksela. Maska pozostaje binarna, a cienkie (1-2 px)
    # rysy nie rozpadają się na kreski jak przy NEAREST. (W notatniku interpolacja dwuliniowa + .long()
    # obcinała wszystkie piksele < 1.0 do 0, czyli brzegi rys znikały z ground truth.)
    msk = msk.resize((size, size), Image.BOX)
    m = (np.asarray(msk) >= 64).astype(np.uint8)
    return np.asarray(img, dtype=np.uint8), m, orig, size_mismatch


def build_cache(pairs, size: int, cache_dir: Path, tag: str, workers: int = 8):
    """Dekoduje wszystkie obrazy raz, skaluje do size x size i zapisuje jako .npy (memmap).
    Kolejne epoki i treningi czytają już gotowe tablice - bez dekodowania JPEG."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ip, mp, metap = (cache_dir / f"{tag}_{size}_images.npy", cache_dir / f"{tag}_{size}_masks.npy",
                     cache_dir / f"{tag}_{size}_meta.json")
    names = [p[0] for p in pairs]
    if ip.exists() and mp.exists() and metap.exists():
        meta = load_json(metap)
        if meta.get("names") == names and meta.get("complete"):
            log.info(f"Cache '{tag}' ({len(names)} obrazów, {size}px) - używam istniejącego")
            return ip, mp, meta
    log.info(f"Buduję cache '{tag}': {len(names)} obrazów -> {size}x{size} (jednorazowo)")
    n = len(pairs)
    imgs = np.lib.format.open_memmap(ip, mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    msks = np.lib.format.open_memmap(mp, mode="w+", dtype=np.uint8, shape=(n, size, size))
    orig_sizes, crack_px, mismatches = [None] * n, [0] * n, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (im, m, orig, mism) in enumerate(tqdm(ex.map(lambda it: _load_pair(it, size), pairs),
                                                     total=n, desc=f"cache {tag}", dynamic_ncols=True)):
            imgs[i] = im
            msks[i] = m
            orig_sizes[i] = list(orig)
            crack_px[i] = int(m.sum())
            mismatches += int(mism)
    imgs.flush()
    msks.flush()
    del imgs, msks
    if mismatches:
        log.warning(f"{tag}: {mismatches} masek ma inny rozmiar niż obraz (przeskalowano do {size}px)")
    meta = {"names": names, "orig_sizes": orig_sizes, "crack_px": crack_px, "size": size, "complete": True}
    save_json(meta, metap)
    return ip, mp, meta


class CachedSegDataset(Dataset):
    """Zwraca (obraz uint8 HxWx3, maska uint8 HxW, indeks). Augmentacja i normalizacja dzieją się
    na GPU w pętli treningowej (szybciej i deterministycznie przy wznawianiu)."""

    def __init__(self, img_npy: Path, msk_npy: Path, indices):
        self.img_npy, self.msk_npy = str(img_npy), str(msk_npy)
        self.indices = np.asarray(indices, dtype=np.int64)
        self._imgs = self._msks = None

    def _open(self):
        if self._imgs is None:
            self._imgs = np.load(self.img_npy, mmap_mode="r")
            self._msks = np.load(self.msk_npy, mmap_mode="r")

    def __getstate__(self):  # memmapy nie są przesyłane do workerów, każdy otwiera własny
        d = self.__dict__.copy()
        d["_imgs"] = d["_msks"] = None
        return d

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        self._open()
        j = int(self.indices[i])
        img = torch.from_numpy(np.array(self._imgs[j]))
        msk = torch.from_numpy(np.array(self._msks[j]))
        return img, msk, j


def prepare_data(args):
    data_root = Path(args.data)
    if not data_root.exists():
        raise FileNotFoundError(f"Nie ma folderu z danymi: {data_root}")
    train_dir, test_dir = find_subdir(data_root, "Train"), find_subdir(data_root, "Test")
    cache_dir = Path(args.out) / "cache"
    tr_pairs, te_pairs = list_pairs(train_dir), list_pairs(test_dir)
    tr_img, tr_msk, tr_meta = build_cache(tr_pairs, args.img_size, cache_dir, "train", args.cache_workers)
    te_img, te_msk, te_meta = build_cache(te_pairs, args.img_size, cache_dir, "test", args.cache_workers)

    # Losowy, zapisany podział train/val (ten sam dla wszystkich 6 treningów)
    split_path = Path(args.out) / "split.json"
    names = tr_meta["names"]
    if split_path.exists():
        split = load_json(split_path)
        name_to_idx = {n: i for i, n in enumerate(names)}
        try:
            tr_idx = [name_to_idx[n] for n in split["train"]]
            va_idx = [name_to_idx[n] for n in split["val"]]
            log.info(f"Podział z {split_path.name}: train={len(tr_idx)}, val={len(va_idx)}")
        except KeyError:
            raise RuntimeError("split.json nie pasuje do danych - użyj innego --out")
    else:
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(names))
        if args.subset < 1.0:
            perm = perm[: max(10, int(round(len(perm) * args.subset)))]
        n_val = int(round(len(perm) * args.val_split))
        va_idx, tr_idx = sorted(perm[:n_val].tolist()), sorted(perm[n_val:].tolist())
        save_json({"seed": args.seed, "val_split": args.val_split, "subset": args.subset,
                   "train": [names[i] for i in tr_idx], "val": [names[i] for i in va_idx]}, split_path)
        log.info(f"Nowy podział zapisany w {split_path.name}: train={len(tr_idx)}, val={len(va_idx)}")

    data = {
        "train_ds": CachedSegDataset(tr_img, tr_msk, tr_idx),
        "val_ds": CachedSegDataset(tr_img, tr_msk, va_idx),
        "test_ds": CachedSegDataset(te_img, te_msk, range(len(te_meta["names"]))),
        "train_meta": tr_meta, "test_meta": te_meta,
        "train_npy": (tr_img, tr_msk), "test_npy": (te_img, te_msk),
        "tr_idx": tr_idx, "va_idx": va_idx,
    }
    dataset_report(args, data)
    return data


def dataset_report(args, data):
    """Statystyki zbioru i przykładowe obrazy (pkt 1 prezentacji). Liczone raz."""
    out = Path(args.out) / "raport"
    out.mkdir(parents=True, exist_ok=True)
    stats_path = out / "dataset_stats.json"
    if stats_path.exists():
        return
    hw = args.img_size * args.img_size
    stats = {}
    for split, meta, idx in [("train", data["train_meta"], data["tr_idx"]),
                             ("val", data["train_meta"], data["va_idx"]),
                             ("test", data["test_meta"], None)]:
        px = np.asarray(meta["crack_px"])[idx] if idx is not None else np.asarray(meta["crack_px"])
        sizes = np.asarray(meta["orig_sizes"])[idx] if idx is not None else np.asarray(meta["orig_sizes"])
        uniq, cnt = np.unique(sizes, axis=0, return_counts=True)
        stats[split] = {
            "n_images": int(len(px)),
            "images_without_crack": int((px == 0).sum()),
            "crack_pixel_fraction_mean_%": round(float(px.mean() / hw * 100), 3),
            "crack_pixel_fraction_median_%": round(float(np.median(px) / hw * 100), 3),
            "original_sizes": {f"{int(w)}x{int(h)}": int(c) for (w, h), c in zip(uniq, cnt)},
        }
    stats["working_resolution"] = args.img_size
    save_json(stats, stats_path)
    log.info("Statystyki zbioru: " + json.dumps(stats, ensure_ascii=False))
    if stats["train"]["crack_pixel_fraction_mean_%"] > 50:
        log.warning("Rysy zajmują >50% pikseli - maski mogą mieć odwróconą polaryzację! Sprawdź dataset_examples.png")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style_matplotlib(plt)
    imgs = np.load(data["train_npy"][0], mmap_mode="r")
    msks = np.load(data["train_npy"][1], mmap_mode="r")
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(data["tr_idx"], size=min(6, len(data["tr_idx"])), replace=False)
    fig, axes = plt.subplots(2, len(pick), figsize=(2.6 * len(pick), 5.6))
    axes = np.atleast_2d(axes)
    for c, j in enumerate(pick):
        axes[0, c].imshow(imgs[j])
        axes[0, c].set_title(data["train_meta"]["names"][j][:22], fontsize=8, color=TEXT2)
        axes[1, c].imshow(msks[j], cmap="gray", vmin=0, vmax=1)
        axes[1, c].set_title(f"rysa: {msks[j].mean() * 100:.1f}% px", fontsize=8, color=TEXT2)
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle("Przykładowe obrazy i maski (zbiór treningowy)", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "dataset_examples.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    frac = np.asarray(data["train_meta"]["crack_px"]) / hw * 100
    ax.hist(frac, bins=50, color=ARCH_COLORS["unet"], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Udział pikseli rysy w obrazie [%]")
    ax.set_ylabel("Liczba obrazów")
    ax.set_title("Niezbalansowanie klas - zbiór treningowy")
    fig.tight_layout()
    fig.savefig(out / "dataset_crack_fraction_hist.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Przetwarzanie na GPU: augmentacja i normalizacja
# --------------------------------------------------------------------------------------
def to_device_batch(img_u8, msk_u8, device):
    x = img_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
    y = msk_u8.to(device, non_blocking=True).unsqueeze(1).float()
    return x, y


def augment(x, y, gen):
    """Odbicia poziome/pionowe, obrót o k*90 st., jasność/kontrast +-20%. Te same dla wszystkich treningów."""
    B, dev = x.shape[0], x.device
    hf = (torch.rand(B, generator=gen, device=dev) < 0.5).view(B, 1, 1, 1)
    x, y = torch.where(hf, x.flip(3), x), torch.where(hf, y.flip(3), y)
    vf = (torch.rand(B, generator=gen, device=dev) < 0.5).view(B, 1, 1, 1)
    x, y = torch.where(vf, x.flip(2), x), torch.where(vf, y.flip(2), y)
    k = torch.randint(0, 4, (B,), generator=gen, device=dev)
    if x.shape[2] == x.shape[3]:
        x, y = x.clone(), y.clone()
        for kk in (1, 2, 3):
            sel = (k == kk).nonzero(as_tuple=True)[0]
            if sel.numel():
                x[sel] = torch.rot90(x[sel], kk, (2, 3))
                y[sel] = torch.rot90(y[sel], kk, (2, 3))
    b = (torch.rand(B, 1, 1, 1, generator=gen, device=dev) * 2 - 1) * 0.2
    c = 1 + (torch.rand(B, 1, 1, 1, generator=gen, device=dev) * 2 - 1) * 0.2
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * c + mean + b).clamp_(0, 1)
    return x, y


def normalize(x):
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def make_generator(device, seed):
    try:
        g = torch.Generator(device=device)
    except RuntimeError:
        g = torch.Generator()
    g.manual_seed(seed)
    return g


# --------------------------------------------------------------------------------------
# Model, strata, metryki
# --------------------------------------------------------------------------------------
def build_model(arch: str, config: str, encoder: str, load_weights: bool = True):
    cls = getattr(smp, ARCHS[arch][1])
    weights = CONFIGS[config][1] if load_weights else None
    return cls(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=1)


class BCEDiceLoss(nn.Module):
    """BCE (stabilność) + soft Dice (odporny na niezbalansowanie: rysy to kilka % pikseli)."""

    def forward(self, logits, y):
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, y)
        p = torch.sigmoid(logits)
        inter = (p * y).sum()
        dice = 1 - (2 * inter + 1.0) / (p.sum() + y.sum() + 1.0)
        return bce + dice


def dilate(m: torch.Tensor, t: int):
    return F.max_pool2d(m.float(), kernel_size=2 * t + 1, stride=1, padding=t) > 0


class SegCounter:
    """Akumuluje TP/FP/FN/TN po całym zbiorze (metryki 'micro') + zliczenia dla F1 z tolerancją."""

    def __init__(self, tolerance: int = 0):
        self.tol = tolerance
        self.tp = self.fp = self.fn = self.tn = 0
        self.p_hit = self.p_tot = self.g_hit = self.g_tot = 0

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        self.tp += int((pred & gt).sum())
        self.fp += int((pred & ~gt).sum())
        self.fn += int((~pred & gt).sum())
        self.tn += int((~pred & ~gt).sum())
        if self.tol > 0:
            gd, pdl = dilate(gt, self.tol), dilate(pred, self.tol)
            self.p_hit += int((pred & gd).sum())
            self.p_tot += int(pred.sum())
            self.g_hit += int((gt & pdl).sum())
            self.g_tot += int(gt.sum())

    def summary(self):
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        iou = sdiv(tp, tp + fp + fn)
        iou_bg = sdiv(tn, tn + fp + fn)
        out = {
            "iou": iou,
            "dice_f1": sdiv(2 * tp, 2 * tp + fp + fn),
            "precision": sdiv(tp, tp + fp),
            "recall": sdiv(tp, tp + fn),
            "miou": (iou + iou_bg) / 2,
            "pixel_acc": sdiv(tp + tn, tp + tn + fp + fn),
        }
        if self.tol > 0:
            pt, rt = sdiv(self.p_hit, self.p_tot), sdiv(self.g_hit, self.g_tot)
            out[f"precision_tol{self.tol}"] = pt
            out[f"recall_tol{self.tol}"] = rt
            if math.isnan(rt):
                f1t = float("nan")                      # brak rys w GT - F1 nieokreślone
            elif math.isnan(pt) or pt + rt == 0:
                f1t = 0.0                               # brak predykcji (albo same chybienia) - F1 = 0
            else:
                f1t = 2 * pt * rt / (pt + rt)
            out[f"f1_tol{self.tol}"] = f1t
        return out


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


# --------------------------------------------------------------------------------------
# Geometria rys (szkieletyzacja) i klasyfikacja obrazu
# --------------------------------------------------------------------------------------
def crack_geometry(mask: np.ndarray):
    """Długość szkieletu [px] (krok poziomy/pionowy = 1, ukośny = sqrt2), szerokość = 2*EDT-1 na szkielecie
    (dokładność ok. +-1 px), liczba spójnych fragmentów. Wartości w pikselach rozdzielczości roboczej."""
    from scipy.ndimage import distance_transform_edt, label
    from skimage.morphology import skeletonize

    mask = mask.astype(bool)
    if not mask.any():
        return {"length": 0.0, "mean_width": 0.0, "max_width": 0.0, "components": 0}
    skel = skeletonize(mask)
    s = skel.astype(np.uint8)
    orth = int((s[:, 1:] & s[:, :-1]).sum() + (s[1:, :] & s[:-1, :]).sum())
    diag = int((s[1:, 1:] & s[:-1, :-1]).sum() + (s[1:, :-1] & s[:-1, 1:]).sum())
    length = orth + math.sqrt(2) * diag
    if length == 0 and s.sum() > 0:
        length = float(s.sum())
    w = 2 * distance_transform_edt(mask)[skel] - 1
    _, ncomp = label(mask, structure=np.ones((3, 3)))
    return {"length": float(length), "mean_width": float(w.mean()) if w.size else 0.0,
            "max_width": float(w.max()) if w.size else 0.0, "components": int(ncomp)}


def geometry_summary(rows):
    """Porównanie geometrii predykcji z GT (tylko obrazy z rysą w GT)."""
    rows = [r for r in rows if r["gt_px"] > 0]
    out = {"n_images": len(rows)}
    if not rows:
        return out
    for key in ["length", "mean_width", "max_width", "components"]:
        g = np.array([r[f"gt_{key}"] for r in rows], dtype=float)
        p = np.array([r[f"pred_{key}"] for r in rows], dtype=float)
        r_ = float(np.corrcoef(g, p)[0, 1]) if g.std() > 0 and p.std() > 0 else float("nan")
        out[key] = {"gt_mean": float(g.mean()), "pred_mean": float(p.mean()),
                    "mae": float(np.abs(p - g).mean()), "bias": float((p - g).mean()), "pearson_r": r_}
    return out


def roc_auc(labels, scores):
    from scipy.stats import rankdata

    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def image_cls_metrics(labels, preds, scores=None):
    labels, preds = np.asarray(labels, bool), np.asarray(preds, bool)
    tp, fp = int((preds & labels).sum()), int((preds & ~labels).sum())
    fn, tn = int((~preds & labels).sum()), int((~preds & ~labels).sum())
    p, r = sdiv(tp, tp + fp), sdiv(tp, tp + fn)
    out = {"accuracy": sdiv(tp + tn, len(labels)), "precision": p, "recall": r,
           "f1": sdiv(2 * tp, 2 * tp + fp + fn), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    if scores is not None:
        out["roc_auc"] = roc_auc(labels, scores)
    return out


# --------------------------------------------------------------------------------------
# Trening
# --------------------------------------------------------------------------------------
def make_loaders(data, args, device):
    pin = device.type == "cuda"
    kw = dict(num_workers=args.num_workers, pin_memory=pin, persistent_workers=args.num_workers > 0)
    # Osobny generator tylko dla kolejności próbek (ustawiany na seed+epoka) - dzięki temu kolejność batchy
    # jest identyczna we wszystkich treningach i po wznowieniu przerwanego treningu.
    loader_gen = torch.Generator()
    loader_gen.manual_seed(args.seed)
    sampler = torch.utils.data.RandomSampler(data["train_ds"], generator=loader_gen)
    train_loader = DataLoader(data["train_ds"], batch_size=args.batch_size, sampler=sampler, drop_last=True, **kw)
    val_loader = DataLoader(data["val_ds"], batch_size=args.batch_size, shuffle=False, **kw)
    test_loader = DataLoader(data["test_ds"], batch_size=args.batch_size, shuffle=False, **kw)
    return train_loader, val_loader, test_loader, loader_gen


def lr_lambda_factory(total_steps, warmup_steps, floor=0.01):
    def f(step):
        warm = min(1.0, (step + 1) / max(1, warmup_steps))
        prog = min(step, total_steps) / max(1, total_steps)
        return warm * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog)))
    return f


@torch.no_grad()
def predict(model, img_u8, device, amp):
    x = normalize(img_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0))
    with make_autocast(device, amp):
        logits = model(x)
    return torch.sigmoid(logits.float())


@torch.no_grad()
def validate(model, loader, criterion, device, amp, desc="val"):
    model.eval()
    counter, loss_sum, n = SegCounter(0), 0.0, 0
    for img, msk, _ in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
        x, y = to_device_batch(img, msk, device)
        with make_autocast(device, amp):
            logits = model(normalize(x))
        loss_sum += criterion(logits, y).item() * x.shape[0]  # średnia po próbkach, nie po batchach
        n += x.shape[0]
        counter.update(torch.sigmoid(logits.float()) > 0.5, y > 0.5)
    return loss_sum / max(1, n), counter.summary()


def run_experiment(arch, config, args, data, loaders, device):
    train_loader, val_loader, test_loader, loader_gen = loaders
    name = f"{arch}__{config}"
    run_dir = Path(args.out) / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "test_metrics.json").exists():
        log.info(f"[{name}] ukończony wcześniej - pomijam")
        return
    amp = not args.no_amp
    criterion = BCEDiceLoss()
    last_p, best_p, hist_p = run_dir / "last.pth", run_dir / "best.pth", run_dir / "history.csv"

    seed_everything(args.seed)  # ta sama inicjalizacja dekodera dla obu konfiguracji danej architektury
    try:
        model = build_model(arch, config, args.encoder, load_weights=not last_p.exists()).to(device)
    except Exception as e:
        log.error(f"[{name}] nie udało się zbudować modelu / pobrać wag ({e}). "
                  f"Wagi ImageNet są pobierane z internetu przy pierwszym uruchomieniu.")
        raise
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(args.epochs * steps, steps))
    scaler = make_scaler(device, amp)
    start_epoch, best_iou, best_epoch, history = 0, -1.0, -1, []

    if last_p.exists():
        ck = torch.load(last_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_iou, best_epoch, history = ck["epoch"] + 1, ck["best_iou"], ck["best_epoch"], ck["history"]
        log.info(f"[{name}] wznawiam od epoki {start_epoch + 1}/{args.epochs} (najlepsze val IoU={best_iou:.4f})")
    else:
        log.info(f"[{name}] START: {ARCHS[arch][0]} + {args.encoder}, {CONFIGS[config][0]}, "
                 f"{n_params / 1e6:.1f} M parametrów, {steps} kroków/epokę")

    aug_gen = make_generator(device, args.seed)
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        loader_gen.manual_seed(args.seed * 1000 + epoch)  # identyczna kolejność batchy we wszystkich treningach
        aug_gen.manual_seed(args.seed * 1000 + epoch)      # identyczna augmentacja we wszystkich treningach
        loss_sum, n, nonfinite = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"{name} ep {epoch + 1}/{args.epochs}", leave=False, dynamic_ncols=True)
        for img, msk, _ in pbar:
            x, y = to_device_batch(img, msk, device)
            x, y = augment(x, y, aug_gen)
            with make_autocast(device, amp):
                logits = model(normalize(x))
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                nonfinite += 1
                opt.zero_grad(set_to_none=True)
                sched.step()
                continue
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            loss_sum += loss.item() * x.shape[0]
            n += x.shape[0]
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        if nonfinite:
            log.warning(f"[{name}] epoka {epoch + 1}: {nonfinite} batchy z NaN/inf w stracie (pominięte)")
        train_loss = loss_sum / max(1, n)
        val_loss, vm = validate(model, val_loader, criterion, device, amp)
        dt = time.time() - t0
        row = {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, "val_iou": vm["iou"],
               "val_dice_f1": vm["dice_f1"], "val_precision": vm["precision"], "val_recall": vm["recall"],
               "lr": opt.param_groups[0]["lr"], "epoch_time_s": dt}
        history.append(row)
        improved = not math.isnan(vm["iou"]) and vm["iou"] > best_iou
        if improved:
            best_iou, best_epoch = vm["iou"], epoch + 1
            atomic_torch_save({"model": model.state_dict(), "epoch": epoch + 1, "val_iou": best_iou,
                               "arch": arch, "config": config, "encoder": args.encoder}, best_p)
        atomic_torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                           "scheduler": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                           "best_iou": best_iou, "best_epoch": best_epoch, "history": history}, last_p)
        write_csv(history, hist_p)
        log.info(f"[{name}] ep {epoch + 1:>3}/{args.epochs} | train {train_loss:.4f} | val {val_loss:.4f} | "
                 f"IoU {vm['iou']:.4f} | Dice {vm['dice_f1']:.4f} | P {vm['precision']:.3f} R {vm['recall']:.3f} | "
                 f"{fmt_time(dt)}{'  * najlepsza' if improved else ''}")

    if not best_p.exists():
        raise RuntimeError(f"[{name}] brak best.pth - trening nie dał żadnego poprawnego wyniku walidacji")
    del opt, sched, scaler
    final_evaluation(model, name, arch, config, args, data, val_loader, test_loader, device, history,
                     best_epoch, best_iou, n_params)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def write_csv(rows, path: Path):
    if not rows:
        return
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------
# Ewaluacja końcowa: próg z walidacji, test, klasyfikacja obrazu, geometria
# --------------------------------------------------------------------------------------
@torch.no_grad()
def final_evaluation(model, name, arch, config, args, data, val_loader, test_loader, device, history,
                     best_epoch, best_iou, n_params):
    amp = not args.no_amp
    run_dir = Path(args.out) / "runs" / name
    ck = torch.load(run_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    log.info(f"[{name}] ewaluacja najlepszego checkpointu (epoka {best_epoch})")

    # --- 1) Walidacja: przegląd progów (jedno przejście) ---
    thr = np.round(np.arange(0.05, 0.951, 0.05), 2)
    thr_t = torch.tensor(thr, device=device, dtype=torch.float32).view(-1, 1, 1, 1, 1)
    T = len(thr)
    tp, fp, fn = np.zeros(T), np.zeros(T), np.zeros(T)
    v_pred_px, v_gt_px, v_maxp = [], [], []
    for img, msk, _ in tqdm(val_loader, desc=f"{name} prog", leave=False, dynamic_ncols=True):
        probs = predict(model, img, device, amp)
        gt = (msk.to(device) > 0).unsqueeze(1)
        preds = probs.unsqueeze(0) > thr_t                      # T x B x 1 x H x W
        tp += (preds & gt).sum(dim=(1, 2, 3, 4)).double().cpu().numpy()
        fp += (preds & ~gt).sum(dim=(1, 2, 3, 4)).double().cpu().numpy()
        fn += (~preds & gt).sum(dim=(1, 2, 3, 4)).double().cpu().numpy()
        v_pred_px.append(preds.sum(dim=(2, 3, 4)).T.cpu().numpy())  # B x T
        v_gt_px.append(gt.sum(dim=(1, 2, 3)).cpu().numpy())
        v_maxp.append(probs.amax(dim=(1, 2, 3)).float().cpu().numpy())
    dice_curve = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    iou_curve = tp / np.maximum(1, tp + fp + fn)
    bi = int(np.argmax(dice_curve))
    best_thr = float(thr[bi])
    v_pred_px, v_gt_px, v_maxp = np.concatenate(v_pred_px), np.concatenate(v_gt_px), np.concatenate(v_maxp)
    log.info(f"[{name}] próg z walidacji: {best_thr:.2f} (val Dice {dice_curve[bi]:.4f}, przy 0.5: "
             f"{dice_curve[int(np.argmin(np.abs(thr - 0.5)))]:.4f})")

    # Klasyfikacja obrazu: rysa jeśli przewidziano > min_area pikseli rysy (min_area dobrane na walidacji)
    v_lab = v_gt_px > 0
    cls_info = None
    if v_lab.any() and (~v_lab).any():
        cands = [0, 5, 10, 25, 50, 100, 200, 400, 800]
        f1s = [image_cls_metrics(v_lab, v_pred_px[:, bi] > a)["f1"] for a in cands]
        min_area = cands[int(np.nanargmax(f1s))]
        cls_info = {"min_area_px": min_area, "val": image_cls_metrics(v_lab, v_pred_px[:, bi] > min_area, v_maxp)}
    else:
        log.info(f"[{name}] klasyfikacja obrazu pominięta: w walidacji brak obrazów "
                 f"{'bez rys' if v_lab.all() else 'z rysami'}")

    # --- 2) Test: próg 0.5 i próg z walidacji, metryki per obraz, geometria ---
    c05, cbt = SegCounter(args.tolerance), SegCounter(args.tolerance)
    names = data["test_meta"]["names"]
    rows = []
    for img, msk, idx in tqdm(test_loader, desc=f"{name} test", leave=False, dynamic_ncols=True):
        probs = predict(model, img, device, amp)
        gt = (msk.to(device) > 0).unsqueeze(1)
        p05, pbt = probs > 0.5, probs > best_thr
        c05.update(p05, gt)
        cbt.update(pbt, gt)
        i_tp = (pbt & gt).sum(dim=(1, 2, 3)).cpu().numpy()
        i_fp = (pbt & ~gt).sum(dim=(1, 2, 3)).cpu().numpy()
        i_fn = (~pbt & gt).sum(dim=(1, 2, 3)).cpu().numpy()
        maxp = probs.amax(dim=(1, 2, 3)).cpu().numpy()
        pb_np, gt_np = pbt[:, 0].cpu().numpy(), gt[:, 0].cpu().numpy()
        for b in range(len(idx)):
            gpx, ppx = int(i_tp[b] + i_fn[b]), int(i_tp[b] + i_fp[b])
            denom = i_tp[b] + i_fp[b] + i_fn[b]
            r = {"name": names[int(idx[b])], "index": int(idx[b]), "gt_px": gpx, "pred_px": ppx,
                 "iou": float(i_tp[b] / denom) if denom else 1.0,
                 "dice": float(2 * i_tp[b] / (2 * i_tp[b] + i_fp[b] + i_fn[b])) if denom else 1.0,
                 "max_prob": float(maxp[b])}
            for k, v in crack_geometry(gt_np[b]).items():
                r[f"gt_{k}"] = v
            for k, v in crack_geometry(pb_np[b]).items():
                r[f"pred_{k}"] = v
            rows.append(r)
    write_csv(rows, run_dir / "test_per_image.csv")

    test_cls = None
    t_lab = np.array([r["gt_px"] > 0 for r in rows])
    if cls_info is not None and t_lab.any() and (~t_lab).any():
        t_pred = np.array([r["pred_px"] > cls_info["min_area_px"] for r in rows])
        test_cls = image_cls_metrics(t_lab, t_pred, np.array([r["max_prob"] for r in rows]))
        cls_info["test"] = test_cls

    result = {
        "run": name, "arch": arch, "config": config, "arch_label": ARCHS[arch][0],
        "config_label": CONFIGS[config][0], "encoder": args.encoder, "params": n_params,
        "best_epoch": best_epoch, "best_val_iou@0.5": best_iou, "threshold": best_thr,
        "train_time_s": float(sum(h["epoch_time_s"] for h in history)),
        "val_threshold_curve": {"thresholds": thr.tolist(), "dice": dice_curve.tolist(), "iou": iou_curve.tolist()},
        "test@0.5": c05.summary(), "test@thr": cbt.summary(),
        "image_classification": cls_info,
        "geometry": geometry_summary(rows),
        "per_image_mean_iou_cracked": float(np.mean([r["iou"] for r in rows if r["gt_px"] > 0]))
        if any(r["gt_px"] > 0 for r in rows) else float("nan"),
    }
    save_json(result, run_dir / "test_metrics.json")
    m = result["test@thr"]
    log.info(f"[{name}] TEST (próg {best_thr:.2f}): IoU {m['iou']:.4f} | Dice {m['dice_f1']:.4f} | "
             f"P {m['precision']:.3f} | R {m['recall']:.3f} | F1 tol{args.tolerance}px "
             f"{m.get(f'f1_tol{args.tolerance}', float('nan')):.4f}")


# --------------------------------------------------------------------------------------
# Benchmark czasu (pkt 3 PDF): 1 epoka na ~100 obrazach -> ekstrapolacja na cały plan
# --------------------------------------------------------------------------------------
def run_benchmark(args, data, device):
    from torch.utils.data import Subset

    amp = not args.no_amp
    n_tr, n_va, n_te = len(data["train_ds"]), len(data["val_ds"]), len(data["test_ds"])
    k = min(args.benchmark_images, n_tr)
    kv = min(args.benchmark_images, n_va)
    # persistent_workers: procesy workerów startują raz (w przebiegu rozgrzewkowym), a nie przy każdym pomiarze.
    # Na Windows start workera trwa kilka-kilkanaście sekund i bez tego zawyżał wynik benchmarku kilkukrotnie.
    kw = dict(num_workers=args.num_workers, pin_memory=device.type == "cuda",
              persistent_workers=args.num_workers > 0)
    tr_loader = DataLoader(Subset(data["train_ds"], list(range(k))), batch_size=args.batch_size, shuffle=True,
                           drop_last=True, **kw)
    va_loader = DataLoader(Subset(data["val_ds"], list(range(kv))), batch_size=args.batch_size, **kw)
    criterion = BCEDiceLoss()
    gen = make_generator(device, args.seed)
    results = {}
    log.info(f"BENCHMARK: {k} obrazów train, {kv} val, batch {args.batch_size}, {args.img_size}px, "
             f"AMP={'tak' if amp and device.type == 'cuda' else 'nie'}, urządzenie {device}")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    for arch in args.archs:
        seed_everything(args.seed)
        model = build_model(arch, "scratch", args.encoder).to(device)  # czas taki sam jak dla pretrained
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scaler = make_scaler(device, amp)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            for rep in range(2):  # rep 0 = rozgrzewka (cudnn.benchmark, alokacje), rep 1 = pomiar
                model.train()
                sync()
                t0 = time.time()
                for img, msk, _ in tr_loader:
                    x, y = to_device_batch(img, msk, device)
                    x, y = augment(x, y, gen)
                    with make_autocast(device, amp):
                        logits = model(normalize(x))
                    loss = criterion(logits, y)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                sync()
                t_train = (time.time() - t0) / max(1, len(tr_loader) * args.batch_size)
                t0 = time.time()
                validate(model, va_loader, criterion, device, amp, desc="bench val")
                sync()
                t_val = (time.time() - t0) / max(1, kv)
        except torch.cuda.OutOfMemoryError:
            log.error(f"[{arch}] BRAK PAMIĘCI GPU przy batch {args.batch_size} - zmniejsz --batch-size")
            del model, opt
            torch.cuda.empty_cache()
            results[arch] = {"oom": True}
            continue
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else float("nan")
        epoch_s = t_train * (n_tr // args.batch_size) * args.batch_size + t_val * n_va
        eval_s = t_val * (n_va + n_te) * 1.3  # przegląd progów + test + geometria (szacunek)
        run_s = args.epochs * epoch_s + eval_s
        results[arch] = {"s_per_train_img": t_train, "s_per_val_img": t_val, "epoch_s": epoch_s,
                         "run_s": run_s, "peak_gpu_mem_gb": peak, "params_M": count_params(model) / 1e6}
        log.info(f"[{arch}] {t_train * 1000:.1f} ms/obraz train, {t_val * 1000:.1f} ms/obraz val -> epoka "
                 f"~{fmt_time(epoch_s)}, trening {args.epochs} epok ~{fmt_time(run_s)}, szczyt VRAM {peak:.2f} GB")
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ok = [r for r in results.values() if not r.get("oom")]
    total = sum(r["run_s"] for r in ok) * len(args.configs)
    lines = [
        "BENCHMARK CZASU TRENINGU (pomiar na małej próbce, ekstrapolacja na cały plan)",
        f"urządzenie: {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}",
        f"rozdzielczość {args.img_size}px, batch {args.batch_size}, epoki {args.epochs}, AMP {amp}",
        f"obrazy: train {n_tr}, val {n_va}, test {n_te}",
        "",
        f"{'architektura':<15}{'ms/obraz tr':>12}{'epoka':>14}{'1 trening':>14}{'VRAM GB':>10}",
    ]
    for arch, r in results.items():
        if r.get("oom"):
            lines.append(f"{ARCHS[arch][0]:<15}{'OOM - zmniejsz batch':>50}")
        else:
            lines.append(f"{ARCHS[arch][0]:<15}{r['s_per_train_img'] * 1000:>12.1f}{fmt_time(r['epoch_s']):>14}"
                         f"{fmt_time(r['run_s']):>14}{r['peak_gpu_mem_gb']:>10.2f}")
    lines += ["", f"CAŁY PLAN ({len(args.archs)} arch. x {len(args.configs)} konfig. = "
                  f"{len(args.archs) * len(args.configs)} treningów): ~{fmt_time(total)}",
              "Jeśli za długo: zmniejsz --epochs, użyj --subset 0.5 albo --img-size 192 (wtedy nowy --out)."]
    txt = "\n".join(lines)
    (Path(args.out) / "benchmark.txt").write_text(txt, encoding="utf-8")
    save_json({"results": results, "total_s": total, "args": vars(args)}, Path(args.out) / "benchmark.json")
    print("\n" + txt + "\n")


# --------------------------------------------------------------------------------------
# Raport: tabele i wykresy
# --------------------------------------------------------------------------------------
def style_matplotlib(plt):
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT, "axes.titlecolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "font.size": 9,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def collect_results(args):
    res = []
    for config in CONFIGS:
        for arch in ARCHS:
            p = Path(args.out) / "runs" / f"{arch}__{config}" / "test_metrics.json"
            if p.exists():
                r = load_json(p)
                hp = p.parent / "history.csv"
                with open(hp, encoding="utf-8") as f:
                    r["history"] = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
                res.append(r)
    return res


def f4(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"


def make_report(args, data, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    style_matplotlib(plt)
    out = Path(args.out) / "raport"
    out.mkdir(parents=True, exist_ok=True)
    res = collect_results(args)
    if not res:
        log.warning("Brak ukończonych treningów - raport pominięty")
        return
    tol = args.tolerance
    log.info(f"Raport z {len(res)} ukończonych treningów -> {out}")

    # --- tabele ---
    flat = []
    for r in res:
        a, b = r["test@thr"], r["test@0.5"]
        row = {"architektura": r["arch_label"], "konfiguracja": r["config_label"], "parametry_M": r["params"] / 1e6,
               "najlepsza_epoka": r["best_epoch"], "val_IoU@0.5": r["best_val_iou@0.5"], "prog": r["threshold"],
               "test_IoU": a["iou"], "test_Dice_F1": a["dice_f1"], "test_precision": a["precision"],
               "test_recall": a["recall"], "test_mIoU": a["miou"], f"test_F1_tol{tol}px": a.get(f"f1_tol{tol}"),
               "test_IoU@0.5": b["iou"], "test_Dice@0.5": b["dice_f1"], f"test_F1_tol{tol}px@0.5": b.get(f"f1_tol{tol}"),
               "sredni_IoU_per_obraz": r["per_image_mean_iou_cracked"], "czas_treningu_min": r["train_time_s"] / 60}
        ic = (r.get("image_classification") or {}).get("test")
        if ic:
            row.update({"obraz_accuracy": ic["accuracy"], "obraz_F1": ic["f1"], "obraz_AUC": ic.get("roc_auc")})
        g = r.get("geometry", {})
        for key in ["length", "mean_width", "max_width"]:
            if key in g:
                row[f"geom_{key}_MAE_px"] = g[key]["mae"]
                row[f"geom_{key}_bias_px"] = g[key]["bias"]
                row[f"geom_{key}_r"] = g[key]["pearson_r"]
        flat.append(row)
    keys = []
    for row in flat:
        keys += [k for k in row if k not in keys]
    with open(out / "results_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(flat)

    md = ["# Wyniki eksperymentów - segmentacja rys", "",
          f"Enkoder: {args.encoder}, {args.img_size}px, {args.epochs} epok, batch {args.batch_size}, "
          f"AdamW lr={args.lr}, wd={args.weight_decay}, seed {args.seed}, strata BCE+Dice.", "",
          "## Segmentacja - zbiór testowy (próg dobrany na walidacji)", "",
          f"| Architektura | Konfiguracja | Próg | IoU | Dice/F1 | Precision | Recall | mIoU | F1 tol {tol}px | Epoka | Czas |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        a = r["test@thr"]
        md.append(f"| {r['arch_label']} | {r['config_label']} | {r['threshold']:.2f} | {f4(a['iou'])} | "
                  f"{f4(a['dice_f1'])} | {f4(a['precision'])} | {f4(a['recall'])} | {f4(a['miou'])} | "
                  f"{f4(a.get(f'f1_tol{tol}'))} | {r['best_epoch']} | {fmt_time(r['train_time_s'])} |")
    md += ["", "## Segmentacja - zbiór testowy (stały próg 0.5)", "",
           f"| Architektura | Konfiguracja | IoU | Dice/F1 | Precision | Recall | F1 tol {tol}px |", "|---|---|---|---|---|---|---|"]
    for r in res:
        b = r["test@0.5"]
        md.append(f"| {r['arch_label']} | {r['config_label']} | {f4(b['iou'])} | {f4(b['dice_f1'])} | "
                  f"{f4(b['precision'])} | {f4(b['recall'])} | {f4(b.get(f'f1_tol{tol}'))} |")
    if any((r.get("image_classification") or {}).get("test") for r in res):
        md += ["", "## Klasyfikacja obrazu (rysa / brak) wyprowadzona z segmentacji", "",
               "| Architektura | Konfiguracja | Min. pole [px] | Accuracy | Precision | Recall | F1 | ROC AUC | TP | FP | FN | TN |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in res:
            ci = r.get("image_classification") or {}
            t = ci.get("test")
            if t:
                md.append(f"| {r['arch_label']} | {r['config_label']} | {ci['min_area_px']} | {f4(t['accuracy'])} | "
                          f"{f4(t['precision'])} | {f4(t['recall'])} | {f4(t['f1'])} | {f4(t.get('roc_auc'))} | "
                          f"{t['tp']} | {t['fp']} | {t['fn']} | {t['tn']} |")
    else:
        md += ["", "_Klasyfikacja obrazu: pominięta (zbiór nie zawiera obrazów bez rys albo z rysami)._"]
    md += ["", f"## Geometria rys (obrazy z rysą w GT, piksele przy {args.img_size}px)", "",
           "Bias = średnio (predykcja − GT); dodatni = model zawyża. Szerokość ±1 px (dyskretyzacja).", "",
           "| Architektura | Konfiguracja | Długość GT | Długość MAE | Długość bias | Szer. GT | Szer. MAE | Szer. bias | Szer. r | Maks. szer. MAE |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        g = r.get("geometry", {})
        if "length" in g:
            L, W, M = g["length"], g["mean_width"], g["max_width"]
            md.append(f"| {r['arch_label']} | {r['config_label']} | {L['gt_mean']:.1f} | {L['mae']:.1f} | "
                      f"{L['bias']:+.1f} | {W['gt_mean']:.2f} | {W['mae']:.2f} | {W['bias']:+.2f} | "
                      f"{f4(W['pearson_r'])} | {M['mae']:.2f} |")
    (out / "results_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    ls = {"pretrained": "-", "scratch": "--"}
    legend_handles = ([Line2D([0], [0], color=ARCH_COLORS[a], lw=2, label=ARCHS[a][0]) for a in ARCHS
                       if any(r["arch"] == a for r in res)] +
                      [Line2D([0], [0], color=TEXT2, lw=2, ls=ls[c], label=CONFIGS[c][0]) for c in CONFIGS
                       if any(r["config"] == c for r in res)])

    # --- krzywe uczenia ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for r in res:
        h = r["history"]
        ep = [x["epoch"] for x in h]
        kw = dict(color=ARCH_COLORS[r["arch"]], ls=ls[r["config"]])
        axes[0].plot(ep, [x["train_loss"] for x in h], **kw)
        axes[1].plot(ep, [x["val_loss"] for x in h], **kw)
        axes[2].plot(ep, [x["val_iou"] for x in h], **kw)
        be = r["best_epoch"]
        axes[2].plot([be], [h[be - 1]["val_iou"]], "o", color=ARCH_COLORS[r["arch"]], ms=6,
                     markeredgecolor="white", markeredgewidth=1.5)
    from matplotlib.ticker import MaxNLocator
    for a, t in zip(axes, ["Strata treningowa (BCE+Dice)", "Strata walidacyjna", "IoU rysy - walidacja (próg 0.5)"]):
        a.set_title(t)
        a.set_xlabel("Epoka")
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[2].legend(handles=legend_handles, loc="best", framealpha=0.9, frameon=True, edgecolor=GRID)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)
    plt.close(fig)

    # --- słupki: IoU i F1 z tolerancją ---
    archs = [a for a in ARCHS if any(r["arch"] == a for r in res)]
    cfgs = [c for c in CONFIGS if any(r["config"] == c for r in res)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    metrics = [("iou", "IoU rysy"), ("dice_f1", "Dice / F1"), (f"f1_tol{tol}", f"F1 z tolerancją {tol} px")]
    width = 0.8 / len(cfgs)
    for ax, (mk, title) in zip(axes, metrics):
        for ci, c in enumerate(cfgs):
            for ai, a in enumerate(archs):
                r = next((x for x in res if x["arch"] == a and x["config"] == c), None)
                if r is None:
                    continue
                v = r["test@thr"].get(mk, float("nan"))
                xpos = ai + (ci - (len(cfgs) - 1) / 2) * width
                ax.bar(xpos, v, width * 0.92, color=ARCH_COLORS[a], alpha=1.0 if c == "pretrained" else 0.45,
                       hatch=None if c == "pretrained" else "//", edgecolor="white", linewidth=0)
                ax.text(xpos, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(archs)))
        ax.set_xticklabels([ARCHS[a][0] for a in archs])
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{title} - test")
        ax.grid(axis="x", visible=False)
    axes[0].legend(handles=[Patch(facecolor=TEXT2, label=CONFIGS["pretrained"][0]),
                            Patch(facecolor=TEXT2, alpha=0.45, hatch="//", label=CONFIGS["scratch"][0])],
                   loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "test_metrics_bars.png", dpi=150)
    plt.close(fig)

    # --- krzywe progu ---
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for r in res:
        cur = r["val_threshold_curve"]
        ax.plot(cur["thresholds"], cur["dice"], color=ARCH_COLORS[r["arch"]], ls=ls[r["config"]])
        i = cur["thresholds"].index(r["threshold"]) if r["threshold"] in cur["thresholds"] else int(np.argmax(cur["dice"]))
        ax.plot([cur["thresholds"][i]], [cur["dice"][i]], "o", color=ARCH_COLORS[r["arch"]], ms=7,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.axvline(0.5, color=TEXT2, lw=1, ls=":")
    ax.set_xlabel("Próg binaryzacji")
    ax.set_ylabel("Dice / F1 (walidacja)")
    ax.set_title("Dobór progu na walidacji (kropka = wybrany próg)")
    ax.legend(handles=legend_handles, loc="best", framealpha=0.9, frameon=True, edgecolor=GRID)
    fig.tight_layout()
    fig.savefig(out / "threshold_curves.png", dpi=150)
    plt.close(fig)

    # --- geometria: rozrzut GT vs predykcja ---
    per_img = {}
    for r in res:
        with open(Path(args.out) / "runs" / r["run"] / "test_per_image.csv", encoding="utf-8") as f:
            per_img[r["run"]] = list(csv.DictReader(f))
    for key, label in [("mean_width", "Średnia szerokość rysy [px]"), ("length", "Długość rysy [px]")]:
        allv = [float(x[f"{w}_{key}"]) for r in res for x in per_img[r["run"]] if int(x["gt_px"]) > 0
                for w in ("gt", "pred")]
        lim = max(1.0, float(np.percentile(allv, 99.5))) * 1.05 if allv else 1.0  # wspólna skala wszystkich paneli
        fig, axes = plt.subplots(len(cfgs), len(archs), figsize=(4.2 * len(archs), 4 * len(cfgs)), squeeze=False)
        for ci, c in enumerate(cfgs):
            for ai, a in enumerate(archs):
                ax = axes[ci, ai]
                r = next((x for x in res if x["arch"] == a and x["config"] == c), None)
                if r is None:
                    ax.axis("off")
                    continue
                rows = [x for x in per_img[r["run"]] if int(x["gt_px"]) > 0]
                g = np.array([float(x[f"gt_{key}"]) for x in rows])
                p = np.array([float(x[f"pred_{key}"]) for x in rows])
                ax.scatter(g, p, s=10, color=ARCH_COLORS[a], alpha=0.5, linewidths=0)
                ax.plot([0, lim], [0, lim], color=TEXT2, lw=1, ls="--")
                ax.set_xlim(0, lim)
                ax.set_ylim(0, lim)
                gm = r["geometry"].get(key, {})
                ax.set_title(f"{ARCHS[a][0]} - {CONFIGS[c][0]}\nMAE {gm.get('mae', float('nan')):.2f}, "
                             f"bias {gm.get('bias', float('nan')):+.2f}, r {gm.get('pearson_r', float('nan')):.2f}",
                             fontsize=9)
                ax.set_xlabel(f"GT: {label}")
                ax.set_ylabel("Predykcja")
        fig.suptitle(f"{label}: predykcja vs GT (zbiór testowy, linia = idealna zgodność)", color=TEXT)
        fig.tight_layout()
        fig.savefig(out / f"geometry_{key}_scatter.png", dpi=150)
        plt.close(fig)

    # --- siatki predykcji: losowe i najgorsze ---
    prediction_grids(args, data, device, res, per_img, out, plt, Patch)
    log.info(f"Raport gotowy: {out}")


@torch.no_grad()
def prediction_grids(args, data, device, res, per_img, out, plt, Patch):
    amp = not args.no_amp
    test_imgs = np.load(data["test_npy"][0], mmap_mode="r")
    test_msks = np.load(data["test_npy"][1], mmap_mode="r")
    names = data["test_meta"]["names"]
    n = len(names)
    runs = [r["run"] for r in res]
    iou = np.full((n, len(runs)), np.nan)
    gt_px = np.zeros(n)
    for k, run in enumerate(runs):
        for row in per_img[run]:
            iou[int(row["index"]), k] = float(row["iou"])
            gt_px[int(row["index"])] = int(row["gt_px"])
    rng = np.random.default_rng(args.seed)
    cracked = np.where(gt_px > 0)[0]
    sets = {}
    if len(cracked):
        sets["predictions_random"] = ("Losowe obrazy testowe z rysą",
                                      rng.choice(cracked, size=min(6, len(cracked)), replace=False))
        mean_iou = np.nanmean(iou[cracked], axis=1)
        sets["predictions_worst"] = ("Najtrudniejsze obrazy (najniższe średnie IoU wszystkich modeli)",
                                     cracked[np.argsort(mean_iou)[:6]])
        disagreement = np.nanmax(iou[cracked], axis=1) - np.nanmin(iou[cracked], axis=1)
        sets["predictions_disagreement"] = ("Największa rozbieżność między modelami (max IoU - min IoU)",
                                            cracked[np.argsort(-disagreement)[:6]])
    empty = np.where(gt_px == 0)[0]
    if len(empty):
        fp_px = np.zeros(len(empty))
        for run in runs:
            d = {int(x["index"]): int(x["pred_px"]) for x in per_img[run]}
            fp_px += np.array([d[i] for i in empty])
        sets["predictions_false_alarms"] = ("Obrazy bez rysy z największą liczbą fałszywych alarmów",
                                            empty[np.argsort(-fp_px)[:6]])
    if not sets:
        return
    all_idx = sorted({int(i) for _, idx in sets.values() for i in idx})
    batch = torch.from_numpy(np.ascontiguousarray(test_imgs[all_idx]))
    preds = {}
    for r in res:
        model = build_model(r["arch"], r["config"], r["encoder"], load_weights=False).to(device)
        ck = torch.load(Path(args.out) / "runs" / r["run"] / "best.pth", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        model.eval()
        probs = torch.cat([predict(model, batch[i:i + 8], device, amp) for i in range(0, len(all_idx), 8)])
        preds[r["run"]] = (probs[:, 0] > r["threshold"]).cpu().numpy()
        del model
    pos = {j: p for p, j in enumerate(all_idx)}
    for fname, (title, idx) in sets.items():
        ncol = 2 + len(res)
        fig, axes = plt.subplots(len(idx), ncol, figsize=(2.1 * ncol, 2.25 * len(idx) + 0.8), squeeze=False)
        for rI, j in enumerate(idx):
            j = int(j)
            gt = test_msks[j].astype(bool)
            axes[rI, 0].imshow(test_imgs[j])
            axes[rI, 0].set_ylabel(names[j][:18], fontsize=7, color=TEXT2)
            axes[rI, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
            for k, r in enumerate(res):
                p = preds[r["run"]][pos[j]]
                em = np.zeros(gt.shape + (3,))
                em[p & gt], em[p & ~gt], em[~p & gt] = ERR_TP, ERR_FP, ERR_FN
                ax = axes[rI, 2 + k]
                ax.imshow(em)
                ii = iou[j, runs.index(r["run"])]
                ax.text(0.03, 0.97, f"IoU {ii:.2f}" if gt.any() else f"FP {int(p.sum())} px",
                        transform=ax.transAxes, fontsize=7, va="top", color="white",
                        bbox=dict(facecolor="black", alpha=0.6, pad=1.5, linewidth=0))
        heads = ["Obraz", "GT"] + [f"{r['arch_label']}\n{r['config_label']}" for r in res]
        for c, h in enumerate(heads):
            axes[0, c].set_title(h, fontsize=8)
        for a in axes.ravel():
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
            for s in a.spines.values():
                s.set_visible(False)
        fig.legend(handles=[Patch(facecolor=ERR_TP, edgecolor=TEXT2, label="TP - trafiona rysa"),
                            Patch(facecolor=ERR_FP, label="FP - fałszywy alarm"),
                            Patch(facecolor=ERR_FN, label="FN - przeoczona rysa")],
                   loc="lower center", ncol=3, fontsize=8)
        fig.suptitle(title, color=TEXT)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(out / f"{fname}.png", dpi=130)
        plt.close(fig)


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Segmentacja rys: U-Net / FPN / DeepLabV3+ x pretrening vs od zera",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", default=str(DEFAULT_DATA), help="folder z Train/ i Test/ (images/, masks/)")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="folder wyników (cache, checkpointy, raport)")
    p.add_argument("--archs", nargs="+", default=list(ARCHS), choices=list(ARCHS))
    p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--img-size", type=int, default=256, help="rozdzielczość wejścia (wielokrotność 32)")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--subset", type=float, default=1.0, help="ułamek zbioru treningowego (np. 0.5)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tolerance", type=int, default=2, help="tolerancja [px] dla F1 z tolerancją")
    p.add_argument("--num-workers", type=int, default=0,
                   help="0 = wczytywanie w głównym procesie (dane są w cache, to wystarcza i omija narzut Windows)")
    p.add_argument("--cache-workers", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true", help="wyłącz mixed precision")
    p.add_argument("--benchmark", action="store_true", help="tylko pomiar czasu i ekstrapolacja planu")
    p.add_argument("--benchmark-images", type=int, default=100)
    p.add_argument("--report-only", action="store_true", help="tylko raport z ukończonych treningów")
    return p.parse_args()


def check_config(args):
    path = Path(args.out) / "config.json"
    cur = {k: getattr(args, k) for k in CRITICAL_PARAMS}
    if path.exists():
        old = load_json(path)
        diff = {k: (old.get(k), cur[k]) for k in CRITICAL_PARAMS if old.get(k) != cur[k]}
        if diff:
            log.error("Parametry różnią się od zapisanych w " + str(path) + ": " +
                      ", ".join(f"{k}: {a} -> {b}" for k, (a, b) in diff.items()) +
                      ". Wyniki nie byłyby porównywalne - użyj innego --out albo usuń stary folder.")
            sys.exit(1)
    else:
        save_json(cur, path)


def main():
    args = parse_args()
    setup_logging(Path(args.out))
    if args.img_size % 32:
        log.error("--img-size musi być wielokrotnością 32")
        sys.exit(1)
    device = pick_device(args.device)
    torch.backends.cudnn.benchmark = True
    log.info("=" * 90)
    log.info(f"PyTorch {torch.__version__}, smp {smp.__version__}, urządzenie: {device}"
             + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    log.info("Argumenty: " + json.dumps(vars(args), ensure_ascii=False))
    if device.type == "cpu":
        log.warning("Brak GPU - trening na CPU będzie bardzo wolny. Sprawdź instalację PyTorch z CUDA.")

    data = prepare_data(args)

    if args.benchmark:
        run_benchmark(args, data, device)
        return
    if args.report_only:
        make_report(args, data, device)
        return

    check_config(args)
    loaders = make_loaders(data, args, device)
    plan = [(a, c) for c in args.configs for a in args.archs]
    t_start = time.time()
    for i, (arch, config) in enumerate(plan, 1):
        log.info(f"===== Trening {i}/{len(plan)}: {ARCHS[arch][0]} / {CONFIGS[config][0]} =====")
        try:
            run_experiment(arch, config, args, data, loaders, device)
        except KeyboardInterrupt:
            log.warning("Przerwano - uruchom ponownie tę samą komendę, aby wznowić.")
            raise
        except Exception as e:  # jeden nieudany trening nie zatrzymuje całej nocy
            log.exception(f"[{arch}__{config}] BŁĄD: {e} - przechodzę do kolejnego treningu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
        try:
            make_report(args, data, device)  # raport aktualizowany po każdym treningu
        except Exception as e:
            log.exception(f"Błąd raportu: {e}")
    log.info(f"KONIEC. Łączny czas tej sesji: {fmt_time(time.time() - t_start)}. Wyniki: {Path(args.out) / 'raport'}")


if __name__ == "__main__":
    main()