#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Analiza dodatkowa: wyniki segmentacji osobno dla każdego źródła w zbiorze (bez nowych treningów).

Concrete Crack Conglomerate Dataset to zlepek kilku zbiorów (CRACK500, Rissbilder, CrackTree200, ...),
więc jedno IoU dla całego testu może ukrywać różnice między nimi. Skrypt czyta pliki
wyniki/runs/<model>__<konfiguracja>/test_per_image.csv zapisane przez crack_segmentation_experiments.py
i dla każdego źródła liczy:
  * IoU klasy "rysa" sumowane po pikselach (jak w głównym raporcie), na obrazach z rysą,
  * medianę średniej szerokości rysy w prawdziwej masce [px przy 256 px],
  * na obrazach bez rysy: ile z nich dostało choć jeden piksel "rysy" (fałszywy alarm).

Dodatkowo sprawdza, które źródła trafiłyby do walidacji przy podziale z notatnika z zajęć
(pierwsze 20% posortowanych nazw plików), na podstawie wyniki/split.json.

Wyniki trafiają do wyniki/raport/: per_source_iou.md, per_source_iou.csv i per_source_iou.png.
Nie wymaga GPU ani PyTorch; wykres powstaje, jeśli jest zainstalowany matplotlib.

Uruchomienie (po treningach albo na rozpakowanym folderze wyniki/):
    python analiza_wg_zrodel.py
    python analiza_wg_zrodel.py --out sciezka/do/wyniki
"""

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = SCRIPT_DIR / "wyniki"

# Te same nazwy i kolory co w crack_segmentation_experiments.py
ARCHS = {"unet": "U-Net", "fpn": "FPN", "deeplabv3plus": "DeepLabV3+"}
CONFIGS = {"pretrained": "pretrening ImageNet", "scratch": "od zera"}
ARCH_COLORS = {"unet": "#257de0", "fpn": "#f47230", "deeplabv3plus": "#00b894"}
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

# Prefiks nazwy pliku -> nazwa źródła (kolejność ma znaczenie: najdłuższe prefiksy najpierw)
SOURCES = [
    ("rissbilder", "Rissbilder"),
    ("cracktree", "CrackTree200"),
    ("crack500", "CRACK500"),
    ("deepcrack", "DeepCrack"),
    ("eugen", "Eugen Muller"),
    ("volker", "Volker"),
    ("noncrack", "beton bez rys"),
    ("gaps", "GAPs"),
    ("cfd", "CFD"),
]


def source_of(name: str) -> str:
    low = name.lower()
    for prefix, label in SOURCES:
        if low.startswith(prefix):
            return label
    return "inne"


def read_per_image(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def true_positives(gt_px: int, pred_px: int, iou: float) -> int:
    """W test_per_image.csv: iou = TP / (TP + FP + FN), a gt_px + pred_px = 2 TP + FP + FN,
    więc TP = iou * (gt_px + pred_px) / (1 + iou)."""
    if gt_px + pred_px == 0:
        return 0
    return round(iou * (gt_px + pred_px) / (1.0 + iou))


def analyse_run(rows):
    """Zwraca słownik źródło -> statystyki dla jednego treningu oraz IoU całego testu."""
    acc = defaultdict(lambda: {"n": 0, "n_crack": 0, "tp": 0, "union": 0, "widths": [], "fa": 0, "n_clean": 0})
    all_tp = all_union = 0
    for r in rows:
        name = r.get("name") or next(iter(r.values()))
        gt, pred, iou = int(float(r["gt_px"])), int(float(r["pred_px"])), fnum(r["iou"])
        tp = true_positives(gt, pred, iou)
        union = gt + pred - tp
        all_tp += tp
        all_union += union
        a = acc[source_of(name)]
        a["n"] += 1
        if gt > 0:
            a["n_crack"] += 1
            a["tp"] += tp
            a["union"] += union
            w = fnum(r.get("gt_mean_width"))
            if not math.isnan(w):
                a["widths"].append(w)
        else:
            a["n_clean"] += 1
            a["fa"] += int(pred > 0)
    out = {}
    for src, a in acc.items():
        out[src] = {
            "n_images": a["n"],
            "n_cracked": a["n_crack"],
            "iou": a["tp"] / a["union"] if a["union"] else math.nan,
            "median_width_px": statistics.median(a["widths"]) if a["widths"] else math.nan,
            "n_clean": a["n_clean"],
            "false_alarm_images": a["fa"],
        }
    return out, (all_tp / all_union if all_union else math.nan)


def notebook_split_sources(split_path: Path, val_split: float = 0.2):
    """Źródła w walidacji, gdyby wziąć pierwsze 20% posortowanych nazw (jak w notatniku z zajęć)."""
    sp = json.loads(split_path.read_text(encoding="utf-8-sig"))
    names = sorted(list(sp["train"]) + list(sp["val"]))
    k = int(len(names) * val_split)
    return len(names), k, Counter(source_of(n) for n in names[:k]), Counter(source_of(n) for n in names)


def fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def make_plot(runs, sources, info, path: Path, min_n: int):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        print("Brak matplotlib - pomijam wykres (tabele są zapisane).")
        return False
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT, "axes.titlecolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "font.size": 9,
        "legend.frameon": False,
    })
    keys = [k for k in runs]  # (arch, config) w stałej kolejności
    width = 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(sources)), 4.6))
    ax.grid(axis="x", visible=False)
    for i, src in enumerate(sources):
        for j, (arch, config) in enumerate(keys):
            v = runs[(arch, config)][src]["iou"]
            if math.isnan(v):
                continue
            x = i - 0.4 + width * (j + 0.5)
            ax.bar(x, v, width * 0.92, color=ARCH_COLORS[arch], alpha=1.0 if config == "pretrained" else 0.45,
                   hatch=None if config == "pretrained" else "//", edgecolor="white", linewidth=0)
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=TEXT, rotation=90)
    labels = []
    for src in sources:
        n, w = info[src]["n_cracked"], info[src]["median_width_px"]
        mark = " *" if n < min_n else ""
        labels.append(f"{src}{mark}\nrysy ~{w:.1f} px\nn = {n}")
    ax.set_xticks(range(len(sources)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("IoU klasy rysa (test)")
    ax.set_title("IoU według źródła danych, od najcieńszych rys (próg z walidacji)")
    handles = [Patch(facecolor=ARCH_COLORS[a], label=ARCHS[a]) for a in ARCHS]
    handles += [Patch(facecolor=TEXT2, label=CONFIGS["pretrained"]),
                Patch(facecolor=TEXT2, alpha=0.45, hatch="//", label=CONFIGS["scratch"])]
    ax.legend(handles=handles, ncol=5, loc="upper left", fontsize=8)
    if any(info[s]["n_cracked"] < min_n for s in sources):
        fig.text(0.01, 0.01, f"* mniej niż {min_n} obrazów z rysą: traktować jako sygnał, nie dowód",
                 fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main():
    p = argparse.ArgumentParser(description="IoU segmentacji rys osobno dla każdego źródła w zbiorze",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out", default=str(DEFAULT_OUT), help="folder wyników z crack_segmentation_experiments.py")
    p.add_argument("--min-n", type=int, default=30, help="poniżej tylu obrazów z rysą wynik oznaczany jako mała próbka")
    args = p.parse_args()

    out = Path(args.out)
    report = out / "raport"
    report.mkdir(parents=True, exist_ok=True)

    runs, overall = {}, {}
    for config in CONFIGS:
        for arch in ARCHS:
            run_dir = out / "runs" / f"{arch}__{config}"
            csv_path = run_dir / "test_per_image.csv"
            if not csv_path.exists():
                print(f"Brak {csv_path} - pomijam")
                continue
            runs[(arch, config)], overall[(arch, config)] = analyse_run(read_per_image(csv_path))
            # Kontrola: suma po źródłach musi dać IoU z test_metrics.json (próg z walidacji)
            mpath = run_dir / "test_metrics.json"
            if mpath.exists():
                ref = json.loads(mpath.read_text(encoding="utf-8")).get("test@thr", {}).get("iou")
                if ref is not None and abs(ref - overall[(arch, config)]) > 1e-6:
                    print(f"UWAGA [{arch}__{config}]: IoU z test_per_image.csv {overall[(arch, config)]:.6f} "
                          f"różni się od test_metrics.json {ref:.6f}")
    if not runs:
        sys.exit(f"Nie znaleziono żadnego test_per_image.csv w {out / 'runs'}")

    # Źródła z rysami, od najcieńszych (mediana szerokości w prawdziwej masce jest ta sama we wszystkich runach)
    first = next(iter(runs.values()))
    cracked = sorted([s for s, v in first.items() if v["n_cracked"] > 0],
                     key=lambda s: first[s]["median_width_px"])
    clean = sorted(s for s, v in first.items() if v["n_clean"] > 0)

    # --- CSV ---
    with open(report / "per_source_iou.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "arch", "config", "n_images", "n_cracked", "median_width_px", "iou",
                    "n_clean", "false_alarm_images"])
        for (arch, config), res in runs.items():
            for src in sorted(res, key=lambda s: (res[s]["n_cracked"] == 0, res[s]["median_width_px"])):
                v = res[src]
                w.writerow([src, arch, config, v["n_images"], v["n_cracked"],
                            "" if math.isnan(v["median_width_px"]) else round(v["median_width_px"], 2),
                            "" if math.isnan(v["iou"]) else round(v["iou"], 4),
                            v["n_clean"], v["false_alarm_images"]])

    # --- Markdown ---
    keys = list(runs)
    head = " | ".join(f"{ARCHS[a]} ({'pretr.' if c == 'pretrained' else 'od zera'})" for a, c in keys)
    md = ["# Wyniki według źródła danych (zbiór testowy)", "",
          "IoU klasy rysa liczone po pikselach, tylko na obrazach z rysą, przy progu dobranym na walidacji.",
          "Szerokość = mediana średniej szerokości rysy w prawdziwej masce, w pikselach przy 256 px.",
          f"Źródła z gwiazdką mają mniej niż {args.min_n} obrazów z rysą: wynik to sygnał, nie dowód.", "",
          f"| Źródło | Obrazy z rysą | Szerokość [px] | {head} |",
          "|---|---|---|" + "---|" * len(keys)]
    for src in cracked:
        n = first[src]["n_cracked"]
        cells = " | ".join(fmt(runs[k][src]["iou"]) for k in keys)
        md.append(f"| {src}{' *' if n < args.min_n else ''} | {n} | {fmt(first[src]['median_width_px'], 1)} | {cells} |")
    cells = " | ".join(fmt(overall[k], 4) for k in keys)
    md.append(f"| **cały test** | {sum(first[s]['n_cracked'] for s in cracked)} | | {cells} |")

    md += ["", "## Obrazy bez rys: ile dostało choć jeden piksel rysy", "",
           f"| Źródło | Obrazy bez rys | {head} |", "|---|---|" + "---|" * len(keys)]
    for src in clean:
        cells = " | ".join(str(runs[k][src]["false_alarm_images"]) for k in keys)
        md.append(f"| {src} | {first[src]['n_clean']} | {cells} |")
    md += ["", "Tabela klasyfikacji w results_summary.md liczy obraz jako uszkodzony dopiero powyżej "
               "minimalnego pola dobranego na walidacji, więc jej liczby FP mogą być niższe."]

    split_path = out / "split.json"
    if split_path.exists():
        n_all, k, val_src, all_src = notebook_split_sources(split_path)
        md += ["", "## Podział z notatnika z zajęć (pierwsze 20% posortowanych nazw)", "",
               f"Z {n_all} obrazów treningowych walidacja dostałaby {k}, wyłącznie z "
               f"{len(val_src)} z {len(all_src)} źródeł:", "",
               "| Źródło | W walidacji | W całej części treningowej |", "|---|---|---|"]
        for src, n in all_src.most_common():
            md.append(f"| {src} | {val_src.get(src, 0)} | {n} |")
        md += ["", "Dlatego skrypt główny używa losowego podziału 80/20 z seedem 42 (split.json)."]

    if make_plot(runs, cracked, first, report / "per_source_iou.png", args.min_n):
        md += ["", "![IoU według źródła](per_source_iou.png)"]
    (report / "per_source_iou.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"Zapisano: {report / 'per_source_iou.md'}, per_source_iou.csv"
          f"{', per_source_iou.png' if (report / 'per_source_iou.png').exists() else ''}")
    print("\n".join(md[:9 + len(cracked)]))


if __name__ == "__main__":
    main()
