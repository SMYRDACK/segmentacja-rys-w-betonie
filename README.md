# Segmentacja rys w betonie

Projekt z przedmiotu *Przetwarzanie i analiza cyfrowych danych przestrzennych i budowlanych metodami sztucznej inteligencji* (2026/2027).

**Zadanie:** segmentacja semantyczna binarna rys i pęknięć na zdjęciach betonu i nawierzchni. Każdy piksel to rysa albo tło.

**Eksperyment:** 3 architektury × 2 konfiguracje = 6 treningów.

**Prezentacja:** [prezentacja/Segmentacja_rys_w_betonie.pdf](prezentacja/Segmentacja_rys_w_betonie.pdf)

## Zbiór danych

- **Źródło:** [Concrete Crack Conglomerate Dataset](https://data.lib.vt.edu/articles/dataset/Concrete_Crack_Conglomerate_Dataset/16625056), Virginia Tech, Bianchi E., Hebdon M. (2021), doi:10.7294/16625056.
- **Licencja:** CC0 1.0.
- **Artykuł autorów zbioru:** Bianchi E., Hebdon M. (2022), *Development of Extendable Open-Source Structural Inspection Datasets*, J. Comput. Civ. Eng. 36(6), 04022039, doi:10.1061/(ASCE)CP.1943-5487.0001045.
- **Skład:** zlepek 9 źródeł: Rissbilder, CRACK500, Volker, DeepCrack, GAPs, CrackTree200, CFD, Eugen Muller oraz zdjęcia betonu bez rys.
- **Wielkość:** 10 995 obrazów 448 × 448 px.
- **Podział:**
  - test: 1 096 obrazów, podział autorów zbioru;
  - trening i walidacja: losowy podział 80/20 reszty, seed 42, czyli 7 919 obrazów treningowych i 1 980 walidacyjnych (zapis w `wyniki/split.json`).
- **Niezbalansowanie:** rysa to średnio 3% pikseli.

## Plan eksperymentu

- **Architektury:** U-Net, FPN i DeepLabV3+ z [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch). Wszystkie mają enkoder ResNet34, więc różnią się tylko dekoderem.
- **Konfiguracja 1:** enkoder z wagami ImageNet.
- **Konfiguracja 2 (jedna zmiana):** enkoder z losową inicjalizacją, czyli trening od zera.
- **Wspólne warunki wszystkich treningów:**
  - wejście 256 × 256 px, 25 epok, batch 16;
  - AdamW, lr 3·10⁻⁴, weight decay 10⁻⁴, 1 epoka rozgrzewki, potem spadek kosinusowy;
  - strata BCE + Dice;
  - augmentacja: odbicia, obroty o 90°, jasność i kontrast ±20%;
  - normalizacja ImageNet, AMP;
  - wybór najlepszej epoki według IoU na walidacji;
  - próg binaryzacji dobierany na walidacji.

**Hipoteza (zapisana przed treningiem):** pretrening ImageNet da wyższe IoU i szybszą zbieżność we wszystkich architekturach. Największy zysk spodziewamy się przy DeepLabV3+, a najmniejszy przy U-Necie.

**Sprzęt:** NVIDIA GeForce RTX 3070 (8 GB). Sześć treningów zajęło ok. 4 h, wobec prognozy 4 h 28 min z pomiaru na 100 obrazach.

## Wyniki (zbiór testowy, próg z walidacji)

| Architektura | Konfiguracja | IoU | Dice/F1 | Precision | Recall | F1 tol. 2 px | Czas |
|---|---|---|---|---|---|---|---|
| U-Net | pretrening ImageNet | 0,590 | 0,742 | 0,717 | 0,769 | 0,905 | 49 min |
| **FPN** | **pretrening ImageNet** | **0,597** | **0,748** | **0,722** | **0,776** | **0,906** | **33 min** |
| DeepLabV3+ | pretrening ImageNet | 0,590 | 0,742 | 0,715 | 0,771 | 0,904 | 37 min |
| U-Net | od zera | 0,566 | 0,723 | 0,703 | 0,744 | 0,885 | 49 min |
| FPN | od zera | 0,564 | 0,721 | 0,701 | 0,743 | 0,886 | 33 min |
| DeepLabV3+ | od zera | 0,556 | 0,715 | 0,692 | 0,739 | 0,880 | 38 min |

**Wnioski w skrócie:**
- **Architektury:** różnice między nimi wynoszą najwyżej 0,009 IoU. Przy jednym seedzie nie wskazujemy zwycięzcy.
- **Pretrening:** daje od +0,024 do +0,034 IoU w każdej architekturze. Dodatkowo przyspiesza zbieżność: IoU walidacyjne 0,55 po 3–5 epokach zamiast 10–13. Prawie eliminuje też fałszywe alarmy: modele z pretreningiem uznają za uszkodzone 0–2 ze 143 obrazów testowych bez rys, a modele od zera 9–15.
- **Hipoteza:**
  - wyższe IoU i szybsza zbieżność: potwierdzone;
  - największy zysk przy DeepLabV3+: tylko częściowo, bo to remis z FPN;
  - najmniejszy zysk przy U-Necie: potwierdzony.
- **Najcieńsze rysy:** na rysach ~1 px (CrackTree200) U-Net ma IoU 0,43 wobec 0,23–0,24, ale to tylko 20 obrazów.

**Ograniczenia:**
- jeden seed na trening;
- wspólny lr dla treningu od zera;
- zmniejszenie obrazów do 256 px;
- lekkie pogrubienie masek przy skalowaniu;
- różna jakość adnotacji;
- brak skali mm/px.

Pełny raport jest w [`wyniki/raport/`](wyniki/raport/):
- [`results_summary.md`](wyniki/raport/results_summary.md): segmentacja, klasyfikacja obrazu i geometria rys;
- [`per_source_iou.md`](wyniki/raport/per_source_iou.md): wyniki osobno dla każdego źródła danych;
- wykresy: krzywe uczenia, progi, przykładowe predykcje i błędy, geometria.

## Uruchomienie

1. Pobierz zbiór i rozpakuj go obok skryptu jako folder `Conglomerate Concrete Crack Detection/`, z podfolderami `Train/` i `Test/` (w każdym `images/` i `masks/`).
2. Zainstaluj zależności z [`requirements.txt`](requirements.txt). PyTorch z CUDA instalujesz osobno, instrukcja jest w pliku.
3. Uruchom:

```bash
# pomiar czasu na 100 obrazach i prognoza dla całego planu
python crack_segmentation_experiments.py --benchmark

# 6 treningów, ewaluacja na teście i raport w wyniki/raport/
python crack_segmentation_experiments.py

# sam raport z gotowych wyników, bez trenowania
python crack_segmentation_experiments.py --report-only

# analiza według źródła danych (czyta wyniki/runs/*/test_per_image.csv, bez GPU)
python analiza_wg_zrodel.py
```

## Zawartość repozytorium

| Ścieżka | Co zawiera |
|---|---|
| `crack_segmentation_experiments.py` | cały eksperyment: dane, 6 treningów, ewaluacja, raport |
| `analiza_wg_zrodel.py` | analiza dodatkowa: IoU według źródła, fałszywe alarmy, podział z notatnika |
| `wyniki/config.json`, `benchmark.txt`, `split.json`, `log.txt` | parametry, prognoza czasu, podział danych, pełny log |
| `wyniki/runs/<model>__<konfiguracja>/` | metryki po epokach, wyniki końcowe i wyniki dla każdego obrazu testowego |
| `wyniki/raport/` | tabele i wykresy do prezentacji |
| `prezentacja/` | prezentacja wyników (PDF) |

Checkpointy modeli (`*.pth`) i cache obrazów nie są w repozytorium: zajmują kilka GB i da się je odtworzyć skryptem.
