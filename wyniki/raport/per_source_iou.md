# Wyniki według źródła danych (zbiór testowy)

IoU klasy rysa liczone po pikselach, tylko na obrazach z rysą, przy progu dobranym na walidacji.
Szerokość = mediana średniej szerokości rysy w prawdziwej masce, w pikselach przy 256 px.
Źródła z gwiazdką mają mniej niż 30 obrazów z rysą: wynik to sygnał, nie dowód.

| Źródło | Obrazy z rysą | Szerokość [px] | U-Net (pretr.) | FPN (pretr.) | DeepLabV3+ (pretr.) | U-Net (od zera) | FPN (od zera) | DeepLabV3+ (od zera) |
|---|---|---|---|---|---|---|---|---|
| CrackTree200 * | 20 | 1.0 | 0.429 | 0.231 | 0.242 | 0.374 | 0.255 | 0.252 |
| Rissbilder | 380 | 1.7 | 0.434 | 0.456 | 0.436 | 0.401 | 0.389 | 0.383 |
| CFD * | 11 | 2.0 | 0.601 | 0.554 | 0.549 | 0.557 | 0.532 | 0.517 |
| GAPs | 50 | 2.4 | 0.445 | 0.422 | 0.426 | 0.381 | 0.385 | 0.335 |
| Volker | 99 | 3.4 | 0.532 | 0.592 | 0.564 | 0.509 | 0.519 | 0.513 |
| DeepCrack | 52 | 3.5 | 0.710 | 0.693 | 0.675 | 0.695 | 0.665 | 0.663 |
| Eugen Muller * | 5 | 5.5 | 0.416 | 0.521 | 0.438 | 0.386 | 0.354 | 0.347 |
| CRACK500 | 336 | 9.9 | 0.647 | 0.649 | 0.649 | 0.629 | 0.632 | 0.624 |
| **cały test** | 953 | | 0.5896 | 0.5973 | 0.5900 | 0.5659 | 0.5639 | 0.5565 |

## Obrazy bez rys: ile dostało choć jeden piksel rysy

| Źródło | Obrazy bez rys | U-Net (pretr.) | FPN (pretr.) | DeepLabV3+ (pretr.) | U-Net (od zera) | FPN (od zera) | DeepLabV3+ (od zera) |
|---|---|---|---|---|---|---|---|
| Rissbilder | 2 | 0 | 0 | 0 | 0 | 1 | 0 |
| beton bez rys | 141 | 2 | 0 | 0 | 18 | 8 | 15 |

Tabela klasyfikacji w results_summary.md liczy obraz jako uszkodzony dopiero powyżej minimalnego pola dobranego na walidacji, więc jej liczby FP mogą być niższe.

## Podział z notatnika z zajęć (pierwsze 20% posortowanych nazw)

Z 9899 obrazów treningowych walidacja dostałaby 1979, wyłącznie z 2 z 9 źródeł:

| Źródło | W walidacji | W całej części treningowej |
|---|---|---|
| Rissbilder | 0 | 3440 |
| CRACK500 | 1872 | 3027 |
| beton bez rys | 0 | 1270 |
| Volker | 0 | 891 |
| DeepCrack | 0 | 469 |
| GAPs | 0 | 459 |
| CrackTree200 | 0 | 186 |
| CFD | 107 | 107 |
| Eugen Muller | 0 | 50 |

Dlatego skrypt główny używa losowego podziału 80/20 z seedem 42 (split.json).

![IoU według źródła](per_source_iou.png)
