# Wyniki eksperymentów - segmentacja rys

Enkoder: resnet34, 256px, 25 epok, batch 16, AdamW lr=0.0003, wd=0.0001, seed 42, strata BCE+Dice.

## Segmentacja - zbiór testowy (próg dobrany na walidacji)

| Architektura | Konfiguracja | Próg | IoU | Dice/F1 | Precision | Recall | mIoU | F1 tol 2px | Epoka | Czas |
|---|---|---|---|---|---|---|---|---|---|---|
| U-Net | pretrening ImageNet | 0.45 | 0.5896 | 0.7418 | 0.7166 | 0.7689 | 0.7864 | 0.9051 | 24 | 49min 37s |
| FPN | pretrening ImageNet | 0.50 | 0.5973 | 0.7479 | 0.7220 | 0.7757 | 0.7904 | 0.9063 | 24 | 32min 53s |
| DeepLabV3+ | pretrening ImageNet | 0.50 | 0.5900 | 0.7422 | 0.7152 | 0.7713 | 0.7866 | 0.9037 | 24 | 37min 19s |
| U-Net | od zera | 0.45 | 0.5659 | 0.7228 | 0.7029 | 0.7438 | 0.7740 | 0.8855 | 24 | 49min 23s |
| FPN | od zera | 0.50 | 0.5639 | 0.7212 | 0.7007 | 0.7429 | 0.7729 | 0.8864 | 24 | 33min 03s |
| DeepLabV3+ | od zera | 0.50 | 0.5565 | 0.7150 | 0.6923 | 0.7393 | 0.7690 | 0.8805 | 24 | 37min 52s |

## Segmentacja - zbiór testowy (stały próg 0.5)

| Architektura | Konfiguracja | IoU | Dice/F1 | Precision | Recall | F1 tol 2px |
|---|---|---|---|---|---|---|
| U-Net | pretrening ImageNet | 0.5893 | 0.7416 | 0.7214 | 0.7629 | 0.9048 |
| FPN | pretrening ImageNet | 0.5973 | 0.7479 | 0.7220 | 0.7757 | 0.9063 |
| DeepLabV3+ | pretrening ImageNet | 0.5900 | 0.7422 | 0.7152 | 0.7713 | 0.9037 |
| U-Net | od zera | 0.5656 | 0.7225 | 0.7081 | 0.7375 | 0.8850 |
| FPN | od zera | 0.5639 | 0.7212 | 0.7007 | 0.7429 | 0.8864 |
| DeepLabV3+ | od zera | 0.5565 | 0.7150 | 0.6923 | 0.7393 | 0.8805 |

## Klasyfikacja obrazu (rysa / brak) wyprowadzona z segmentacji

| Architektura | Konfiguracja | Min. pole [px] | Accuracy | Precision | Recall | F1 | ROC AUC | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| U-Net | pretrening ImageNet | 25 | 0.9918 | 0.9979 | 0.9927 | 0.9953 | 0.9996 | 946 | 2 | 7 | 141 |
| FPN | pretrening ImageNet | 0 | 0.9954 | 1.0000 | 0.9948 | 0.9974 | 1.0000 | 948 | 0 | 5 | 143 |
| DeepLabV3+ | pretrening ImageNet | 0 | 0.9936 | 1.0000 | 0.9927 | 0.9963 | 0.9997 | 946 | 0 | 7 | 143 |
| U-Net | od zera | 25 | 0.9717 | 0.9842 | 0.9832 | 0.9837 | 0.9840 | 937 | 15 | 16 | 128 |
| FPN | od zera | 0 | 0.9808 | 0.9905 | 0.9874 | 0.9890 | 0.9964 | 941 | 9 | 12 | 134 |
| DeepLabV3+ | od zera | 0 | 0.9754 | 0.9843 | 0.9874 | 0.9859 | 0.9949 | 941 | 15 | 12 | 128 |

## Geometria rys (obrazy z rysą w GT, piksele przy 256px)

Bias = średnio (predykcja − GT); dodatni = model zawyża. Szerokość ±1 px (dyskretyzacja).

| Architektura | Konfiguracja | Długość GT | Długość MAE | Długość bias | Szer. GT | Szer. MAE | Szer. bias | Szer. r | Maks. szer. MAE |
|---|---|---|---|---|---|---|---|---|---|
| U-Net | pretrening ImageNet | 404.4 | 73.4 | -58.2 | 5.55 | 1.81 | +1.13 | 0.9147 | 2.78 |
| FPN | pretrening ImageNet | 404.4 | 78.5 | -66.4 | 5.55 | 1.77 | +1.21 | 0.9173 | 2.74 |
| DeepLabV3+ | pretrening ImageNet | 404.4 | 82.7 | -68.5 | 5.55 | 1.78 | +1.18 | 0.9166 | 2.83 |
| U-Net | od zera | 404.4 | 88.9 | -73.8 | 5.55 | 1.93 | +0.99 | 0.8943 | 2.97 |
| FPN | od zera | 404.4 | 97.6 | -86.0 | 5.55 | 2.01 | +1.23 | 0.8948 | 3.01 |
| DeepLabV3+ | od zera | 404.4 | 99.0 | -84.0 | 5.55 | 2.00 | +1.10 | 0.8937 | 3.05 |
