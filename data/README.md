# Datasets : segmentation de polypes colorectaux

Ce projet compare des variantes de U-Net pour la segmentation binaire de polypes
(polype = 1, fond = 0) sur des images de coloscopie. Deux datasets publics sont utilisés.

| Dataset | Lien officiel |
|---|---|
| **Kvasir-SEG** | https://datasets.simula.no/kvasir-seg/ 
| **CVC-ClinicDB** | https://polyp.grand-challenge.org/CVCClinicDB/ 



## 1. Kvasir-SEG

### Description
Dataset de 1 000 images de polypes gastro-intestinaux avec leur masque de segmentation,
annotés manuellement et vérifiés par un gastro-entérologue expérimenté.
Les images sont extraites du dataset Kvasir v2 (hôpital Vestre Viken, Norvège).

### Contenu
- 1 000 images couleur (RGB) et 1 000 masques.
- Résolution variable : de 332×487 à 1920×1072 pixels.
- Images et masques sont dans deux dossiers distincts, avec le **même nom de fichier**.
- Les masques sont à l'origine en 1 bit (blanc = polype, noir = fond).


## 2. CVC-ClinicDB

### Description
Base d'images extraites de vidéos de coloscopie contenant des polypes, avec un masque
de vérité terrain pour chaque image. C'est la base officielle d'**entraînement** du défi
MICCAI 2015 « Automatic Polyp Detection in Colonoscopy Videos ».

### Contenu
- 612 images extraites de séquences vidéo (voir la page du challenge pour le détail).
- Deux dossiers :
  - images originales : `original/<numéro_de_frame>`
  - masques des polypes : `ground truth/<numéro_de_frame>`

## 3. Licence

Recherche et enseignement uniquement. Pas d'usage commercial sans autorisation.

## 4. Citations

- Jha D. et al., *Kvasir-SEG: A Segmented Polyp Dataset*, International Conference on Multimedia Modeling, 2020.
- Bernal J. et al., *WM-DOVA maps for accurate polyp highlighting in colonoscopy*, Computerized Medical Imaging and Graphics, 43, 99-111, 2015.