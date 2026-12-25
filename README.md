# Projet de recherche : Segmentation de polypes colorectaux (U-Net vs ResNet34-UNet++)

Étude comparative de **U-Net** (entraîné *from scratch*) et **ResNet34-UNet++** (encodeur pré-entraîné sur ImageNet) pour la segmentation binaire de polypes (polype = 1, fond = 0) sur des images de coloscopie.

> **Avertissement :** Modèle à but éducatif et de recherche uniquement. Non validé cliniquement, il ne doit pas être utilisé pour diagnostiquer ou dépister des patients.

---

## Aperçu de la démo
![Capture d'écran de la démo de segmentation de polypes](demo.png)
*Interface interactive Gradio hébergée sur Hugging Face Spaces : comparaison entre l'image de coloscopie originale, la prédiction superposée et les métriques (Dice / IoU).*

## Liens du projet

* **Démo interactive (Hugging Face Space) :** [layeda/polyp-segmentation](https://huggingface.co/spaces/layeda/polyp-segmentation)
* **Modèle pré-entraîné (Hugging Face Hub) :** [layeda/resunetpp-polyp](https://huggingface.co/layeda/resunetpp-polyp)
* **Notebook d'entraînement (Kaggle) :** [unet-vs-resunetpp-image-segmentation](https://www.kaggle.com/code/abdoulayeda/unet-vs-resunetpp-image-segmentation)
* **Description des données :** [data/README.md](https://www.google.com/search?q=data/README.md)

---

## Résultats (Kvasir-SEG)

Score **Test Dice** évalué sur 150 images de test du jeu de données Kvasir-SEG :

| Données d'entraînement | ResNet34-UNet++ (ImageNet) | U-Net (*from scratch*) |
| --- | --- | --- |
| **70 images (10 %)** | **0.807** | 0.614 |
| **350 images (50 %)** | **0.866** | 0.768 |
| **700 images (100 %)** | **0.856** *(modèle publié)* | 0.817 |

*Note : Les deux modèles différant à la fois par leur architecture et par le pré-entraînement de l'encodeur, l'écart de performance ne peut pas être attribué uniquement à l'architecture.*

---

## Utilisation rapide

```python
import segmentation_models_pytorch as smp
import torch
from huggingface_hub import hf_hub_download

path = hf_hub_download("layeda/resunetpp-polyp", "resunetpp.pth")
model = smp.UnetPlusPlus(
    encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1
)
model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
model.eval()

```

* **Prétraitement :** Image RGB redimensionnée en `128 × 128`, mise à l'échelle `[0, 1]`, puis normalisée avec la moyenne et l'écart-type d'ImageNet.
* **Post-traitement :** Appliquer une fonction sigmoïde sur la sortie.

---

## Entraînement & Limites

* **Données :** Kvasir-SEG (1 000 images : 700 train, 150 validation, 150 test). CVC-ClinicDB est également prévu pour la comparaison.
* **Hyperparamètres :** Batch size 32, optimiseur AdamW (`lr=1e-4`, `weight_decay=1e-4`), loss BCE + Dice (poids BCE = 0.5), seed 42.
* **Early stopping :** Patience de 20 époques (`min_delta=0.001`, max 120 époques). Le modèle publié s'est arrêté à l'époque 51.
* **Augmentations :** Retournements horizontal/vertical, rotation jusqu'à 20°, variations de luminosité, contraste et saturation.
* **Limites connues :** Résultats issus d'une seule *seed* aléatoire ; pas de test inter-datasets effectué pour ce modèle (performance inconnue sur d'autres hôpitaux/appareils) ; résolution réduite à `128 px` pouvant masquer les petits polypes et les contours fins.

---

## Documentation & Articles de référence

* [Segmentation Models PyTorch (SMP)](https://smp.readthedocs.io/en/latest/install.html) & [Tutoriels PyTorch](https://docs.pytorch.org/tutorials/)
* [U-Net (arXiv:1505.04597)](https://arxiv.org/pdf/1505.04597) & [ResUNet++ (arXiv:1911.07067)](https://arxiv.org/pdf/1911.07067)

## Licence & Citation

Le jeu de données **Kvasir-SEG** est strictement réservé à la **recherche et à l'enseignement** (usage commercial interdit sans autorisation écrite).

```bibtex
@inproceedings{jha2020kvasirseg,
  title     = {Kvasir-SEG: A Segmented Polyp Dataset},
  author    = {Jha, Debesh and Smedsrud, Pia H. and Riegler, Michael A. and
               Halvorsen, P{\aa}l and de Lange, Thomas and Johansen, Dag and
               Johansen, H{\aa}vard D.},
  booktitle = {International Conference on Multimedia Modeling},
  year      = {2020}
}

```