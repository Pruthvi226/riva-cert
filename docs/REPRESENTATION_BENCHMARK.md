# Frozen-representation benchmark

## Matched crop and image classification

The archived 2,048-dimensional ImageNet ResNet-50 features cover all four cohorts. The model audit retained the exact item order, reference labels, evaluation roles and group assignments when swapping MIDOG features. The MIDOG training archive passed the publisher MD5 check and DINOv2-Small encoded all 11,935 matching development crops on an RTX 3050 6 GB Laptop GPU in 43.80 seconds, including encoder initialization, decoding and feature writing. DINOv2 used direct bilinear resize to 112 pixels and its 384-dimensional CLS output. This comparison includes each encoder's preprocessing. The original frozen ResNet-50 cost was incurred during archive preparation. [DINOv2 checkpoint](https://huggingface.co/facebook/dinov2-small/tree/8c0210022ead0e9012784aecff426ff6613bf835) · [MIDOG archive](https://zenodo.org/records/16044804) · [TorchVision checkpoint documentation](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html)

| Full reference supervision, regularized logistic | Legacy 32 BA | PCA128 BA | Native BA | Native width |
|---|---:|---:|---:|---:|
| CAMELYON17, ResNet-50 | .809 | .889 | .913 | 2,048 |
| MIDOG, ResNet-50 | .499 | .478 | .489 | 2,048 |
| MIDOG, DINOv2 | .458 | .514 | .411 | 384 |
| CIFAR-10N, ResNet-50 | .912 | .983 | .984 | 2,048 |
| OfficeHome, ResNet-50 | .597 | .894 | .897 | 2,048 |

The reduction comparison directly tests loss of task-relevant features. PCA128 recovered much of the useful discrimination in CAMELYON17, CIFAR-10N and OfficeHome. MIDOG sensitivity to encoder, projection and threshold persisted under full reference supervision. [Complete head-by-width results](evidence/predictive_headroom/oracle_models.csv)

## Matched CAMELYON17 slide bags

The two archived Owkin encoders share a verified tile manifest and use eight sampled tiles per slide. The slide diagnostic evaluated 44 slides from 40 patients in development centers 0, 3 and 4, with the same five patient-grouped folds for both encoders. It used one archived tile seed, 42. Micro- and macrometastasis were positive. Negative slides and slides with isolated tumor cells formed the other class. Native mean pooling, mean pooling after training-fold PCA16, and a regularized single-query attention head evaluated the same bags at threshold 0.5. This is a separate weakly supervised slide task. Some archived slide pixels came from byte ranges and some from locally verified whole-slide files. [Owkin-licensed aggregate metrics and provenance](evidence/predictive_headroom/slides_owkin_noncommercial.json) · [Attention MIL precedent](https://proceedings.mlr.press/v80/ilse18a.html)

These caches let the study test aggregation at matched patient assignments. They do not supply the same patch images as the WILDS crop task. The slide diagnostic produced weak worst-domain discrimination for both encoders and supplied no evidence of a usable slide-level advantage from attention in this sample.

## Access and pretraining overlap

| Representation | Status and overlap |
|---|---|
| ResNet-50 | Frozen ImageNet checkpoint, TorchVision BSD-3-Clause implementation. The study has no image-level deduplication against pretraining, including for the natural-image cohorts. [TorchVision source licence](https://github.com/pytorch/vision/blob/main/LICENSE) |
| DINOv2-Small | Apache-2.0. The model card describes the curated LVD-142M training set. The available metadata does not support item-level exclusion of development crops or their source images. [Model card](https://huggingface.co/facebook/dinov2-small) · [Training data description](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) |
| Phikon and Phikon-v2 | Existing noncommercial research slide caches. The releases describe TCGA for Phikon and PANCAN-XL for Phikon-v2, including TCGA, CPTAC and GTEx. Published descriptions support a corpus-level check only. Aggregate Owkin-derived numeric results carry their corresponding Owkin terms. [Phikon terms](https://github.com/owkin/HistoSSLscaling/blob/main/LICENSE.txt) · [Phikon-v2 terms](https://huggingface.co/owkin/phikon-v2/blob/2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd/LICENSE.pdf) |
| UNI and CONCH | Gated research weights require the applicable access terms and institutional authorization. No qualifying access was recorded for this cycle. Their results are unmeasured. [UNI](https://huggingface.co/MahmoodLab/UNI) · [CONCH](https://huggingface.co/MahmoodLab/CONCH) |

MIDOG's published training inventory contains crops from previously released pathology datasets, including overlap with AMi-Br. Same-item matching was verified within the experiment. Independence from all proprietary pretraining corpora is unknown. MIDOG labels here are the archived panel reference and the replay uses recorded reader responses. CAMELYON17 uses official development truth and simulated responses in the acquisition experiment. [MIDOG dataset provenance](https://midog2025.deepmicroscopy.org/datasets/)

To reproduce the new features, place the pinned DINOv2 configuration and safetensors locally. The extractor verifies the public MIDOG image archive MD5 and frozen item inventory. Use a Torch and Transformers environment with Pillow. The slide diagnostic expects the existing checked research caches and access under the applicable Owkin terms.

```powershell
python scripts/extract_headroom_midog.py runs/predictive_headroom/assets/midog-verified.zip runs/predictive_headroom/assets/dino runs/predictive_headroom/midog-dino.npz
python scripts/benchmark_headroom_slides.py <legacy-research-root> runs/predictive_headroom/slides.json
```
