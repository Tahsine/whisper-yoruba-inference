# Whisper Yoruba — ASR Inference

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow)](https://huggingface.co/KalineZephyr/whisper-small-yoruba-finetuned)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)

Transcription automatique de la parole en **yoruba** (à, ẹ, ọ, ṣ, etc. préservés) avec
[Whisper Small](https://huggingface.co/openai/whisper-small) fine-tuné sur
Common Voice 25.0 + Google Fleurs.

Entraîné sur **Kaggle** (2 × NVIDIA Tesla T4, ~26 min).

## Quick start

```bash
pip install -r requirements.txt
python inference.py fichier_audio.mp3
```

Avec référence pour le WER :

```bash
python inference.py audio.mp3 --reference "Àwọn ọmọ ẹgbẹ́ ọhún ti kú tán."
```

## Interface web (Gradio)

```bash
python app.py
```

Ou directement en ligne sur **Hugging Face Spaces** :
[https://huggingface.co/spaces/KalineZephyr/whisper-yoruba-gradio-inference](https://huggingface.co/spaces/KalineZephyr/whisper-yoruba-gradio-inference)

## Résultats

| Métrique | Valeur |
|---|---|
| WER test (1 071 samples) | **73,67 %** |
| WER validation (975 samples) | **71,50 %** |
| Paramètres | 242M (Whisper Small) |
| Temps d'entraînement | ~26 min (2 × T4) |

> Le WER est calculé **sans normalisation** pour préserver les diacritiques yoruba.

## Modèle

- **Hub** : [KalineZephyr/whisper-small-yoruba-finetuned](https://huggingface.co/KalineZephyr/whisper-small-yoruba-finetuned)
- **Base** : [openai/whisper-small](https://huggingface.co/openai/whisper-small)
- **Données** : Common Voice 25.0 (yo) + Google Fleurs (yo_ng)

## Crédits

- Fine-tuning réalisé sur [Kaggle](https://kaggle.com) avec 2×Tesla T4
- Framework [Hugging Face Transformers](https://github.com/huggingface/transformers)
- Datasets : [Common Voice 25.0](https://commonvoice.mozilla.org/) (Mozilla) et [Google Fleurs](https://huggingface.co/datasets/google/fleurs)
