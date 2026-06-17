import argparse
import warnings

import soundfile as sf
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

warnings.filterwarnings("ignore")

MODEL_ID = "KalineZephyr/whisper-small-yoruba-finetuned"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def transcribe(audio_path: str, language: str = "yoruba", task: str = "transcribe") -> str:
    try:
        audio, sr = sf.read(audio_path)
    except Exception as e:
        raise RuntimeError(f"Impossible de lire {audio_path} : {e}")

    if sr != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

    input_features = processor(
        audio, sampling_rate=16000, return_tensors="pt"
    ).input_features.to(DEVICE)

    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=language, task=task
    )

    with torch.no_grad():
        predicted_ids = model.generate(
            input_features,
            forced_decoder_ids=forced_decoder_ids,
        )

    transcription = processor.batch_decode(
        predicted_ids, skip_special_tokens=True
    )[0].strip()

    return transcription


def main():
    parser = argparse.ArgumentParser(
        description="Transcrire un fichier audio en yoruba avec Whisper fine-tuné"
    )
    parser.add_argument("audio", help="Chemin vers le fichier audio (.mp3, .wav, ...)")
    parser.add_argument("--reference", "-r", help="Texte de référence pour calculer le WER")
    parser.add_argument("--language", default="yoruba", help="Langue (défaut: yoruba)")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"], help="Tâche (défaut: transcribe)")
    args = parser.parse_args()

    print(f"Transcription en cours : {args.audio}")
    print(f"  Modèle : {MODEL_ID}")
    print(f"  Device : {DEVICE}")
    print()

    transcription = transcribe(args.audio, language=args.language, task=args.task)

    print("═" * 60)
    print(f"  {transcription}")
    print("═" * 60)

    if args.reference:
        from jiwer import wer as compute_wer
        w = compute_wer(args.reference, transcription)
        print(f"\n  WER : {w * 100:.2f} %")
        print(f"  Ref : {args.reference}")


if __name__ == "__main__":
    print("Chargement du modèle...")
    processor = WhisperProcessor.from_pretrained(MODEL_ID)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).to(DEVICE)
    model.eval()
    print(f"  Modèle chargé sur {DEVICE}")
    print()
    main()
