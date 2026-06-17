import warnings

import gradio as gr
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

warnings.filterwarnings("ignore")

MODEL_ID = "KalineZephyr/whisper-small-yoruba-finetuned"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Chargement du modèle...")
processor = WhisperProcessor.from_pretrained(MODEL_ID)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).to(DEVICE)
model.eval()
print(f"Prêt sur {DEVICE}")


def transcribe(audio_path):
    if audio_path is None:
        return ""

    import soundfile as sf
    import librosa

    audio, sr = sf.read(audio_path)
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

    input_features = processor(
        audio, sampling_rate=16000, return_tensors="pt"
    ).input_features.to(DEVICE)

    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="yoruba", task="transcribe"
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


demo = gr.Interface(
    fn=transcribe,
    inputs=gr.Audio(type="filepath", label="Fichier audio (MP3, WAV)"),
    outputs=gr.Textbox(label="Transcription", lines=4),
    title="Whisper — Yoruba ASR",
    description=(
        "Transcription de la parole en yoruba avec un modèle fine-tuné sur "
        "Common Voice 25.0 + Google Fleurs. Les diacritiques sont préservées."
    ),
    article=(
        "[Modèle sur Hugging Face](https://huggingface.co/KalineZephyr/whisper-small-yoruba-finetuned) | "
        "Fine-tuné sur Kaggle (2×Tesla T4)"
    ),
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch()
