import librosa
import soundfile as sf
import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

# Initialize the processor and model from Hugging Face's Transformers library
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")


def load_audio(file_path, target_sr=16000):
    # Load an audio file and resample to 16kHz if necessary.
    audio, sr = librosa.load(file_path, sr=None)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return audio


def transcribe(audio):
    # Transcribe audio to text using the pre-trained model.
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)

    with torch.no_grad():
        logits = model(inputs.input_values).logits

    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(predicted_ids)
    return transcription


def add_perturbation(audio, epsilon=1e-6):
    # Add a small random perturbation to the audio.
    perturbation = epsilon * np.random.randn(*audio.shape)
    perturbed_audio = np.clip(audio + perturbation, -1, 1)
    return perturbed_audio


def adversarial_attack(file_path, epsilon=1e-6, max_iterations=100):
    original_audio = load_audio(file_path)
    adversarial_audio = np.copy(original_audio)
    original_transcription = transcribe(original_audio)

    print(f"Original transcription: {original_transcription}")

    for i in range(max_iterations):
        adversarial_audio = add_perturbation(adversarial_audio, epsilon)
        adversarial_transcription = transcribe(adversarial_audio)

        if adversarial_transcription != original_transcription:
            print(f"Adversarial transcription: {adversarial_transcription}")
            print(f"Attack successful at iteration {i + 1}")
            sf.write('adversarial_audio.wav', adversarial_audio, 16000)
            break

    return adversarial_audio


adversarial_audio = adversarial_attack('their_brown.wav', epsilon=0.01)

