import argparse

import soundfile as sf
import torch

from src.datasets import LJSpeechDataset
from src.model import DeepSpeech2Model
from src.text_encoder import CTCTextEncoder

parser = argparse.ArgumentParser()
parser.add_argument(
    "sample_index",
    type=int,
    help="Номер записи из датасета",
    default=0,
    nargs="?",
)
args = parser.parse_args()


device = "cuda" if torch.cuda.is_available() else "cpu"
encoder = CTCTextEncoder()
ds = LJSpeechDataset(root="./data", part="test", text_encoder=encoder)

model = DeepSpeech2Model(
    input_dim=257,
    num_classes=len(encoder),
    rnn_type="gru",
    num_rnn_layers=3,
    rnn_hidden_dim=512,
    bidirectional=True,
).to(device)

ckpt = torch.load(
    "saved/testing/model_best.pth", map_location=device, weights_only=False
)
model.load_state_dict(ckpt["state_dict"])
model.eval()

sample = ds[args.sample_index]

# Сохраняем аудио в test.wav (в LJSpeech частота дискретизации всегда 22050 Гц)
output_audio_path = "test.wav"
waveform_np = sample["audio"].squeeze(0).cpu().numpy()
sf.write(output_audio_path, waveform_np, samplerate=22050)

spec = sample["spectrogram"].unsqueeze(0).to(device)
spec_len = torch.tensor([spec.shape[2]], device=device)

with torch.no_grad():
    out = model(spectrogram=spec, spectrogram_length=spec_len)
    pred_inds = out["log_probs"][0].argmax(-1)

print("Источник:    ", sample["audio_path"])
print("Сохранено в: ", output_audio_path)
print("Эталон:      ", sample["text"])
print("Предсказание:", encoder.ctc_decode(pred_inds))
