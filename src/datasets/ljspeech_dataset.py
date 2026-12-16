import os

import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset


def _sf_load(filepath, *args, **kwargs):
    data, sr = sf.read(filepath, dtype="float32")
    waveform = torch.from_numpy(data)
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    else:
        waveform = waveform.transpose(0, 1)
    return waveform, sr


torchaudio.load = _sf_load


from src.text_encoder import CTCTextEncoder


class LJSpeechDataset(Dataset):
    def __init__(self, root: str, part: str = "train", text_encoder=None, **kwargs):
        os.makedirs(root, exist_ok=True)
        full_dataset = torchaudio.datasets.LJSPEECH(root=root, download=True)

        split_idx = len(full_dataset) - 500
        if part == "train":
            self.indices = range(split_idx)
        else:
            self.indices = range(split_idx, len(full_dataset))

        self.dataset = full_dataset
        self.text_encoder = (
            text_encoder if text_encoder is not None else CTCTextEncoder()
        )
        self.spec_transform = torchaudio.transforms.Spectrogram(
            n_fft=512, win_length=441, hop_length=220, power=2.0
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        waveform, sr, _, norm_transcript = self.dataset[real_idx]

        # Лог-спектрограмма (freq, time)
        spec = torch.log1p(self.spec_transform(waveform)).squeeze(0)
        clean_text = self.text_encoder.normalize_text(norm_transcript)
        text_encoded = self.text_encoder.encode(clean_text)

        return {
            "audio": waveform,
            "spectrogram": spec,
            "text": clean_text,
            "text_encoded": text_encoded,
            "audio_path": f"ljspeech_{real_idx}",
        }
