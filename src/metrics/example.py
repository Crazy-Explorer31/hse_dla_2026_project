import re

import torch
from jiwer import cer, wer
from torch import Tensor

from src.metrics.base_metric import BaseMetric
from text_encoder.ctc_text_encoder import CTCTextEncoder


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z' ]", "", text.lower()).strip()


class ArgmaxCERMetric(BaseMetric):
    def __init__(self, text_encoder=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.text_encoder = (
            text_encoder if text_encoder is not None else CTCTextEncoder()
        )

    def __call__(
        self, log_probs: Tensor, log_probs_length: Tensor, text: list[str], **kwargs
    ) -> float:
        predictions = torch.argmax(log_probs.cpu(), dim=-1).numpy()
        lengths = log_probs_length.detach().cpu().numpy()

        refs, hyps = [], []
        for pred_seq, length, target_text in zip(predictions, lengths, text):
            clean_ref = normalize_text(target_text)
            if not clean_ref:
                continue
            pred_text = self.text_encoder.ctc_decode(pred_seq[:length]).strip()
            refs.append(clean_ref)
            hyps.append(pred_text)

        return cer(refs, hyps) if refs else 0.0


class ArgmaxWERMetric(BaseMetric):
    def __init__(self, text_encoder=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.text_encoder = (
            text_encoder if text_encoder is not None else CTCTextEncoder()
        )

    def __call__(
        self, log_probs: Tensor, log_probs_length: Tensor, text: list[str], **kwargs
    ) -> float:
        predictions = torch.argmax(log_probs.cpu(), dim=-1).numpy()
        lengths = log_probs_length.detach().cpu().numpy()

        refs, hyps = [], []
        for pred_seq, length, target_text in zip(predictions, lengths, text):
            clean_ref = normalize_text(target_text)
            if not clean_ref:
                continue
            pred_text = self.text_encoder.ctc_decode(pred_seq[:length]).strip()
            refs.append(clean_ref)
            hyps.append(pred_text)

        return wer(refs, hyps) if refs else 0.0
