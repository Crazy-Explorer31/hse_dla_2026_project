import re
from string import ascii_lowercase

import torch


class CTCTextEncoder:
    EMPTY_TOK = "<blank>"

    def __init__(self, alphabet=None, **kwargs):
        """
        Args:
            alphabet (list): список символов без служебного <blank>.
                По умолчанию: пробел, апостроф и строчные латинские буквы a-z.
        """
        if alphabet is None:
            alphabet = [" ", "'"] + list(ascii_lowercase)

        self.alphabet = alphabet
        # Индекс 0 строго зарезервирован под <blank>, как в вашем CHARS
        self.vocab = [self.EMPTY_TOK] + list(self.alphabet)

        self.ind2char = dict(enumerate(self.vocab))
        self.char2ind = {v: k for k, v in self.ind2char.items()}

    def __len__(self):
        return len(self.vocab)

    def __getitem__(self, item: int):
        assert isinstance(item, int)
        return self.ind2char[item]

    def encode(self, text: str) -> torch.Tensor:
        text = self.normalize_text(text)
        try:
            return torch.Tensor([self.char2ind[char] for char in text]).unsqueeze(0)
        except KeyError:
            unknown_chars = set([char for char in text if char not in self.char2ind])
            raise Exception(
                f"Can't encode text '{text}'. Unknown chars: '{' '.join(unknown_chars)}'"
            )

    def decode(self, inds) -> str:
        """
        Обычное декодирование без схлопывания дубликатов (используется для эталонного текста).
        """
        return "".join(
            [self.ind2char[int(ind)] for ind in inds if int(ind) != 0]
        ).strip()

    def ctc_decode(self, inds) -> str:
        """
        Жадный CTC-декодер: повторяет логику вашей функции greedy_decode
        (убирает подряд идущие дубликаты и токен <blank> с индексом 0).
        """
        if isinstance(inds, torch.Tensor):
            inds = inds.tolist()

        chars = []
        prev = None
        for idx in inds:
            idx = int(idx)
            if idx != 0 and idx != prev:
                chars.append(self.ind2char[idx])
            prev = idx
        return "".join(chars)

    @staticmethod
    def normalize_text(text: str) -> str:
        """
        Очистка текста, идентичная той, что использовалась в вашем lj_collate_fn.
        """
        return re.sub(r"[^a-z' ]", "", text.lower())
