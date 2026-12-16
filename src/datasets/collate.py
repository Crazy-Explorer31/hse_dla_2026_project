import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(dataset_items: list[dict]):
    """
    Собирает список словарей из LJSpeechDataset в единый словарь батча
    с паддингом по времени и длине текста.
    """
    result_batch = {}

    # 1. Спектрограммы: из (freq, time) -> (time, freq) для pad_sequence -> обратно в (batch, freq, time)
    specs = [item["spectrogram"].transpose(0, 1) for item in dataset_items]
    result_batch["spectrogram_length"] = torch.tensor(
        [s.shape[0] for s in specs], dtype=torch.long
    )
    result_batch["spectrogram"] = pad_sequence(specs, batch_first=True).transpose(1, 2)

    # 2. Закодированный текст: item["text_encoded"] имеет форму (1, len)
    texts_encoded = [item["text_encoded"].squeeze(0).long() for item in dataset_items]
    result_batch["text_encoded_length"] = torch.tensor(
        [t.shape[0] for t in texts_encoded], dtype=torch.long
    )
    result_batch["text_encoded"] = pad_sequence(
        texts_encoded, batch_first=True, padding_value=0
    )

    # 3. Метаданные и аудио для метрик и логирования
    result_batch["text"] = [item["text"] for item in dataset_items]
    result_batch["audio"] = [item["audio"] for item in dataset_items]
    result_batch["audio_path"] = [item["audio_path"] for item in dataset_items]

    return result_batch
