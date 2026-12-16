from torch import nn


class CTCLossWrapper(nn.CTCLoss):
    def __init__(self, blank: int = 0, zero_infinity: bool = True):
        super().__init__(blank=blank, zero_infinity=zero_infinity)

    def forward(
        self, log_probs, log_probs_length, text_encoded, text_encoded_length, **batch
    ) -> dict:
        # log_probs: (batch, time, num_classes) -> (time, batch, num_classes)
        loss = super().forward(
            log_probs=log_probs.transpose(0, 1),
            targets=text_encoded,
            input_lengths=log_probs_length,
            target_lengths=text_encoded_length,
        )
        return {"loss": loss}
