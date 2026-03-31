import torch

from mapanything.train.losses import MultiLoss


class GenerativeDenseAuxLoss(MultiLoss):
    """
    Reads the auxiliary flow-matching scalar emitted by the generative dense head.
    """

    def __init__(self, aux_key: str = "_generative_dense_fm_loss"):
        super().__init__()
        self.aux_key = aux_key

    def get_name(self):
        return f"GenerativeDenseAuxLoss(aux_key='{self.aux_key}')"

    def compute_loss(self, batch, preds, **kw):
        if not preds or self.aux_key not in preds[0]:
            device = batch[0]["img"].device
            zero = torch.zeros((), device=device)
            return zero, {self.aux_key: 0.0}

        loss = preds[0][self.aux_key]
        return loss, {self.aux_key: float(loss)}
