import torch.nn as nn
from torchvision.models import mobilenet_v2


class MobileNetV2Wrapper(nn.Module):
    def __init__(self, width_mult: float = 1.0):
        super().__init__()

        self.model = mobilenet_v2(weights=None, width_mult=width_mult)

        # classifier is Sequential([Dropout, Linear])
        self.model.classifier[1] = nn.Linear(self.model.last_channel, 10)

    def forward(self, x):
        return self.model(x)
