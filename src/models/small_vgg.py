import torch.nn as nn


class SmallVGG(nn.Module):
    def __init__(self, width_mult: float = 1.0):
        super().__init__()

        c1 = max(8, int(32 * width_mult))
        c2 = max(8, int(64 * width_mult))
        fc = max(32, int(128 * width_mult))

        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28 -> 14

            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)   # 14 -> 7
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 7 * 7, fc),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(fc, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
