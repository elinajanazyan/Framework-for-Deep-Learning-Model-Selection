import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


class RepeatTo3Channels:
    """
    Picklable transform (Windows-safe) to convert 1-channel tensors to 3 channels.
    """
    def __call__(self, x):
        # x is a Tensor of shape [1, H, W]
        return x.repeat(3, 1, 1)


def get_mnist_loaders(batch_size=64, shuffle=True, num_workers=0, pin_memory=False):
    """
    Standard MNIST: grayscale 1x28x28.
    num_workers=0 avoids Windows multiprocessing issues.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_set = torchvision.datasets.MNIST(
        root="data", train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.MNIST(
        root="data", train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    return train_loader, test_loader


def get_mnist_rgb_loaders(batch_size=64, shuffle=True, img_size=64, num_workers=0, pin_memory=False):
    """
    MNIST converted to 3-channel and resized (for MobileNetV2).
    Output shape: 3 x img_size x img_size

    num_workers=0 avoids Windows multiprocessing issues.
    """
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        RepeatTo3Channels(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    train_set = torchvision.datasets.MNIST(
        root="data", train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.MNIST(
        root="data", train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    return train_loader, test_loader
