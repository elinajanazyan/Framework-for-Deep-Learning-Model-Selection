import os
import csv
import random
import numpy as np
import torch

from src.dataset import get_mnist_loaders, get_mnist_rgb_loaders
from src.models.small_vgg import SmallVGG
from src.models.mobilenet import MobileNetV2Wrapper
from src.models.utils import count_trainable_parameters
from src.train import train
from src.evaluate import evaluate


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_metrics_to_csv(row, filename="experiments/metrics.csv"):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    file_exists = os.path.exists(filename)

    fieldnames = [
        "model_name", "variant", "rgb", "img_size",
        "params", "epochs",
        "train_time_total_s", "train_time_per_epoch_s",
        "test_acc", "test_infer_s",
        "device", "seed"
    ]

    with open(filename, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print(f"Saved: {row['model_name']} | {row['variant']} -> {filename}")


def run_experiment(model_name, model, rgb, epochs, device, seed=42, img_size=64, batch_size=64):
    set_seed(seed)

    pin_memory = False

    if rgb:
        train_loader, test_loader = get_mnist_rgb_loaders(
            batch_size=batch_size, img_size=img_size, pin_memory=pin_memory
        )
    else:
        train_loader, test_loader = get_mnist_loaders(
            batch_size=batch_size, pin_memory=pin_memory
        )

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    params = count_trainable_parameters(model)
    print(f"\nModel: {model_name} | Variant: {getattr(model, 'variant', 'N/A')} | Params: {params} | Device: {device}")

    train_total, train_per_epoch = train(model, train_loader, criterion, optimizer, device, epochs=epochs)
    test_acc, test_infer_s, _ = evaluate(model, test_loader, device, criterion=criterion)

    return params, train_total, train_per_epoch, test_acc, test_infer_s


def main():
    # FORCE CPU
    device = torch.device("cpu")

    epochs = 3
    seed = 42
    batch_size = 64
    img_size = 64

    vgg_widths = [0.5, 1.0, 1.5]
    mob_widths = [0.35, 0.75, 1.0]

    print("\n===== Running CPU Experiments (Variants) =====")

    # VGG (grayscale 28x28)
    for w in vgg_widths:
        model = SmallVGG(width_mult=w)
        model.variant = f"width={w}"

        params, train_total, train_per_epoch, test_acc, test_infer_s = run_experiment(
            "SmallVGG", model, rgb=False, epochs=epochs, device=device,
            seed=seed, batch_size=batch_size
        )

        row = {
            "model_name": "SmallVGG",
            "variant": f"width={w}",
            "rgb": False,
            "img_size": 28,
            "params": params,
            "epochs": epochs,
            "train_time_total_s": train_total,
            "train_time_per_epoch_s": train_per_epoch,
            "test_acc": test_acc,
            "test_infer_s": test_infer_s,
            "device": str(device),
            "seed": seed
        }
        save_metrics_to_csv(row)

    # MobileNetV2 (RGB resized)
    for w in mob_widths:
        model = MobileNetV2Wrapper(width_mult=w)
        model.variant = f"width={w}"

        params, train_total, train_per_epoch, test_acc, test_infer_s = run_experiment(
            "MobileNetV2", model, rgb=True, epochs=epochs, device=device,
            seed=seed, img_size=img_size, batch_size=batch_size
        )

        row = {
            "model_name": "MobileNetV2",
            "variant": f"width={w}",
            "rgb": True,
            "img_size": img_size,
            "params": params,
            "epochs": epochs,
            "train_time_total_s": train_total,
            "train_time_per_epoch_s": train_per_epoch,
            "test_acc": test_acc,
            "test_infer_s": test_infer_s,
            "device": str(device),
            "seed": seed
        }
        save_metrics_to_csv(row)

    print("\nDone. Check experiments/metrics.csv")


if __name__ == "__main__":
    main()
