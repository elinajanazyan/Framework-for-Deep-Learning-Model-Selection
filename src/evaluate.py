import time
import torch


def evaluate(model, test_loader, device, criterion=None, warmup_batches=2):
    """
    Returns:
      test_accuracy, inference_time_seconds, avg_test_loss_or_None
    """
    model.to(device)
    model.eval()

    with torch.no_grad():
        for i, (images, _) in enumerate(test_loader):
            if i >= warmup_batches:
                break
            images = images.to(device)
            _ = model(images)

    correct = 0
    total = 0
    running_loss = 0.0

    start = time.time()
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            if criterion is not None:
                running_loss += criterion(outputs, labels).item()

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    elapsed = time.time() - start
    acc = correct / total
    avg_loss = (running_loss / len(test_loader)) if criterion is not None else None

    print(f"Test accuracy: {acc:.4f} | Inference time (full test): {elapsed:.2f}s")
    if avg_loss is not None:
        print(f"Test loss: {avg_loss:.4f}")

    return acc, elapsed, avg_loss
