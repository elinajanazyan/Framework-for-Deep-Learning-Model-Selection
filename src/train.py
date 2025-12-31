import time
import torch


def train(model, train_loader, criterion, optimizer, device, epochs=5):
    """
    Trains model and returns:
      total_train_time_seconds, avg_epoch_time_seconds
    """
    model.to(device)

    total_start = time.time()
    epoch_times = []

    for epoch in range(epochs):
        model.train()

        epoch_start = time.time()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)

        avg_loss = running_loss / len(train_loader)
        train_acc = correct / total

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"- Loss: {avg_loss:.4f} "
            f"- Train Acc: {train_acc:.4f} "
            f"- Time: {epoch_time:.2f}s"
        )

    total_time = time.time() - total_start
    avg_epoch_time = sum(epoch_times) / len(epoch_times)

    print(f"\nTraining completed in {total_time:.2f} seconds on {device}.\n")

    return total_time, avg_epoch_time
