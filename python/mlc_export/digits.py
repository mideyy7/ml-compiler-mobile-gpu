"""Loads MNIST and trains the digit models."""

import torch
from torch import nn


def load_mnist(root="data"):
    """Returns (train images, train labels, test images, test labels).

    Images have shape [count, 28, 28] and values from 0 to 1. The dataset is
    downloaded the first time, about 12 MB.
    """
    from torchvision.datasets import MNIST

    train = MNIST(root, train=True, download=True)
    test = MNIST(root, train=False, download=True)
    return (
        train.data.float() / 255,
        train.targets,
        test.data.float() / 255,
        test.targets,
    )


def accuracy(model, images, labels):
    model.eval()
    with torch.no_grad():
        return (model.logits(images).argmax(-1) == labels).float().mean().item()


def train(model, data, epochs, learning_rate=1e-3, batch_size=128, seed=0):
    """Trains with Adam and returns the test accuracy after each epoch.

    The model must accept a batch in `logits`, although it is exported for a
    batch of one.
    """
    images, labels, test_images, test_labels = data
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    history = []
    for epoch in range(epochs):
        model.train()
        for batch in torch.randperm(len(images), generator=generator).split(batch_size):
            loss = nn.functional.cross_entropy(model.logits(images[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        history.append(accuracy(model, test_images, test_labels))
        print(f"epoch {epoch + 1}: test accuracy {history[-1]:.2%}")
    return history
