"""Intel Image Classification - PyTorch CNN on Windows / RTX 3060.

Run: python pytorch_cnn_intel.py
Requires: torch, torchvision, scikit-learn, matplotlib, seaborn, pillow
"""
from pathlib import Path
import copy
import random

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# ===== SETTINGS =====
DATA_ROOT = Path(r"C:\Users\ASUS\PycharmProjects\SA4110\CAproject\CNN")
TRAIN_DIR = DATA_ROOT / "seg_train" / "seg_train"
TEST_DIR = DATA_ROOT / "seg_test" / "seg_test"
IMAGE_SIZE = 150
BATCH_SIZE = 32
EPOCHS = 10
PATIENCE = 3
LEARNING_RATE = 1e-3
SEED = 42
USE_AUGMENTATION = False  # Change to True for augmentation experiment
USE_GAP = False  # False = Flatten baseline; True = GlobalAveragePooling alternative
OUTPUT_DIR = Path(__file__).resolve().parent / "pytorch_cnn_results"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_dataloaders():
    if not TRAIN_DIR.is_dir() or not TEST_DIR.is_dir():
        raise FileNotFoundError(
            f"Check TRAIN_DIR and TEST_DIR:\n{TRAIN_DIR}\n{TEST_DIR}"
        )

    basic_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),  # RGB uint8 [0,255] -> float [0,1]
    ])
    augmented_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(18),
        transforms.RandomAffine(degrees=0, scale=(0.9, 1.1)),
        transforms.ToTensor(),
    ])

    # Separate ImageFolder objects permit different transforms on identical split indices.
    train_source = datasets.ImageFolder(TRAIN_DIR, transform=augmented_transform if USE_AUGMENTATION else basic_transform)
    val_source = datasets.ImageFolder(TRAIN_DIR, transform=basic_transform)
    test_source = datasets.ImageFolder(TEST_DIR, transform=basic_transform)
    if train_source.classes != test_source.classes:
        raise ValueError("Train/test class order does not match")

    indices = torch.randperm(len(train_source), generator=torch.Generator().manual_seed(SEED)).tolist()
    n_val = int(len(indices) * 0.2)
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    train_loader = DataLoader(Subset(train_source, train_indices), batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(Subset(val_source, val_indices), batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_source, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    print(f"Classes: {train_source.classes}")
    print(f"Images: train={len(train_indices)}, validation={len(val_indices)}, test={len(test_source)}")
    return train_loader, val_loader, test_loader, train_source.classes


class IntelCNN(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        if USE_GAP:
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            in_features = 64
        else:
            self.pool = nn.Identity()
            in_features = 18 * 18 * 64  # 150 -> 75 -> 37 -> 18
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(in_features, 32), nn.ReLU(),
            nn.Linear(32, num_classes),  # Raw logits: CrossEntropyLoss includes softmax internally
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = total_correct = total_count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            n = labels.size(0)
            total_loss += loss.item() * n
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_count += n
    return total_loss / total_count, total_correct / total_count


def main():
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("PyTorch:", torch.__version__)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_loader, val_loader, test_loader, class_names = make_dataloaders()
    model = IntelCNN(len(class_names)).to(device)
    print(model)
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = None
    no_improvement = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc)):
            history[key].append(value)
        print(f"Epoch {epoch}/{EPOCHS} - loss: {train_loss:.4f} - accuracy: {train_acc:.4f} - val_loss: {val_loss:.4f} - val_accuracy: {val_acc:.4f}", flush=True)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            no_improvement = 0
        else:
            no_improvement += 1
            
            if no_improvement >= PATIENCE:
                print(f"Early stopping: restoring weights from epoch {best_epoch}")
                break

    model.load_state_dict(best_weights)
    torch.save({"model_state_dict": model.state_dict(), "classes": class_names, "image_size": IMAGE_SIZE, "use_gap": USE_GAP}, OUTPUT_DIR / "best_model.pt")
    print(f"Best epoch: {best_epoch}; best validation loss: {best_val_loss:.4f}")

    # Evaluate the test set only after model selection using validation loss.
    test_loss, test_acc = run_epoch(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    epochs = range(1, len(history["loss"]) + 1)
    for name, train_key, val_key in (("accuracy", "accuracy", "val_accuracy"), ("loss", "loss", "val_loss")):
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history[train_key], label=f"Training {name.title()}")
        plt.plot(epochs, history[val_key], label=f"Validation {name.title()}")
        plt.xlabel("Epoch")
        plt.ylabel(name.title())
        plt.title(f"CNN Training and Validation {name.title()}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{name}_curve.png", dpi=160)
        plt.close()

    true_labels, predicted_labels = [], []
    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device, non_blocking=True))
            predicted_labels.extend(logits.argmax(dim=1).cpu().tolist())
            true_labels.extend(labels.tolist())
    print("\nClassification Report:\n", classification_report(true_labels, predicted_labels, target_names=class_names, zero_division=0))
    cm = confusion_matrix(true_labels, predicted_labels, labels=list(range(len(class_names))))
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("CNN Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()
    print("Saved model and plots to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
