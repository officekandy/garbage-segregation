"""Train a compact three-class MobileNetV3Small image classifier with PyTorch."""

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


CLASS_NAMES = ("biological", "paper", "plastic")
IMAGE_SIZE = 160
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data") / "split")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--fine-tune-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="After training the classifier head, fine-tune the final backbone blocks.",
    )
    return parser.parse_args()


def make_transforms():
    normalize = transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD)
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            normalize,
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, evaluation_transform


def build_loaders(data_dir, batch_size, num_workers, seed):
    train_transform, evaluation_transform = make_transforms()
    datasets_by_split = {
        "train": datasets.ImageFolder(data_dir / "train", transform=train_transform),
        "val": datasets.ImageFolder(data_dir / "val", transform=evaluation_transform),
        "test": datasets.ImageFolder(data_dir / "test", transform=evaluation_transform),
    }

    for split, image_dataset in datasets_by_split.items():
        if tuple(image_dataset.classes) != CLASS_NAMES:
            raise SystemExit(
                f"Unexpected classes in {split}: {image_dataset.classes}; "
                f"expected {list(CLASS_NAMES)}."
            )
        if not image_dataset.samples:
            raise SystemExit(f"No images found in {data_dir / split}.")

    generator = torch.Generator()
    generator.manual_seed(seed)
    loaders = {
        "train": DataLoader(
            datasets_by_split["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            generator=generator,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            datasets_by_split["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            datasets_by_split["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }
    return loaders, datasets_by_split["train"].targets


def build_model():
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    final_layer = model.classifier[-1]
    model.classifier[-1] = nn.Linear(final_layer.in_features, len(CLASS_NAMES))
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    return model


def set_fine_tuning(model):
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for block in model.features[-3:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def set_batch_norm_eval(model):
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def run_epoch(model, loader, loss_function, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if training:
        set_batch_norm_eval(model)

    total_loss = 0.0
    correct = 0
    total = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += batch_size

    return total_loss / total, correct / total


def save_checkpoint(path, model, validation_accuracy):
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": list(CLASS_NAMES),
            "image_size": IMAGE_SIZE,
            "mean": list(NORMALIZE_MEAN),
            "std": list(NORMALIZE_STD),
            "validation_accuracy": validation_accuracy,
            "architecture": "mobilenet_v3_small",
        },
        path,
    )


def train_phase(
    model,
    loaders,
    class_weights,
    device,
    optimizer,
    epochs,
    phase_name,
    checkpoint_path,
    log_path,
    best_accuracy,
):
    loss_function = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.2, patience=2, min_lr=1e-6
    )
    stale_epochs = 0

    with log_path.open("a", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        if log_file.tell() == 0:
            writer.writerow(
                [
                    "phase",
                    "epoch",
                    "train_loss",
                    "train_accuracy",
                    "val_loss",
                    "val_accuracy",
                    "learning_rate",
                ]
            )

        for epoch in range(1, epochs + 1):
            train_loss, train_accuracy = run_epoch(
                model, loaders["train"], loss_function, device, optimizer
            )
            val_loss, val_accuracy = run_epoch(
                model, loaders["val"], loss_function, device
            )
            scheduler.step(val_loss)
            learning_rate = optimizer.param_groups[0]["lr"]
            writer.writerow(
                [
                    phase_name,
                    epoch,
                    f"{train_loss:.6f}",
                    f"{train_accuracy:.6f}",
                    f"{val_loss:.6f}",
                    f"{val_accuracy:.6f}",
                    f"{learning_rate:.8g}",
                ]
            )
            log_file.flush()
            print(
                f"{phase_name} {epoch}/{epochs} "
                f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}"
            )

            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                save_checkpoint(checkpoint_path, model, best_accuracy)
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= 5:
                    print("Early stopping: validation accuracy did not improve.")
                    break

    return best_accuracy


def load_best_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return checkpoint


def evaluate_test(model, loader, device):
    model.eval()
    confusion = torch.zeros(
        (len(CLASS_NAMES), len(CLASS_NAMES)), dtype=torch.int64
    )
    total_loss = 0.0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            total_loss += nn.functional.cross_entropy(
                logits, labels, reduction="sum"
            ).item()
            predictions = logits.argmax(dim=1)
            for expected, predicted in zip(labels.cpu(), predictions.cpu()):
                confusion[expected, predicted] += 1
            total += labels.size(0)
    return total_loss / total, confusion


def main():
    args = parse_args()
    if args.epochs < 1 or args.fine_tune_epochs < 1 or args.batch_size < 1:
        raise SystemExit("Epoch counts and batch size must be positive.")
    if args.num_workers < 0:
        raise SystemExit("--num-workers cannot be negative.")

    data_dir = args.data_dir.resolve()
    for split in ("train", "val", "test"):
        if not (data_dir / split).is_dir():
            raise SystemExit(
                f"Missing '{split}' directory under {data_dir}. "
                "Run prepare_data.py first."
            )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}.")

    loaders, train_targets = build_loaders(
        data_dir, args.batch_size, args.num_workers, args.seed
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best_model.pth"
    log_path = args.output_dir / "training.csv"

    model = build_model().to(device)
    class_counts = torch.bincount(
        torch.tensor(train_targets, dtype=torch.long), minlength=len(CLASS_NAMES)
    ).float()
    class_weights = (class_counts.sum() / (len(CLASS_NAMES) * class_counts)).to(
        device
    )
    head_optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=1e-3,
        weight_decay=1e-4,
    )
    best_accuracy = train_phase(
        model,
        loaders,
        class_weights,
        device,
        head_optimizer,
        args.epochs,
        "head",
        checkpoint_path,
        log_path,
        best_accuracy=-1.0,
    )

    if args.fine_tune:
        load_best_checkpoint(model, checkpoint_path, device)
        set_fine_tuning(model)
        fine_tune_optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=1e-4,
            weight_decay=1e-4,
        )
        best_accuracy = train_phase(
            model,
            loaders,
            class_weights,
            device,
            fine_tune_optimizer,
            args.fine_tune_epochs,
            "fine_tune",
            checkpoint_path,
            log_path,
            best_accuracy=best_accuracy,
        )

    checkpoint = load_best_checkpoint(model, checkpoint_path, device)
    test_loss, confusion = evaluate_test(model, loaders["test"], device)
    test_accuracy = confusion.diag().sum().item() / confusion.sum().item()

    cpu_model = model.to("cpu").eval()
    model_path = args.output_dir / "model.pth"
    torch.save(
        {
            **checkpoint,
            "state_dict": cpu_model.state_dict(),
        },
        model_path,
    )
    traced_model = torch.jit.trace(
        cpu_model, torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    )
    torch.jit.save(traced_model, args.output_dir / "model_torchscript.pt")
    (args.output_dir / "labels.json").write_text(
        json.dumps(list(CLASS_NAMES), indent=2) + "\n", encoding="utf-8"
    )

    metrics = {
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "validation_accuracy": best_accuracy,
        "class_names": list(CLASS_NAMES),
        "confusion_matrix": confusion.tolist(),
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "model": "MobileNetV3Small",
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Test loss: {test_loss:.4f}; test accuracy: {test_accuracy:.4f}")
    print(f"PyTorch checkpoint: {model_path.resolve()}")
    print(f"TorchScript model: {(args.output_dir / 'model_torchscript.pt').resolve()}")
    print(f"Metrics: {(args.output_dir / 'metrics.json').resolve()}")


if __name__ == "__main__":
    main()
