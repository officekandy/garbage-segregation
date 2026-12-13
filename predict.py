"""Classify one image using the exported TorchScript model."""

import argparse
import json
from pathlib import Path
import time

import serial
import torch
from PIL import Image
from torchvision import transforms


IMAGE_SIZE = 160
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)
SERIAL_CODES = {
    "biological": "B",
    "paper": "P",
    "plastic": "L",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Image file to classify")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts") / "model_torchscript.pt",
    )
    parser.add_argument(
        "--labels", type=Path, default=Path("artifacts") / "labels.json"
    )
    parser.add_argument(
        "--serial-port",
        help="Optional serial port to send the predicted class code (e.g. COM3).",
    )
    parser.add_argument("--baudrate", type=int, default=9600)
    parser.add_argument(
        "--serial-startup-delay",
        type=float,
        default=2.0,
        help="Seconds to wait after opening the port for boards that reset on connect.",
    )
    return parser.parse_args()


def send_serial_signal(port, baudrate, startup_delay, class_name):
    if class_name not in SERIAL_CODES:
        raise SystemExit(f"No serial code configured for class: {class_name}")
    if baudrate < 1:
        raise SystemExit("--baudrate must be positive.")
    if startup_delay < 0:
        raise SystemExit("--serial-startup-delay cannot be negative.")

    message = f"{SERIAL_CODES[class_name]}\n".encode("ascii")
    with serial.Serial(port, baudrate=baudrate, timeout=1, write_timeout=1) as device:
        if startup_delay:
            time.sleep(startup_delay)
        written = device.write(message)
        device.flush()
    if written != len(message):
        raise RuntimeError(
            f"Serial write was incomplete: sent {written} of {len(message)} bytes."
        )
    print(f"Sent serial code {message.decode('ascii').strip()} for {class_name}.")


def main():
    args = parse_args()
    if not args.image.is_file():
        raise SystemExit(f"Image not found: {args.image}")
    if not args.model.is_file():
        raise SystemExit(f"Model not found: {args.model}")
    if not args.labels.is_file():
        raise SystemExit(f"Labels file not found: {args.labels}")

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    model = torch.jit.load(str(args.model), map_location="cpu").eval()
    preprocess = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
        ]
    )
    with Image.open(args.image) as image:
        image_tensor = preprocess(image.convert("RGB")).unsqueeze(0)

    with torch.inference_mode():
        scores = torch.softmax(model(image_tensor), dim=1)[0]
    ranked_indices = torch.argsort(scores, descending=True).tolist()
    for index in ranked_indices:
        print(f"{labels[index]}: {scores[index].item() * 100:.2f}%")

    if args.serial_port:
        predicted_class = labels[ranked_indices[0]]
        send_serial_signal(
            args.serial_port,
            args.baudrate,
            args.serial_startup_delay,
            predicted_class,
        )


if __name__ == "__main__":
    main()
