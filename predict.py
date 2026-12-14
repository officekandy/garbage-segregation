"""Classify an image or scan frames from a camera using the TorchScript model."""

import argparse
import json
from pathlib import Path
import time

import cv2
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
    parser.add_argument(
        "image", type=Path, nargs="?", help="Image file to classify"
    )
    parser.add_argument(
        "--camera",
        help="Camera index (for example 0) or video stream URL to scan.",
    )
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


def predict_class(model, image, preprocess, labels):
    image_tensor = preprocess(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        scores = model(image_tensor)[0]
    return labels[scores.argmax().item()]


def run_camera(camera_source, model, preprocess, labels, args):
    source = int(camera_source) if camera_source.isdecimal() else camera_source
    camera = cv2.VideoCapture(source)
    if not camera.isOpened():
        camera.release()
        raise SystemExit(f"Could not open camera or video stream: {camera_source}")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera.")

            display_frame = frame.copy()
            cv2.putText(
                display_frame,
                "SPACE: classify   Q: quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Garbage segregation camera", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                predicted_class = predict_class(
                    model, Image.fromarray(rgb_frame), preprocess, labels
                )
                print(predicted_class, flush=True)
                if args.serial_port:
                    send_serial_signal(
                        args.serial_port,
                        args.baudrate,
                        args.serial_startup_delay,
                        predicted_class,
                    )
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    args = parse_args()
    if (args.image is None) == (args.camera is None):
        raise SystemExit("Provide exactly one image path or --camera source.")
    if args.image is not None and not args.image.is_file():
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
    if args.camera is not None:
        run_camera(args.camera, model, preprocess, labels, args)
        return

    with Image.open(args.image) as image:
        predicted_class = predict_class(model, image, preprocess, labels)
    print(predicted_class)
    if args.serial_port:
        send_serial_signal(
            args.serial_port,
            args.baudrate,
            args.serial_startup_delay,
            predicted_class,
        )


if __name__ == "__main__":
    main()
