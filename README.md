# IEMA Garbage Segregation

A compact image-classification project for identifying **biological**, **paper**,
and **plastic** waste. It provides scripts to prepare a labeled image dataset,
train a MobileNetV3Small model, classify a still image or camera frame, and
optionally send the predicted class to a microcontroller over a serial
connection.

The computer (or a Raspberry Pi with a suitable Python/PyTorch installation)
runs the image model. A small microcontroller such as an Arduino can receive
the resulting one-character class code and control the sorting hardware.

## What is included

| Path | Purpose |
| --- | --- |
| `prepare_data.py` | Copies images into reproducible train, validation, and test splits. |
| `train.py` | Trains and evaluates the classifier, then exports model files. |
| `predict.py` | Classifies an image or scans frames from a camera; can send a serial code. |
| `requirements.txt` | Python package dependencies. |
| `artifacts/model_torchscript.pt` | TorchScript model used by the prediction script. |
| `artifacts/model.pth` | PyTorch checkpoint containing weights and model metadata. |
| `artifacts/labels.json` | Class names in model output order. |
| `.gitignore` | Excludes local datasets, split data, virtual environments, and generated files. |

The image dataset is **not included** in the repository. The model artifacts
listed above are included and can be used for prediction without training.
The ignore rules cover `.venv/`, Python bytecode and cache folders,
`data/split/`, `artifacts/`, `dataset/`, and `unseen_dataset/`. The model files
already tracked under `artifacts/` remain part of the repository; the ignore
rule prevents additional generated files there from being added by default.

## Classes and predictions

The model has three output classes, in this order:

1. `biological`
2. `paper`
3. `plastic`

The prediction command prints the single class with the highest model score.
It does not print confidence percentages.

## Requirements

Use Python with versions of PyTorch and torchvision that are compatible with
each other and with your operating system. `requirements.txt` lists the
packages used by the scripts:

| Package | Used for |
| --- | --- |
| `torch` | Model construction, training, checkpoint loading, and inference. |
| `torchvision` | MobileNetV3Small, pretrained weights, image transforms, and training datasets. |
| `Pillow` | Opening and converting still images. |
| `pyserial` | Sending predicted class codes to a connected controller. |
| `opencv-python` | Reading camera frames and showing the webcam preview. |

A CPU is sufficient for prediction. Training uses a compatible CUDA GPU when
available and otherwise runs on CPU. A webcam or serial-connected controller
is optional; they are only needed for their respective features.

Install the project's dependencies in a virtual environment. From PowerShell
in the repository directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `py` is not available, use `python -m venv .venv` instead. The webcam
preview opens a desktop window; the current camera mode requires a graphical
desktop session and is not a headless capture service.

## Dataset layout

Place the source images in one folder per class:

```text
dataset/
├── biological/
│   ├── image_001.jpg
│   └── ...
├── paper/
│   ├── image_001.jpg
│   └── ...
└── plastic/
    ├── image_001.jpg
    └── ...
```

Supported image extensions are `.bmp`, `.jpeg`, `.jpg`, `.png`, and `.webp`
(case-insensitive). Images may also be in subfolders under their class folder.
Each class needs at least three supported images, and the selected split ratios
must leave at least one image in every split for every class.

The class folder names must match the three names above exactly. The source
`dataset/` folder is ignored by Git, so locally added training images are not
included in commits by default.

## Preparing the data

Run the splitter from the repository directory:

```powershell
python prepare_data.py
```

By default this reads `dataset/` and creates:

```text
data/split/
├── train/
│   ├── biological/
│   ├── paper/
│   └── plastic/
├── val/
│   ├── biological/
│   ├── paper/
│   └── plastic/
├── test/
│   ├── biological/
│   ├── paper/
│   └── plastic/
└── split_manifest.json
```

The default proportions are 70% training, 15% validation, and 15% testing.
Images are shuffled separately within each class using seed `42`, then copied
to the split folders; the source images are left unchanged. The manifest
records the seed, proportions, class names, and per-class image counts.

Useful options:

```powershell
python prepare_data.py --seed 123
python prepare_data.py --train-ratio 0.8 --val-ratio 0.1
python prepare_data.py --source C:\data\waste --output C:\data\waste-split
```

The output directory must not already exist. To make another split without
changing the existing one, choose a different `--output` path. The default
`data/split/` directory is ignored by Git.

## Training

After preparing the split, start training:

```powershell
python train.py
```

The model uses MobileNetV3Small initialized with ImageNet weights. The first
training run may download those weights. Training initially freezes the
backbone and learns a new three-class output layer. The defaults are 20
classifier-head epochs, batch size 32, and automatic early stopping. To also
fine-tune the final three backbone blocks, run:

```powershell
python train.py --fine-tune
```

Fine-tuning runs for up to 8 additional epochs by default. The best
validation-accuracy checkpoint is retained across both phases. Class weights
are calculated from the training split to account for differences in class
counts. The learning-rate scheduler responds to validation loss.

Common options:

```powershell
python train.py --epochs 30
python train.py --fine-tune --fine-tune-epochs 5
python train.py --batch-size 16
python train.py --data-dir data\split --output-dir artifacts\experiment-1
python train.py --seed 123 --num-workers 2
```

`--num-workers` controls data-loader worker processes; its default is `0`.
Training uses CUDA when available and otherwise runs on CPU. Smaller batches
can help on machines with limited memory.

### Training outputs

The default output directory is `artifacts/`:

| File | Description |
| --- | --- |
| `best_model.pth` | Best checkpoint selected by validation accuracy; used during training and evaluation. |
| `model.pth` | PyTorch checkpoint with weights, class names, input size, normalization values, architecture, and validation accuracy. |
| `model_torchscript.pt` | Traced TorchScript model used by `predict.py`. |
| `labels.json` | Class names in output-index order. |
| `metrics.json` | Test loss and accuracy, validation accuracy, class names, input size, and confusion matrix. |
| `training.csv` | Per-epoch training and validation losses, accuracies, and learning rate. |

The confusion matrix in `metrics.json` uses actual classes for rows and
predicted classes for columns, both in the class order shown above. The default
output directory already contains model files; training there will replace
exported files with the new run's outputs. Use a separate `--output-dir` to
preserve the included model. The CSV training log is opened in append mode, so
use a new output directory when you want a separate log.

## Prediction from an image

Pass an image path to `predict.py`:

```powershell
python predict.py "C:\path\to\waste-image.jpg"
```

The default model and label files are `artifacts/model_torchscript.pt` and
`artifacts/labels.json`. To choose other files:

```powershell
python predict.py "C:\path\to\waste-image.jpg" `
  --model artifacts\model_torchscript.pt `
  --labels artifacts\labels.json
```

The input image is converted to RGB, resized to 160 × 160 pixels, converted to
a tensor, and normalized with the ImageNet channel means and standard
deviations used during training. The model runs on CPU for prediction.

## Prediction from a webcam or camera stream

Open the camera preview:

```powershell
python predict.py --camera 0
```

In the preview window:

- Press **Space** to classify the current frame. The predicted class is
  printed in the terminal.
- Press **Q** or **Esc** to close the preview.

`0` is the first camera device recognized by OpenCV. If that is not the
intended camera, try another index, such as `1`:

```powershell
python predict.py --camera 1
```

The `--camera` option also accepts a video stream URL supported by the local
OpenCV installation:

```powershell
python predict.py --camera "http://camera-host/video"
```

Camera availability, URL format, drivers, and stream support depend on the
device and operating system. Close other applications that are using the
camera before starting this command.

## Sending a prediction to a controller

Add `--serial-port` to send the predicted class to a connected controller. For
example, to classify a still image and send its class over Windows `COM3`:

```powershell
python predict.py "C:\path\to\waste-image.jpg" --serial-port COM3
```

For a webcam scan, one code is sent each time **Space** is pressed:

```powershell
python predict.py --camera 0 --serial-port COM3 --baudrate 9600
```

Each prediction sends one ASCII character followed by a newline:

| Class | Code |
| --- | --- |
| `biological` | `B` |
| `paper` | `P` |
| `plastic` | `L` |

The default baud rate is 9600. The serial port must match the controller and
must not be open in another program, such as Arduino Serial Monitor. For
devices that reset when a serial connection opens, the script waits two
seconds before sending. Change or disable that wait with
`--serial-startup-delay`:

```powershell
python predict.py "C:\path\to\waste-image.jpg" `
  --serial-port COM3 --baudrate 9600 --serial-startup-delay 0
```

On Linux, a device port may look like `/dev/ttyACM0` or `/dev/ttyUSB0`. The
script opens and closes the serial port for each prediction; with a board that
resets on connection, the startup delay therefore applies to each scan.

### Example Arduino receiver

The host sends one class code per line. A basic Arduino receiver can read the
code and discard the rest of that line:

```cpp
if (Serial.available()) {
  char classCode = Serial.read();

  if (classCode == 'B') {
    // Handle biological waste.
  } else if (classCode == 'P') {
    // Handle paper.
  } else if (classCode == 'L') {
    // Handle plastic.
  }

  while (Serial.available() && Serial.read() != '\n') {
  }
}
```

Initialize the Arduino serial connection with the same baud rate used by the
Python command, for example `Serial.begin(9600);`.

## How the components fit together

1. Place labeled images in the three `dataset/` class folders.
2. Run `prepare_data.py` to make train, validation, and test folders.
3. Run `train.py` to train the classifier, evaluate the best checkpoint on the
   held-out test split, and export the model and labels.
4. Run `predict.py` with an image path or camera source. It applies the same
   input resizing and normalization expected by the model.
5. If requested, `predict.py` sends the predicted class code over serial. The
   connected controller can use that code to drive the sorting hardware.

The training scripts and dataset are only needed when preparing or retraining
the model. Image and webcam inference use the exported TorchScript model and
labels file.

## Troubleshooting

### `ModuleNotFoundError`

Activate the intended virtual environment and install the dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The `serial` Python module is installed by the `pyserial` package. Camera
capture requires `opencv-python`.

### Camera will not open

Try a different camera index, disconnect and reconnect the camera, and close
video-call apps or other programs that may be using it. For a stream URL,
confirm that the URL is reachable and supported by OpenCV. The current camera
mode opens a preview window and needs a desktop session.

### Serial port cannot be opened

Check that the controller is connected and that the port name is correct.
On Windows, inspect the port listed in Device Manager. Close Arduino Serial
Monitor and any other application using the port, then retry with the correct
port, for example `--serial-port COM4`.

### Dataset split cannot be created

Check that all three class folders exist and contain supported images. Each
class needs enough images for all three splits. If the output directory
already exists, choose another `--output` path; the splitter intentionally
does not overwrite it.

### Model or labels file is missing

Run the command from the repository root, or supply explicit `--model` and
`--labels` paths. If you have not trained a new model, use the included files
under `artifacts/`.

## Deployment notes

The project is intended to run inference on a PC or a Raspberry Pi-class
computer, then communicate with a microcontroller over serial. TorchScript is
not a drop-in format for small Arduino boards. Deploying the model directly to
an MCU requires a runtime and model format supported by that exact board, and
requires checking its memory, flash, and operator limits on the device.

For Raspberry Pi, install PyTorch, torchvision, Pillow, pyserial, and OpenCV
builds compatible with the Pi's operating system, Python version, and CPU
architecture. The included model was exported for CPU inference, but
performance and camera compatibility should be checked on the target device.
