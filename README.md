# iema-garbage-segregation

This project trains a compact three-class image classifier for `biological`,
`paper`, and `plastic`, using the images in `dataset/<class>/`. The current
dataset has 699 biological, 1,336 paper, and 1,597 plastic JPEGs.

The training pipeline uses an ImageNet-pretrained MobileNetV3Small at 160x160,
class weighting for the imbalanced dataset, a validation-selected checkpoint,
and a separate held-out test set. It exports a PyTorch checkpoint and a
TorchScript model for Raspberry Pi-class Linux devices. PyTorch downloads the
pretrained model weights the first time.

## Setup and train

From PowerShell in the project directory:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python prepare_data.py
python train.py --fine-tune
```

`prepare_data.py` makes a deterministic, stratified 70/15/15 train/validation/
test split in `data/split/` and writes `split_manifest.json`. It copies the
images; it does not modify the source `dataset/`. To use another seed:

```powershell
python prepare_data.py --seed 123
```

The splitter refuses to overwrite an existing output directory. Choose a new
`--output` path or remove the generated `data/split/` directory before making
another split.

Training saves:

- `artifacts/model.pth`: best model checkpoint and preprocessing metadata
- `artifacts/model_torchscript.pt`: TorchScript inference model
- `artifacts/labels.json`: output-index-to-class mapping

Training defaults to 20 classifier-head epochs, batch size 32, and early
stopping. The optional `--fine-tune` trains the final backbone blocks for up to
8 additional epochs. For CPU-only or limited-memory hosts, use a smaller batch
size, for example `python train.py --batch-size 16`.

## Run a prediction

```powershell
python predict.py dataset\plastic\plastic_1.jpg
```

The prediction script runs the exported TorchScript model on CPU. On Raspberry
Pi, install a PyTorch build compatible with the Pi's OS, Python version, and
CPU architecture, then copy `model_torchscript.pt` and `labels.json` to the
device. TorchScript contains the network but expects RGB images resized to
160x160 and normalized with ImageNet mean and standard deviation; `predict.py`
performs this preprocessing.

To send the top predicted class to a connected microcontroller over serial:

```powershell
python predict.py dataset\plastic\plastic_1.jpg --serial-port COM3 --baudrate 9600
```

On Raspberry Pi, use the device's serial path instead, such as
`/dev/ttyACM0`. Each prediction sends one newline-terminated ASCII code:
`B` = biological, `P` = paper, and `L` = plastic. The default 2-second startup
wait allows boards such as Arduino Uno that reset when a serial connection
opens to finish booting; use `--serial-startup-delay 0` if your board does not
reset on connect. The serial port must not be in use by another program.

The receiving firmware can read one code per line at the same baud rate, for
example:

```cpp
if (Serial.available()) {
  char classCode = Serial.read();
  if (classCode == 'B') { /* biological */ }
  else if (classCode == 'P') { /* paper */ }
  else if (classCode == 'L') { /* plastic */ }
  while (Serial.available() && Serial.read() != '\n') {}
}
```

## Arduino and microcontroller note

This setup targets Raspberry Pi-class Linux systems, not small Arduino
microcontrollers. TorchScript is not a microcontroller deployment format, and
an int8 file alone would not ensure the model fits the board's RAM/flash or
operator support. For an MCU, choose the exact board first, then use a
microcontroller-specific model/runtime and validate its memory use on-device.
The host (PC or Raspberry Pi) runs classification and sends the compact serial
class code to the Arduino.
