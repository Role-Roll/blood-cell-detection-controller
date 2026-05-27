# Blood Cell Detection Controller

Arduino-based physical control interface for 4-class blood cell object detection.

This project combines a trained Faster R-CNN + FPN blood cell detector with an Arduino controller.  
The Arduino is used as a physical interface for controlling detection sensitivity and image degradation parameters in real time.

## Overview

This repository contains a local demo system for:

- 4-class blood cell object detection
- Arduino-controlled confidence threshold
- Arduino-controlled NMS threshold
- Arduino-controlled brightness and blur stress test
- LCD display for current detection counts
- LED indicators for detected cell classes and review status

The system does **not** perform medical diagnosis.  
It is a prototype for visualizing how detection model outputs change depending on confidence threshold, NMS threshold, and image quality.

## Detection Classes

| ID | Class |
|---:|---|
| 1 | Normal RBC |
| 2 | Sickle Cell |
| 3 | WBC |
| 4 | Platelets |

## Model Comparison

The models were trained under the same Faster R-CNN + FPN detection framework.  
Only the CNN backbone was changed.

The official score is defined as:

```text
total = 0.1 × Macro Precision + 0.1 × Macro Recall + 0.8 × mAP50-95
```

| Rank | Model | total | mAP50-95 | mAP50 | Macro Precision | Macro Recall | Sickle Recall | Platelets Recall |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | ConvNeXt-Tiny-FPN | 0.8008 | 0.7700 | 0.9471 | 0.8815 | 0.9666 | 0.9605 | 0.9827 |
| 2 | ResNet50-FPN | 0.7735 | 0.7408 | 0.9349 | 0.8548 | 0.9535 | 0.9384 | 0.9808 |
| 3 | MobileNetV3-Large-FPN | 0.7362 | 0.6990 | 0.9268 | 0.8217 | 0.9479 | 0.9106 | 0.9808 |
| 4 | EfficientNet-B0-FPN | 0.7232 | 0.6830 | 0.9239 | 0.8352 | 0.9328 | 0.9152 | 0.9885 |

| Rank | Model | Time/img | Params | Best Epoch |
|---:|---|---:|---:|---:|
| 1 | ConvNeXt-Tiny-FPN | 45.78 ms | 45.07M | 26/30 |
| 2 | ResNet50-FPN | 40.05 ms | 41.32M | 21/30 |
| 3 | MobileNetV3-Large-FPN | 24.14 ms | 20.14M | 28/30 |
| 4 | EfficientNet-B0-FPN | 26.55 ms | 21.26M | 22/30 |

ConvNeXt-Tiny-FPN achieved the best overall detection performance.  
MobileNetV3-Large-FPN showed the fastest inference speed and the smallest parameter count, making it suitable as a lightweight deployment candidate.

## Arduino Controller Concept

The Arduino controller changes detection behavior in real time.

| Control | Function |
|---|---|
| Potentiometer 1 | Confidence threshold |
| Potentiometer 2 | NMS IoU threshold |
| Potentiometer 3 | Brightness adjustment |
| Potentiometer 4 | Blur strength |
| Slide switch | Fast mode / Robustness mode |
| 16x2 LCD | Displays current counts and parameters |
| 6 LEDs via 74HC595 | Detection state indicators |

### Modes

| Mode | Description |
|---|---|
| Fast Mode | Runs inference once, then filters cached detections using threshold and NMS values |
| Robustness Mode | Applies brightness and blur changes, then reruns inference when image conditions change |

## Hardware Components

| Component | Quantity |
|---|---:|
| Arduino Uno | 1 |
| 10K potentiometer | 3 |
| 100K potentiometer | 1 |
| 16x2 Serial LCD / I2C LCD | 1 |
| 74HC595N shift register | 1 |
| LED | 6 |
| 1K resistor | 6 |
| Slide switch | 1 |
| Breadboard | 1 |
| Jumper wires | several |

## Circuit Diagram

### Arduino Pin Mapping

| Arduino Pin | Connected To | Role |
|---|---|---|
| A0 | Potentiometer 1 center pin | Confidence threshold |
| A1 | Potentiometer 2 center pin | NMS IoU threshold |
| A2 | Potentiometer 3 center pin | Brightness |
| A3 | Potentiometer 4 center pin | Blur |
| A4 | LCD SDA | LCD data |
| A5 | LCD SCL | LCD clock |
| D3 | Slide switch | Mode select |
| D8 | 74HC595 pin 14 | Data |
| D11 | 74HC595 pin 11 | Clock |
| D12 | 74HC595 pin 12 | Latch |
| 5V | Potentiometers, LCD, 74HC595 | Power |
| GND | All components | Common ground |

### Potentiometer Wiring

Each potentiometer is connected as follows:

```text
5V  ───── one outer pin
A0~A3 ─── center pin
GND ───── other outer pin
```

If the rotation direction feels reversed, swap the 5V and GND sides of that potentiometer.

### LCD Wiring

For a typical I2C 16x2 LCD:

| LCD Pin | Arduino |
|---|---|
| VCC | 5V |
| GND | GND |
| SDA | A4 |
| SCL | A5 |

### Slide Switch Wiring

For a 3-pin slide switch:

```text
center pin ───── Arduino D3
outer pin  ───── GND
other outer pin ─ not connected
```

The Arduino code uses `INPUT_PULLUP`.

```text
D3 HIGH → Fast Mode
D3 LOW  → Robustness Mode
```

## 74HC595 Wiring

Place the 74HC595 with the notch facing upward.

```text
          Notch
        ┌───────────┐
 1  QB  │           │ 16 VCC
 2  QC  │           │ 15 QA
 3  QD  │ 74HC595   │ 14 DS / SER
 4  QE  │           │ 13 OE
 5  QF  │           │ 12 ST_CP / LATCH
 6  QG  │           │ 11 SH_CP / CLOCK
 7  QH  │           │ 10 MR / RESET
 8 GND  │           │ 9  QH'
        └───────────┘
```

### Required 74HC595 Connections

| 74HC595 Pin | Name | Connection |
|---:|---|---|
| 16 | VCC | Arduino 5V |
| 8 | GND | Arduino GND |
| 14 | DS / SER | Arduino D8 |
| 11 | SH_CP / CLOCK | Arduino D11 |
| 12 | ST_CP / LATCH | Arduino D12 |
| 13 | OE | GND |
| 10 | MR / RESET | 5V |
| 9 | QH' | Not connected |
| 1 | QB | Not used |
| 2 | QC | Not used |

Pins 1 and 2 are unused in this build because of breadboard space limitations.

### LED Wiring

Each LED must have its own resistor.

```text
74HC595 output pin → 1K resistor → LED anode (+)
LED cathode (-) → GND rail
```

| LED | 74HC595 Pin | Output | Role |
|---:|---:|---|---|
| LED1 | pin 3 | QD | Normal RBC detected |
| LED2 | pin 4 | QE | Sickle Cell detected |
| LED3 | pin 5 | QF | WBC detected |
| LED4 | pin 6 | QG | Platelets detected |
| LED5 | pin 7 | QH | Review flag |
| LED6 | pin 15 | QA | System active |

The LED order is handled in the Arduino sketch through a custom bit mapping.

## System Flow

```mermaid
flowchart LR
    A[Arduino Controller] -->|Serial: THR/NMS/BRI/BLUR/MODE| B[Python Demo]
    B --> C[Image Preprocessing]
    C --> D[Faster R-CNN + FPN Detector]
    D --> E[Threshold / NMS Filtering]
    E --> F[OpenCV Visualization]
    E -->|Serial: N/S/W/P/REVIEW| A
    A --> G[LCD + LED Indicators]
```

## Repository Structure

```text
blood-cell-detection-controller/
├─ controller/
│  └─ controller.ino
├─ checkpoints/
│  ├─ best_convnext_tiny.pth
│  ├─ best_resnet50.pth
│  ├─ best_mobilenet_v3_large.pth
│  └─ best_efficientnet_b0.pth
├─ samples/
│  └─ demo.jpg
├─ main.py
├─ model_loader.py
├─ pyproject.toml
├─ uv.lock
└─ README.md
```

## Checkpoints

Model checkpoint files are not included in this repository.

The `checkpoints/` directory is excluded by `.gitignore` because trained model files are large.  
Team members should receive the checkpoint files separately.

Expected checkpoint names:

```text
checkpoints/best_convnext_tiny.pth
checkpoints/best_resnet50.pth
checkpoints/best_mobilenet_v3_large.pth
checkpoints/best_efficientnet_b0.pth
```

## Setup

This project uses `uv` for Python environment management.

### Install dependencies

```powershell
uv sync
```

If dependencies are not yet added:

```powershell
uv add torch torchvision opencv-python numpy pyserial pillow
```

### Check Arduino serial port

Close the Arduino IDE Serial Monitor before running Python.

```powershell
uv run python -m serial.tools.list_ports
```

In this setup, the Arduino port is:

```text
COM6
```

## Run Demo

### ConvNeXt-Tiny-FPN

```powershell
uv run python .\main.py --port COM6 --image .\samples\demo.jpg --model convnext_tiny
```

### ResNet50-FPN

```powershell
uv run python .\main.py --port COM6 --image .\samples\demo.jpg --model resnet50
```

### MobileNetV3-Large-FPN

```powershell
uv run python .\main.py --port COM6 --image .\samples\demo.jpg --model mobilenet_v3_large
```

### EfficientNet-B0-FPN

```powershell
uv run python .\main.py --port COM6 --image .\samples\demo.jpg --model efficientnet_b0
```

## Controls

| Input | Effect |
|---|---|
| Potentiometer 1 | Changes confidence threshold |
| Potentiometer 2 | Changes NMS IoU threshold |
| Potentiometer 3 | Changes brightness in Robustness Mode |
| Potentiometer 4 | Changes blur strength in Robustness Mode |
| Slide switch | Toggles Fast Mode / Robustness Mode |
| Keyboard `r` | Force rerun inference |
| Keyboard `q` | Quit demo |

## Demo Meaning

The controller demonstrates how detection output changes under different post-processing and image-quality conditions.

- Lower confidence threshold shows more candidate boxes.
- Higher confidence threshold keeps only high-confidence detections.
- Lower NMS threshold removes overlapping boxes more aggressively.
- Brightness and blur controls simulate image quality changes.
- LCD and LEDs show class-level detection status in real time.

This makes the model behavior easier to understand than a static prediction screenshot.

## Notes

This project is an educational prototype.  
It is not a medical device and should not be used for clinical diagnosis.

## Git Commands

```powershell
git add .
git commit -m "Add Arduino-controlled blood cell detection demo"
git branch -M main
git remote add origin https://github.com/Role-Roll/blood-cell-detection-controller.git
git push -u origin main
```