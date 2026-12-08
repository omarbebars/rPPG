# 🫀 Real-Time rPPG Heart Rate Monitor

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Mesh-orange)
![SciPy](https://img.shields.io/badge/SciPy-DSP-red)

A non-contact, real-time heart rate estimation system using **Remote Photoplethysmography (rPPG)**. This application analyzes subtle color variations in facial skin video to extract the pulse signal, implementing both standard **Green-Channel** analysis and the robust **CHROM** algorithm for motion artifact rejection.

> **Portfolio Context:** Designed to demonstrate the intersection of **Computer Vision**, **Digital Signal Processing (DSP)**, and **Software Architecture**.

---

## 📸 Demo

![Application Screenshot](./assets/demo_screenshot.png)

---

## 🚀 Key Features

* **Real-Time Tracking:** Utilizes **MediaPipe FaceMesh** for robust ROI (Region of Interest) tracking on the forehead and both cheeks, including temporal smoothing to reduce jitter noise.
* **Dual Algorithms:**
    * **Green Channel:** Standard intensity analysis (high signal strength, sensitive to motion).
    * **CHROM:** Chrominance-based method that mathematically combines RGB channels to cancel out specular reflection and motion artifacts.
* **Signal Processing Pipeline:**
    * **Sliding Window Analysis:** Continuous estimation using a FIFO buffer (10-second window).
    * **Filtering:** Detrending followed by a 4th-order Butterworth Bandpass Filter (0.67Hz - 3.33Hz, i.e. 40-200 BPM).
    * **Spectral Analysis:** Heart rate extraction using Fast Fourier Transform (FFT).
* **Motion Rejection:** Automated heuristic to discard frames with sudden lighting/movement shifts.
* **Live Visualization:** Custom high-performance plotting module (OpenCV-based) to visualize raw vs. processed signals in real-time.

---

## 🧠 Methodology & Physics

### 1. The Principle (rPPG)
Blood contains hemoglobin, which absorbs light. As the heart pumps (systole), blood volume in facial tissue increases, causing a minute decrease in reflected light intensity. During relaxation (diastole), volume decreases, and intensity increases. This system detects these sub-pixel color changes invisible to the naked eye.

### 2. Algorithms Implemented

#### **Method A: Green Channel**
The Green channel (approx. 530nm) offers the strongest modulation for hemoglobin absorption.
* *Process:* Extract mean Green value $\rightarrow$ Detrend $\rightarrow$ Bandpass Filter $\rightarrow$ FFT.
* *Limitation:* Highly susceptible to lighting changes and "specular reflection" (skin shine).

#### **Method B: CHROM (Chrominance-Based)**
A robust algorithm designed to mitigate motion noise. It assumes specular reflection is "white" (affects R, G, B equally) while the pulse affects them differently.
* *Logic:* It normalizes each RGB channel by its mean, projects them into two orthogonal components ($X$ and $Y$), bandpass-filters both, then combines them using a standard deviation ratio ($\alpha$) to cancel noise.
* $$Signal = X - \alpha Y$$

---

## 🛠️ Software Architecture

The project follows a modular, object-oriented design pattern to ensure scalability and separation of concerns:

| Module | Responsibility |
| :--- | :--- |
| **`app.py`** | **Controller:** Manages the main loop, sliding window logic, and coordinates modules. |
| **`camera.py`** | **Hardware Abstraction:** Handles webcam initialization and frame capture. |
| **`roi.py`** | **Computer Vision:** Encapsulates MediaPipe logic: averages skin colour over forehead + both cheeks (landmark convex-hull masks), with **Exponential Moving Average** smoothing of landmark positions. |
| **`rppg_algorithms.py`** | **DSP Engine:** Contains stateless static methods for filtering (Butterworth), math (CHROM), and analysis (FFT). |
| **`plotter.py`** | **Visualization:** Handles signal normalization and drawing of the real-time scrolling graphs using OpenCV primitives. |

---

## ▶️ Getting Started

Requires Python 3.12 and a webcam.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

**Controls:** `q` quit · `r` start/stop recording per-frame region colours to `recordings/*.csv`

Switch between methods with `METHOD = "CHROM"` / `"GREEN"` in `app.py`.

**Self-check** (synthetic 72 BPM pulse with lighting flicker and frame-time jitter):

```bash
python rppg_algorithms.py
```

For best results: sit still, light your face from the front, and avoid flickering LED/fluorescent light.
