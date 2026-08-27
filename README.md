# ResQVision

**GPU-Accelerated Multimodal Situational Awareness Prototype**

ResQVision is an academic engineering prototype that combines **Computer Vision, ResQBand-style physiological telemetry, Scaled Dot-Product Attention, and CUDA GPU acceleration** into one situational-awareness pipeline.

The main idea is simple:

> **Detect people visually, combine visual and physiological features, compare entities using Attention, and accelerate the heavy matrix operations on the GPU.**

---

## System Concept

```text
Camera / UAV
     |
     v
Person Detection
     |
     +------------------------+
                              |
ResQBand-style Telemetry      |
HR / SpO2 / Motion / Temp     |
     |                        |
     +-----------+------------+
                 |
                 v
          Multimodal Fusion
                 |
                 v
        Linear Projection
            8 -> 64
                 |
                 v
          Q, K and V
                 |
                 v
   Scaled Dot-Product Attention
                 |
                 v
          Priority Ranking
                 |
                 v
       ResQVision Dashboard
```

The project focuses on two engineering goals:

1. Building an end-to-end multimodal prototype.
2. Studying how CUDA and GPU memory optimization can accelerate Attention computation.

> **Important:** The medical-style values and priority scores in this prototype are for academic demonstration only and are not clinically validated diagnostic thresholds.

---

# Visual Detection Demo

## Input Scene

The system receives an image containing multiple visible people at different positions and scales.

<p align="center">
  <img src="https://raw.githubusercontent.com/toreniv/ResQVision/main/input_scene.png" width="90%" alt="Input scene before ResQVision processing">
</p>

## Detection and Fusion Result

After processing, each detected entity receives an ID and a visual bounding box. The prototype then combines the visual information with ResQBand-style telemetry and displays contextual status information.

<p align="center">
  <img src="https://raw.githubusercontent.com/toreniv/ResQVision/main/detection_result.png" width="90%" alt="ResQVision detection result">
</p>

In this example:

- Green bounding boxes represent entities currently marked as **OK**.
- Red bounding boxes represent entities marked as **WOUNDED** by the prototype logic.
- Each detected person receives a unique entity ID such as `S-01`, `S-02`, etc.
- Detection confidence is displayed directly on the scene.

The displayed status is part of the academic fusion and ranking demonstration and is not a medical diagnosis.

---

# Interactive ResQVision Dashboard

The complete pipeline is integrated into an interactive dashboard.

<p align="center">
  <img src="https://raw.githubusercontent.com/toreniv/ResQVision/main/resqvision_dashboard.png" width="100%" alt="ResQVision live dashboard">
</p>

The dashboard combines:

- Image and camera input
- YOLO person detection
- Detection confidence
- Entity identification
- ResQBand-style telemetry
- HR and SpO2 data
- Priority / risk visualization
- Confirmed and candidate detections
- Detection model selection
- Scene-adaptive detection
- Multimodal fusion status

---

# Multimodal Feature Representation

For each detected person, the prototype creates a feature vector from physiological and visual information.

A simplified representation is:

$$
x_i = [HR,\ SpO_2,\ Motion,\ Temperature,\ Confidence,\ Area,\ X,\ Y]
$$

For all detected entities:

$$
X =
\begin{bmatrix}
x_1 \\
x_2 \\
\vdots \\
x_N
\end{bmatrix}
$$

### Physiological features

- Heart rate
- SpO2
- Motion
- Temperature

### Computer Vision features

- Detection confidence
- Bounding-box area
- Relative X position
- Relative Y position

---

# Linear Projection

Each entity initially contains **8 input features**. Instead of simply duplicating those values, the project applies a **Linear Projection** that transforms the 8-dimensional input into a 64-dimensional representation.

Conceptually:

$$
X_8 \rightarrow X_{64}
$$

From this representation, the system creates the Query, Key, and Value matrices:

$$
Q = XW_Q
$$

$$
K = XW_K
$$

$$
V = XW_V
$$

where:

- **Q - Query** represents what each entity is comparing against.
- **K - Key** provides the representation used for similarity comparison.
- **V - Value** contains the information that is eventually weighted and combined.

---

# Scaled Dot-Product Attention

The main GPU computation implements:

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V
$$

The calculation is divided into four major stages.

## 1. Score Matrix

$$
S = QK^T
$$

The Query vectors are compared with the Key vectors to calculate relationships between entities.

## 2. Scaling

$$
S_{scaled}=\frac{S}{\sqrt{d}}
$$

Scaling prevents dot-product values from growing excessively as the vector dimension increases.

## 3. Stable Softmax

For each row:

$$
m_i=\max_j S_{ij}
$$

and:

$$
P_{ij}=\frac{e^{S_{ij}-m_i}}{\sum_k e^{S_{ik}-m_i}}
$$

Softmax converts the scores into normalized attention weights.

## 4. Attention Output

$$
O = PV
$$

The attention weights determine how strongly information from each Value vector contributes to the final output.

---

# CUDA Implementation

The project compares three implementations.

## CPU Naive

A sequential CPU reference implementation used for:

- Correctness validation
- Baseline runtime measurement
- GPU speedup calculation

## CUDA Basic

The first GPU version uses CUDA kernels for the major Attention stages:

- $QK^T$
- Scaling
- Softmax
- $PV$

For the matrix-multiplication stages, CUDA threads compute output matrix elements in parallel.

```text
Output Matrix
       |
       +--> Thread 0 computes an output element
       +--> Thread 1 computes another element
       +--> Thread 2 computes another element
       +--> ...
```

## CUDA Tiled

The optimized implementation uses **Shared Memory Tiling**.

Without tiling, many threads repeatedly read matrix values from Global Memory:

```text
Global Memory
     |
     v
Repeated Reads
     |
     v
CUDA Threads
```

With tiling, reusable matrix sections are first loaded into Shared Memory:

```text
Global Memory
     |
     v
Shared Memory Tile
     |
     +--> Thread
     +--> Thread
     +--> Thread
     +--> Thread
```

Main configuration:

```text
TILE = 16
16 x 16 = 256 threads per block
```

This reduces repeated Global Memory access and improves data reuse.

The asymptotic complexity remains:

$$
O(N^2d)
$$

but the GPU hardware is used more efficiently.

---

# Engineering Evidence

The dashboard contains a dedicated engineering view that explains the CUDA implementation and memory flow.

<p align="center">
  <img src="https://raw.githubusercontent.com/toreniv/ResQVision/main/engineering_evidence.png" width="100%" alt="ResQVision CUDA engineering evidence">
</p>

The view includes:

- Scaled Dot-Product Attention equation
- Score matrix computation
- Scaling
- Stable Softmax
- Attention output
- Operational system flow
- CUDA Grid, Block and Thread mapping
- Host-to-Device memory movement
- Global Memory
- Shared Memory
- Registers
- Device-to-Host result flow

A typical 2D CUDA thread mapping is:

```cpp
row = blockIdx.y * blockDim.y + threadIdx.y;
col = blockIdx.x * blockDim.x + threadIdx.x;
```

This allows different threads to calculate different output elements while executing the same CUDA kernel.

---

# CUDA Memory Hierarchy

A major part of the optimization is deciding where data is stored and reused.

```text
Host RAM
   |
   | cudaMemcpy
   v
GPU Global Memory
   |
   v
Shared Memory
   |
   v
Registers
   |
   v
CUDA Computation
```

### Global Memory

- Large device memory
- Accessible across the GPU
- Relatively high latency

### Shared Memory

- Much faster than Global Memory
- Shared by threads inside the same block
- Used by the tiled implementation for data reuse

### Registers

- Private to each thread
- Very fast
- Used for temporary computation values

The tiled implementation focuses on reducing expensive Global Memory traffic by reusing data from Shared Memory.

---

# CUDA Performance

The project contains an integrated benchmark comparing the CPU and GPU implementations.

<p align="center">
  <img src="https://raw.githubusercontent.com/toreniv/ResQVision/main/cuda_performance.png" width="100%" alt="ResQVision CUDA performance dashboard">
</p>

The captured benchmark was executed on an **NVIDIA Tesla T4**.

## Benchmark Configuration

$$
N \in \{128,256,512,768,1024\}, \qquad d=64
$$

Compared implementations:

- CPU Naive
- CUDA Basic
- CUDA Tiled

## Example Results

| N | CPU | CUDA Basic | CUDA Tiled | Tiled Speedup |
|---:|---:|---:|---:|---:|
| 128 | 2.54 ms | 0.11 ms | 0.07 ms | 38.93x |
| 256 | 9.87 ms | 0.30 ms | 0.11 ms | 89.25x |
| 512 | 40.58 ms | 1.05 ms | 0.31 ms | 129.98x |
| 768 | 79.85 ms | 2.26 ms | 0.61 ms | 130.65x |
| 1024 | 142.56 ms | 3.99 ms | 1.07 ms | 133.50x |

The benchmark also reports:

```text
GPU: Tesla T4

CUDA Basic: 67.26 GFLOPS
CUDA Tiled: 251.38 GFLOPS

Basic Correctness: PASS
Tiled Correctness: PASS

RMSE Basic: 1.39e-8
RMSE Tiled: 1.39e-8
```

The results show that GPU acceleration becomes more beneficial as the workload grows, while Shared Memory Tiling provides a further performance improvement by increasing data reuse.

---

# Speedup

GPU speedup is calculated as:

$$
\mathrm{Speedup}=\frac{T_{CPU}}{T_{GPU}}
$$

For the largest captured benchmark:

$$
\mathrm{Speedup}_{N=1024}\approx133.5\times
$$

for the CUDA Tiled implementation compared with the CPU reference.

---

# Correctness Validation

Performance is measured together with numerical correctness.

## Maximum Absolute Error

$$
E_{max}=\max_i\left|y_i^{CPU}-y_i^{GPU}\right|
$$

## Root Mean Square Error

$$
RMSE=\sqrt{\frac{1}{M}\sum_i\left(y_i^{CPU}-y_i^{GPU}\right)^2}
$$

Both GPU implementations pass the correctness comparison against the CPU reference in the captured benchmark.

Small floating-point differences are expected because CPU and GPU operations may execute in different orders.

---

# Why GPU?

Attention is dominated by matrix operations such as:

$$
QK^T
$$

These contain many similar multiply-accumulate operations that can be distributed across many CUDA threads.

A CPU is optimized primarily for low-latency execution of a smaller number of complex instruction streams. A GPU is optimized for high-throughput execution of a very large number of parallel threads.

That makes Attention and matrix multiplication natural workloads for GPU acceleration.

---

# CUDA Execution Model

The implementation follows the CUDA hierarchy:

```text
Grid
 |
 +-- Block
 |    |
 |    +-- Warp
 |         |
 |         +-- Threads
 |
 +-- Block
      |
      +-- Warp
           |
           +-- Threads
```

- A **Thread** is the basic CUDA execution unit from the programmer's perspective.
- Threads are grouped into **Blocks**.
- Blocks form a **Grid**.
- At the hardware scheduling level, threads execute in groups of **32**, called **Warps**.
- Threads inside the same block can cooperate using Shared Memory.

---

# Computer Vision Pipeline

ResQVision integrates a YOLO-based detection backend.

```text
Image / Camera
      |
      v
     YOLO
      |
      v
Person Bounding Boxes
      |
      v
Visual Features
      |
      v
Multimodal Fusion
```

The dashboard supports:

- Image upload
- Camera input
- Person detection
- Detection-confidence thresholds
- Multiple YOLO model options
- Scene-adaptive detection
- Confirmed and candidate entities

---

# Scene-Adaptive Detection

For closer or simpler scenes, the system can operate on the full frame:

```text
Full Frame
    |
    v
YOLO Detection
```

For scenes containing smaller or more distant people, the pipeline can use overlapping image tiles to improve recall:

```text
Full Frame
    |
    v
Scene Analysis
    |
    v
Overlapping Tiles
    |
    v
YOLO Detection
    |
    v
Duplicate Removal
```

Duplicate detections can be compared using overlap metrics such as Intersection over Union and Intersection over Minimum:

$$
IoM=\frac{Area(A\cap B)}{\min(Area(A),Area(B))}
$$

---

# Priority Ranking

The prototype combines physiological-style risk with contextual Attention information.

Conceptually:

$$
Risk_i=0.75R_{phys,i}+0.25R_{attn,i}
$$

This ranking exists to demonstrate multimodal processing and GPU-accelerated system architecture. It is not intended to represent a clinically validated triage algorithm.

---

# Repository Structure

```text
ResQVision/
|
|-- README.md
|-- resqvision_merged.py
|-- ResQVision_Wounded_Detection.ipynb
|-- input_scene.png
|-- detection_result.png
|-- resqvision_dashboard.png
|-- cuda_performance.png
`-- engineering_evidence.png
```

---

# Main Files

## `resqvision_merged.py`

Contains the integrated implementation, including:

- CUDA source code
- CPU reference implementation
- CUDA Basic implementation
- CUDA Shared-Memory Tiled implementation
- CUDA benchmark
- Computer Vision backend
- Multimodal fusion
- Priority ranking
- Dashboard backend and UI

## `ResQVision_Wounded_Detection.ipynb`

Notebook used for:

- Project execution
- CUDA experiments
- Benchmark execution
- Performance analysis
- Correctness analysis
- Demonstration

---

# Running in Google Colab

1. Open `ResQVision_Wounded_Detection.ipynb`.
2. Select a GPU runtime.
3. Prefer an NVIDIA T4 or another CUDA-compatible GPU.
4. Upload the required project files.
5. Run the notebook cells.
6. Execute the CUDA benchmark.
7. Start the ResQVision dashboard.

---

# Running Locally

```bash
python resqvision_merged.py
```

With a CUDA-capable NVIDIA GPU:

```text
YOLO Inference   -> GPU
Attention        -> GPU
CUDA Benchmark   -> GPU
```

Without CUDA, supported parts of the dashboard and detection pipeline can run on CPU, while the CUDA benchmark is unavailable.

---

# Technologies

- CUDA C/C++
- Python
- NVIDIA CUDA
- PyTorch
- YOLO
- Computer Vision
- Flask
- JavaScript
- HTML / CSS
- Jupyter Notebook
- Shared Memory
- GPU Parallel Computing
- Scaled Dot-Product Attention

---

# Future Directions

- Real ResQBand gateway integration
- Verified wearable-to-person identity association
- GNSS / UWB entity association
- Kernel Fusion
- Warp-level Softmax optimization
- Tensor Core / WMMA acceleration
- NVIDIA Jetson-class edge deployment

---

# Author

**Niv Toren**  
Electrical Engineering  
GPU Parallel Hardware Accelerator Project
