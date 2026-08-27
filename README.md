# ResQVision

**GPU-Accelerated Multimodal Situational Awareness Prototype**

ResQVision is an academic engineering prototype combining **Computer Vision, physiological-style telemetry, Scaled Dot-Product Attention, and CUDA GPU acceleration** into a single situational-awareness pipeline.

The project demonstrates how information from detected people and wearable-style telemetry can be fused, processed with attention, and accelerated on a GPU.

---

## System Concept

```text
Camera / UAV
     |
     v
Person Detection
     |
     +--------------------+
                          |
ResQBand-style Telemetry |
HR / SpO2 / Motion       |
     |                    |
     +---------+----------+
               |
               v
        Multimodal Fusion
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
2. Studying how CUDA and GPU memory optimization can accelerate the Attention computation.

> **Important:** The medical-style values and priority scores used in this prototype are for academic demonstration only and are not clinically validated diagnostic thresholds.

---

# Visual Detection Demo

## Input Scene

The system receives a battlefield-style scene containing multiple visible people at different positions and scales.

<p align="center">
  <img src="input_scene.png" width="90%" alt="Input scene before ResQVision processing">
</p>

---

## Detection and Fusion Result

After processing, each detected entity receives an ID and visual bounding box.

The prototype then combines the visual information with simulated ResQBand-style telemetry and displays contextual status information.

<p align="center">
  <img src="detection_result.png" width="90%" alt="ResQVision detection result">
</p>

In this example:

- Green bounding boxes represent entities currently marked as **OK**
- Red bounding boxes represent entities receiving a **WOUNDED** status in the prototype
- Each detected person receives a unique entity ID such as `S-01`, `S-02`, etc.
- Detection confidence is displayed directly on the scene

The status shown here is part of the academic fusion and ranking demonstration and is not a medical diagnosis.

---

# Interactive ResQVision Dashboard

The complete pipeline is integrated into an interactive dashboard.

<p align="center">
  <img src="resqvision_dashboard.png" width="100%" alt="ResQVision live dashboard">
</p>

The dashboard combines several parts of the system in one interface:

- Image and camera input
- YOLO person detection
- Detection confidence
- Entity identification
- ResQBand-style telemetry
- HR and SpO₂ data
- Priority / risk visualization
- Confirmed and candidate detections
- Detection model selection
- Scene-adaptive detection
- Multimodal fusion status
- Recommended-action visualization

The example dashboard detects **8 confirmed entities** in the uploaded scene.

---

# Multimodal Feature Representation

For every detected person, the prototype creates a simplified feature vector containing physiological and visual information.

A representative input vector is:

$$
x_i =
[
HR,
SpO_2,
Motion,
Temperature,
Confidence,
Area,
X,
Y
]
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

These features allow the system to combine information from two different sources:

### ResQBand-style telemetry

- Heart rate
- SpO₂
- Motion
- Temperature

### Computer Vision

- Detection confidence
- Bounding-box area
- Relative X position
- Relative Y position

---

# Linear Projection

The original entity representation contains only a small number of features.

Before Attention, the features can be transformed into a higher-dimensional representation using a **Linear Projection**.

Conceptually:

$$
X_{8}
\rightarrow
X_{64}
$$

This converts each entity from an 8-feature representation into a richer 64-dimensional embedding.

From this representation, the system creates:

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

- **Q - Query** represents what each entity is comparing against
- **K - Key** represents the information used for similarity comparison
- **V - Value** contains the information that will eventually be weighted and combined

---

# Scaled Dot-Product Attention

The main GPU computation implements:

$$
\mathrm{Attention}(Q,K,V)
=
\mathrm{softmax}
\left(
\frac{QK^T}{\sqrt{d}}
\right)V
$$

The calculation is divided into four major stages.

## 1. Score Matrix

$$
S = QK^T
$$

The Query vectors are compared with the Key vectors to calculate relationships between entities.

---

## 2. Scaling

$$
S_{scaled}
=
\frac{S}{\sqrt{d}}
$$

Scaling prevents the dot-product values from becoming excessively large as the vector dimension increases.

---

## 3. Stable Softmax

For each row:

$$
m_i = \max_j S_{ij}
$$

and:

$$
P_{ij}
=
\frac{
e^{S_{ij}-m_i}
}{
\sum_k e^{S_{ik}-m_i}
}
$$

Softmax converts the scores into normalized attention weights.

---

## 4. Attention Output

$$
O = PV
$$

The attention weights determine how strongly information from each Value vector contributes to the final output.

---

# CUDA Implementation

The project compares three implementations.

## CPU Naive

A sequential CPU reference implementation.

Its main roles are:

- Providing a correctness reference
- Measuring CPU runtime
- Calculating GPU speedup

---

## CUDA Basic

The first GPU implementation performs the Attention stages using CUDA kernels.

The main operations include:

- $QK^T$
- Scaling
- Softmax
- $PV$

For matrix multiplication, CUDA threads calculate output matrix elements in parallel.

Conceptually:

```text
Output Matrix
       |
       +--> Thread 0 computes element 0
       +--> Thread 1 computes element 1
       +--> Thread 2 computes element 2
       +--> ...
```

---

## CUDA Tiled

The optimized implementation uses **Shared Memory Tiling**.

Instead of repeatedly reading the same values from relatively slow Global Memory:

```text
Global Memory
     |
     v
Repeated Reads
     |
     v
CUDA Threads
```

the optimized version loads reusable matrix tiles into Shared Memory:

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

The main configuration is:

```text
TILE = 16

16 x 16 = 256 threads per block
```

This reduces repeated Global Memory accesses and improves data reuse.

The asymptotic computational complexity remains:

$$
O(N^2d)
$$

but the implementation uses the GPU memory hierarchy more efficiently.

---

# Engineering Evidence

The dashboard includes a dedicated engineering view explaining the CUDA implementation and data movement.

<p align="center">
  <img src="engineering_evidence.png" width="100%" alt="ResQVision CUDA engineering evidence">
</p>

This view presents:

- The complete Scaled Dot-Product Attention equation
- Score matrix calculation
- Scaling
- Stable Softmax
- Attention output
- Operational system flow
- Engineering execution flow
- Grid, Block and Thread mapping
- 2D CUDA thread organization
- Host-to-Device memory movement
- Global Memory
- Shared Memory
- Registers
- Device-to-Host result flow

The implementation uses a 2D CUDA mapping where threads identify the output element they are responsible for using their block and thread indices.

Conceptually:

```cpp
row = blockIdx.y * blockDim.y + threadIdx.y;
col = blockIdx.x * blockDim.x + threadIdx.x;
```

Each thread can therefore work on a different output element while executing the same CUDA kernel.

---

# CUDA Memory Hierarchy

A major part of the optimization is understanding where data is stored.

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
CUDA computation
```

### Global Memory

- Large
- Accessible across the GPU
- Relatively high latency

### Shared Memory

- Much faster
- Shared by threads inside the same block
- Used by the tiled implementation for data reuse

### Registers

- Private to each thread
- Very fast
- Used for temporary computation values

The optimization focuses on reducing expensive Global Memory accesses by reusing data from Shared Memory.

---

# CUDA Performance

The project contains an integrated benchmark dashboard for comparing the implementations.

<p align="center">
  <img src="cuda_performance.png" width="100%" alt="ResQVision CUDA performance dashboard">
</p>

The benchmark shown above was executed on an **NVIDIA Tesla T4**.

## Benchmark Configuration

The tested entity counts are:

$$
N \in \{128,256,512,768,1024\}
$$

with:

$$
d = 64
$$

The dashboard compares:

- CPU Naive
- CUDA Basic
- CUDA Tiled

---

## Example Benchmark Results

| N | CPU | CUDA Basic | CUDA Tiled | Tiled Speedup |
|---:|---:|---:|---:|---:|
| 128 | 2.54 ms | 0.11 ms | 0.07 ms | 38.93x |
| 256 | 9.87 ms | 0.30 ms | 0.11 ms | 89.25x |
| 512 | 40.58 ms | 1.05 ms | 0.31 ms | 129.98x |
| 768 | 79.85 ms | 2.26 ms | 0.61 ms | 130.65x |
| 1024 | 142.56 ms | 3.99 ms | 1.07 ms | 133.50x |

The benchmark screenshot reports:

```text
GPU: Tesla T4

CUDA Basic:
67.26 GFLOPS

CUDA Tiled:
251.38 GFLOPS

Basic Correctness:
PASS

Tiled Correctness:
PASS

RMSE Basic:
1.39e-8

RMSE Tiled:
1.39e-8
```

The results demonstrate that GPU acceleration becomes increasingly beneficial as the input size grows.

The tiled implementation achieves the best performance because it reduces repeated memory access and increases data reuse.

---

# Speedup

GPU speedup is calculated as:

$$
\mathrm{Speedup}
=
\frac{T_{CPU}}{T_{GPU}}
$$

For the largest benchmark in the captured test:

$$
\mathrm{Speedup}_{N=1024}
\approx 133.5\times
$$

for the CUDA Tiled implementation compared with the CPU reference.

---

# Correctness Validation

Performance alone is not sufficient.

The GPU implementation is also compared numerically against the CPU reference.

## Maximum Absolute Error

$$
E_{max}
=
\max_i
\left|
y_i^{CPU}
-
y_i^{GPU}
\right|
$$

## Root Mean Square Error

$$
RMSE
=
\sqrt{
\frac{1}{M}
\sum_i
\left(
y_i^{CPU}
-
y_i^{GPU}
\right)^2
}
$$

The captured benchmark reports correctness **PASS** for both CUDA implementations with RMSE values on the order of:

$$
10^{-8}
$$

Small differences are expected because floating-point operations may execute in different orders on CPU and GPU.

---

# Why GPU?

Attention is dominated by matrix operations.

For example:

$$
QK^T
$$

contains many independent multiply-accumulate operations.

A CPU contains a relatively small number of powerful execution cores optimized for low-latency sequential work.

A GPU contains many execution units designed for high-throughput parallel workloads.

ResQVision therefore maps independent matrix calculations across many CUDA threads.

This makes Attention a natural workload for GPU acceleration.

---

# CUDA Execution Model

The project uses the CUDA hierarchy:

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

A **Thread** is the basic CUDA execution unit from the programmer's perspective.

Threads are grouped into **Blocks**.

Blocks form a **Grid**.

At the hardware scheduling level, threads are executed in groups of **32**, called **Warps**.

Threads inside the same block can cooperate using Shared Memory.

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
Entity Information
      |
      v
Multimodal Fusion
```

The dashboard supports:

- Image upload
- Camera input
- Multiple YOLO inference options
- Detection-confidence thresholds
- Scene-adaptive detection
- Confirmed and candidate entities

---

# Scene-Adaptive Detection

The prototype can adapt its detection strategy according to the scene.

For closer or simpler scenes:

```text
Full Frame
    |
    v
YOLO Detection
```

For scenes containing smaller or distant entities, the system can use overlapping image regions to improve recall.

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

Duplicate detections can be compared using metrics such as Intersection over Union and Intersection over Minimum.

$$
IoM
=
\frac{
Area(A \cap B)
}{
\min(Area(A),Area(B))
}
$$

---

# Priority Ranking

The prototype combines physiological-style information with contextual information from the Attention mechanism.

Conceptually:

$$
Risk_i
=
0.75R_{phys,i}
+
0.25R_{attn,i}
$$

This ranking exists to demonstrate multimodal processing and system architecture.

It is not intended to represent a clinically validated triage algorithm.

---

# Repository Structure

```text
ResQVision/
│
├── README.md
├── resqvision_merged.py
├── ResQVision_Wounded_Detection.ipynb
│
├── input_scene.png
├── detection_result.png
├── resqvision_dashboard.png
├── cuda_performance.png
└── engineering_evidence.png
```

---

# Main Files

## `resqvision_merged.py`

Contains the main integrated implementation, including:

- CUDA code
- CPU reference
- CUDA Basic implementation
- CUDA Tiled implementation
- CUDA benchmark
- Computer Vision backend
- Multimodal fusion
- Priority ranking
- Dashboard backend
- Dashboard UI

---

## `ResQVision_Wounded_Detection.ipynb`

Notebook used for:

- Project execution
- CUDA experiments
- Benchmark execution
- Performance analysis
- Correctness analysis
- Development and demonstration

---

# Running in Google Colab

1. Open `ResQVision_Wounded_Detection.ipynb`
2. Select a GPU runtime
3. Prefer an NVIDIA T4 or another CUDA-compatible GPU
4. Upload the required project files
5. Run the notebook cells
6. Execute the CUDA benchmark
7. Start the ResQVision dashboard

---

# Running Locally

```bash
python resqvision_merged.py
```

When a CUDA-capable NVIDIA GPU is available:

```text
YOLO Inference     -> GPU
Attention          -> GPU
CUDA Benchmark     -> GPU
```

Without CUDA:

```text
YOLO / Dashboard   -> CPU where supported
CUDA Benchmark     -> unavailable
```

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

# Project Scope

ResQVision demonstrates the integration of:

```text
Computer Vision
       +
ResQBand-style Telemetry
       +
Multimodal Attention
       +
CUDA GPU Acceleration
       =
ResQVision
```

The project was developed as an academic GPU acceleration and system-integration prototype.

Future engineering directions include:

- Real ResQBand gateway integration
- Reliable wearable-to-person association
- GNSS / UWB entity association
- Kernel Fusion
- Warp-level Softmax optimization
- Tensor Core / WMMA acceleration
- NVIDIA Jetson deployment

---

# Author

**Niv Toren**  
Electrical Engineering  
GPU Parallel Hardware Accelerator Project