# ROS2-SG-VLN: Zero-Shot Hierarchical Vision-Language Navigation on Consumer GPU

A zero-shot, end-to-end **Vision-Language Navigation (VLN)** stack running in real time on a **single consumer RTX 3060 (12GB VRAM)**, built with a **hybrid C++17 / Python ROS 2 Humble multi-package architecture**, **Nav2**, **vLLM (`Qwen2.5-VL-3B-Instruct-AWQ`)**, and a **TensorRT FP16 Hybrid Open-Vocabulary 3D Semantic Mapper (`YOLO-World`)**.

Designed for **Zero-Shot Unseen Environments** (building both geometric and 3D semantic maps from scratch during exploration) with strongly typed ROS 2 interfaces (`vln_interfaces`) and clean hardware abstraction for seamless transfer from Gazebo simulation to real quadruped/humanoid robots (e.g., Unitree Go2 / G1, DeepRobotics M20).

## Demo (Zero-Shot Unseen Multi-Room VLN, 3× Speed)
https://github.com/user-attachments/assets/147363ea-4ed8-444f-8647-a9cdb3524fbe

## System Architecture (Three-Scale Dual-System VLN)

```mermaid
flowchart LR
    subgraph Sim["Simulation / Robot Hardware (REP-105)"]
        RGBD["RGB-D Camera (640x480, 83deg FOV, 0.75m)"]
        LIDAR["LiDAR + Odometry + TF2"]
        NAV2["SLAM Toolbox + ROS 2 Nav2 (20Hz)"]
    end

    subgraph Sys1["System 1: C++17 rclcpp + TensorRT FP16"]
        YOLO["Hybrid YOLO-World Server (3.35ms TRT / PyTorch Fallback)"]
        MAPPER["C++17 vln_semantic_mapper (Keep-Alive CURL + nth_element + Wall-Raycast)"]
    end

    subgraph Sys2["System 2: Python ROS 2 + vLLM AWQ"]
        VLLM["vLLM Qwen2.5-VL-3B-AWQ (Marlin + FA2 + XGrammar JSON Schema)"]
        PLANNER["vln_planner (VLMClient + FrontierExplorer + Active Look-Around)"]
    end

    RGBD --> MAPPER
    LIDAR --> NAV2
    MAPPER <-->|"HTTP Keep-Alive (/detect, /health)"| YOLO
    MAPPER -->|"vln_interfaces/SemanticSceneGraph (TransientLocal)"| PLANNER
    PLANNER -->|"/semantic_map/set_vocab (vln_interfaces/SetVocab)"| MAPPER
    NAV2 -->|"/map OccupancyGrid"| MAPPER
    NAV2 -->|"/map OccupancyGrid"| PLANNER
    PLANNER <-->|"OpenAI API (/v1/models, JSON Schema)"| VLLM
    PLANNER -->|"NavigateToPose / Active Rotate"| NAV2
```

## Workspace Structure

```text
vln_nav_ws/
├── src/
│   ├── vln_interfaces/          # Strongly typed ROS 2 messages, services & actions (.msg / .srv / .action)
│   ├── vln_semantic_mapper/     # High-frequency C++17 3D semantic mapper (rclcpp + TF2 + libcurl)
│   ├── vln_planner/             # Modular Python neuro-symbolic VLN planner
│   │   └── vln_planner/
│   │       ├── vlm_client.py        # Pure Python vLLM + XGrammar JSON Schema client
│   │       ├── frontier_explorer.py # Pure geometric NBV frontier & neuro-symbolic scoring
│   │       └── planner_node.py      # ROS 2 orchestrator (NavigateToInstruction ActionServer + Nav2 + SetVocab)
│   └── vln_bringup/             # Unified ROS 2 bringup, configs, models & RViz presets
│       ├── launch/
│       │   ├── sim_world.launch.py  # Gazebo Small House + RGB-D robot spawn
│       │   └── vln_system.launch.py # One-command staggered launch for full stack
│       ├── config/
│       │   ├── nav2_params.yaml     # Tuned Nav2 + SLAM parameters
│       │   └── vln_params.yaml      # Externalized mapper/planner, auto-discovery & Sim-to-Real topic/TF params
│       ├── models/                  # Custom TurtleBot3 Waffle RGB-D Gazebo/URDF description
│       └── rviz/vln_viz.rviz        # RViz2 visualization preset
├── ai_services/                 # Isolated Conda (vln_ai) perception server & TRT benchmark
└── worlds/                      # aws-robomaker-small-house-world Git Submodule (with COLCON_IGNORE)
```

## Key Features
- **Hybrid C++17 / Python Multi-Package ROS 2 Design**: Offloads the high-frequency RGB-D synchronization, `tf2` pose locking, median depth extraction, `/map` raycasting, and 3D scene graph fusion into **C++17 (`vln_semantic_mapper`)**, while keeping the low-frequency VLM reasoning and Nav2 state machine cleanly modularized in **Python (`vln_planner`)**.
- **Strongly Typed ROS 2 Interfaces & Action Control (`vln_interfaces`)**: Communicates 3D scene graphs over `TransientLocal + Reliable` QoS (`SemanticObject.msg` / `SemanticSceneGraph.msg`, preserving map state across planner restarts), exposes `NavigateToInstruction.action` (`/vln/navigate`) with live step `Feedback`, `Result`, and `ReentrantCallbackGroup` + three-point emergency-stop `Cancel` (canceling active Nav2 goals and halting `/cmd_vel` rotation), dynamically updates open-vocabulary classes via `SetVocab.srv` (`/semantic_map/set_vocab`), and resets the map via `std_srvs/Trigger` (`/semantic_map/reset`).
- **Decoupled, Self-Healing Microservice Architecture & Sim-to-Real Portability**: Completely isolates ROS 2 Humble (system C++17 / Python 3.10) from PyTorch/vLLM/TensorRT (`vln_ai` Conda env) via persistent HTTP Keep-Alive (`libcurl` / `requests.Session`). Features `vlm_model: "auto"` lazy discovery (`GET /v1/models`) with `404` hot-switch recovery, `perception_server.py` `GET /health` + C++ 3s edge-triggered heartbeat watchdog + `classes: "auto"` single-source-of-truth vocabulary sync, and fully parameterized topics/TF frames (`rgb_topic`, `depth_topic`, `camera_info_topic`, `map_topic`, `cmd_vel_topic`, `map_frame`, `base_frame`) for zero-code real-robot transfer.
- **Hybrid TensorRT FP16 + Dynamic Open-Vocabulary Perception**: Runs static household vocabulary at **298.7 FPS (3.35 ms)** on TensorRT FP16 while transparently falling back to dynamic PyTorch `YOLO-World` for arbitrary out-of-vocabulary queries.
- **Neuro-Symbolic Planning, Strict Constrained Decoding & Blind Verification**: Uses vLLM XGrammar `json_schema` to parse instructions into dynamic vocabularies, filters through-wall projections via `/map` raycasting, explores unknown rooms via reachability-verified NBV frontier splitting, and mitigates 3B VLM confirmation bias via `0° / +25° / -25°` active look-around + two-step blind verification.

## Benchmarks (Single RTX 3060 12GB)

### 1. Perception Frontend Acceleration (`yolov8s-worldv2`, 640×480, 100 runs)
| Backend | Precision | Mean Latency (ms) | P95 Latency (ms) | Throughput (FPS) | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: |
| PyTorch | FP32 | 15.08 | 21.06 | 66.3 | 1.00× |
| PyTorch | FP16 | 10.00 | 15.07 | 100.0 | 1.51× |
| **TensorRT** | **FP16** | **3.35** | **5.36** | **298.7** | **4.50×** |

### 2. C++17 `vln_semantic_mapper` Runtime Latency (End-to-End 640×480 RGB-D)
- **HTTP + TensorRT Round-Trip** (`libcurl` Keep-Alive + JPEG + TRT FP16 inference): **~6.2–11.4 ms**
- **Pure C++17 3D Post-Processing** (`std::nth_element` median depth + pinhole unprojection + `tf2::doTransform` + `/map` wall-raycast + scene graph fusion): **~0.13–0.65 ms**

### 3. End-to-End VLM & VRAM Budget (Concurrent Sim + Perception + vLLM)
- **VLM Engine**: `vLLM 0.24.0` serving `Qwen2.5-VL-3B-Instruct-AWQ` (AutoAWQ Marlin Kernel + FlashAttention-2 + Prefix Caching)
- **VLM Latency**: ~0.4–0.6 s (Instruction Parsing) / ~1.0–1.6 s (Visual Verification & Frontier Selection)
- **Total VRAM Footprint**: ~9.5–10.5 GiB / 12 GiB (Gazebo RGB-D + RViz2 + TensorRT YOLO-World + vLLM AWQ running concurrently)

## Prerequisites & Environment Setup

> **Architecture Note**: To completely avoid dependency conflicts between ROS 2 Humble (system C++17 / Python 3.10 / `cv_bridge`) and PyTorch/vLLM/TensorRT, this project strictly separates the **ROS 2 System Environment** and the **AI Microservices Conda Environment (`vln_ai`)**.

### Tested Environment
- **OS**: Ubuntu 22.04 LTS
- **ROS**: ROS 2 Humble (`ros-humble-desktop-full`)
- **GPU**: NVIDIA RTX 3060 (12 GB VRAM), CUDA 12.9
- **Inference Stack**: `torch==2.11.0+cu129`, `vllm==0.24.0`, `ultralytics`, `tensorrt`

### 1. ROS 2 Humble & C++17 Build Dependencies (System Terminal — No Conda)
```bash
sudo apt update
sudo apt install -y \
  python3-colcon-common-extensions \
  libcurl4-openssl-dev \
  nlohmann-json3-dev \
  libopencv-dev \
  ros-humble-navigation2 \
  ros-humble-nav2-bringup \
  ros-humble-slam-toolbox \
  ros-humble-gazebo-ros-pkgs \
  ros-humble-turtlebot3-gazebo \
  ros-humble-turtlebot3-description \
  ros-humble-cv-bridge \
  ros-humble-message-filters \
  ros-humble-tf2-geometry-msgs \
  python3-requests

# (Optional) Xbox 360 joystick teleoperation
sudo apt install -y ros-humble-joy ros-humble-teleop-twist-joy joystick
```

### 2. Isolated AI Microservices Environment (`vln_ai` Conda Env)
```bash
# 1. Create Conda env and isolate it from ROS 2 PYTHONPATH & ~/.local packages
conda create -n vln_ai python=3.10 -y
conda activate vln_ai
conda env config vars set PYTHONPATH="" PYTHONNOUSERSITE=1
conda deactivate && conda activate vln_ai

# 2. Install vLLM + matched PyTorch (CUDA 12.9 wheels)
# (If your host uses CUDA 13.0+, you can run `pip install vllm` directly.)
pip install vllm==0.24.0 \
  --extra-index-url https://wheels.vllm.ai/0.24.0/cu129/ \
  --extra-index-url https://download.pytorch.org/whl/cu129

# 3. Install YOLO-World, FastAPI, and TensorRT export dependencies
pip install ultralytics fastapi uvicorn opencv-python pillow python-multipart \
            tensorrt onnx onnxslim onnxruntime-gpu

# 4. Verify all GPU backends coexist cleanly
python -c "import torch, ultralytics, vllm, tensorrt; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'vllm:', vllm.__version__)"
```

### 3. Network & Mirror Tips (Optional)
- If downloading `Qwen/Qwen2.5-VL-3B-Instruct-AWQ` from Hugging Face is slow, set `export HF_ENDPOINT=https://hf-mirror.com` before running `vllm serve`.
- `vln_bringup/launch/sim_world.launch.py` automatically sets `GAZEBO_MODEL_DATABASE_URI=""` and appends the local `aws-robomaker-small-house-world/models` path so Gazebo launches offline in seconds.

## Quick Start

### 1. Clone with Submodule (`aws-robomaker-small-house-world`)
```bash
git clone --recursive https://github.com/GeeniTiming/vln_nav_ws.git
cd vln_nav_ws
```

### 2. Build the ROS 2 Workspace (System Terminal, No Conda)
```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --cmake-args -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
source install/setup.bash
```

### 3. Launch AI Microservices (Independent Conda Env `vln_ai`)
```bash
# Terminal 1: vLLM (Port 8080)
conda activate vln_ai
vllm serve Qwen/Qwen2.5-VL-3B-Instruct-AWQ \
  --port 8080 --dtype half --max-model-len 2048 --max-num-seqs 2 \
  --gpu-memory-utilization 0.50 --enforce-eager --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 1, "video": 0}'

# Terminal 2: Hybrid TensorRT/PyTorch Perception Server (Port 8001)
conda activate vln_ai
cd ai_services
python3 benchmark_perception.py  # One-time TensorRT FP16 engine build
uvicorn perception_server:app --host 127.0.0.1 --port 8001
```

### 4. Launch ROS 2 Humble Simulation & VLN Stack (System Terminal, No Conda)

#### Option A (Recommended): One-Command Bringup
```bash
source install/setup.bash
ros2 launch vln_bringup vln_system.launch.py
# Optional flags: use_rviz:=false | use_sim:=false (for real-robot deployment)
```

#### Option B: Step-by-Step Modular Launch (for Debugging Individual Terminals)
```bash
# Terminal 3: Gazebo Small House + Custom RGB-D Robot (0.75m height, 83deg FOV)
source install/setup.bash
ros2 launch vln_bringup sim_world.launch.py

# Terminal 4: SLAM Toolbox + Nav2
source install/setup.bash
ros2 launch nav2_bringup bringup_launch.py \
  use_sim_time:=True slam:=True map:=none \
  params_file:=$(ros2 pkg prefix vln_bringup)/share/vln_bringup/config/nav2_params.yaml

# Terminal 5: RViz2
source install/setup.bash
rviz2 -d $(ros2 pkg prefix vln_bringup)/share/vln_bringup/rviz/vln_viz.rviz --ros-args -p use_sim_time:=true

# Terminal 6: C++17 3D Semantic Mapper
source install/setup.bash
ros2 run vln_semantic_mapper semantic_mapper_node \
  --ros-args --params-file $(ros2 pkg prefix vln_bringup)/share/vln_bringup/config/vln_params.yaml

# Terminal 7: Modular Python Neuro-Symbolic VLN Planner
source install/setup.bash
ros2 run vln_planner vln_planner_node \
  --ros-args --params-file $(ros2 pkg prefix vln_bringup)/share/vln_bringup/config/vln_params.yaml
```

### 5. Inspect Scene Graph & Call Mapper Services
```bash
# Inspect typed 3D scene graph messages
ros2 topic echo /semantic_map/scene_graph --once

# Dynamically switch open-vocabulary detection classes
ros2 service call /semantic_map/set_vocab vln_interfaces/srv/SetVocab "{classes: ['sofa', 'chair', 'dining table']}"

# Clear the 3D semantic map and RViz markers
ros2 service call /semantic_map/reset std_srvs/srv/Trigger "{}"
```

### 6. Send Open-Vocabulary Natural Language Instructions

#### Option 1 (Recommended): ROS 2 Action with Live Feedback & `Ctrl+C` Cancel
```bash
ros2 action send_goal /vln/navigate vln_interfaces/action/NavigateToInstruction \
  "{instruction: '去客厅白色沙发旁边'}" --feedback

ros2 action send_goal /vln/navigate vln_interfaces/action/NavigateToInstruction \
  "{instruction: '向前探索，找到带四把椅子的长方形餐桌'}" --feedback
```

#### Option 2: Quick CLI / Backward-Compatible Topic
```bash
ros2 topic pub --once /vln/instruction std_msgs/msg/String "{data: '向前探索，找到带四把椅子的长方形餐桌'}"
ros2 topic pub --once /vln/instruction std_msgs/msg/String "{data: '去客厅白色沙发旁边'}"
```
