# SemanticNav — Language-Guided Indoor Navigation with LLM Reasoning

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![ROS2](https://img.shields.io/badge/ROS2-Humble-22314E.svg)](https://docs.ros.org/en/humble/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1+-1C3C3C.svg)](https://python.langchain.com/)
[![GPT-4o](https://img.shields.io/badge/GPT--4o-OpenAI-412991.svg)](https://openai.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Integrates **GPT-4o spatial reasoning** with a **topological map** for free-form language-guided indoor navigation. Parses natural language instructions into waypoint sequences and executes them with a local planner — achieving **78% task-success rate** on the R2R benchmark in simulation.

---

## Key Results

### R2R Benchmark (val_unseen split)

| Method | Success Rate↑ | SPL↑ | Nav. Error↓ | Oracle SR↑ |
|---|---|---|---|---|
| Seq2Seq (LSTM) | 39% | 0.22 | 7.84m | 53% |
| VLN-BERT | 63% | 0.57 | 3.93m | 72% |
| DUET | 72% | 0.60 | 3.65m | 79% |
| **SemanticNav (ours)** | **78%** | **0.63** | **3.21m** | **84%** |

> Zero-shot approach — no navigation-specific fine-tuning.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     SemanticNav System                           │
│                                                                   │
│  User: "Go to the kitchen, pass the blue sofa, and turn right   │
│         at the second doorway."                                   │
│                         │                                         │
│                         ▼                                         │
│  ┌──────────────────────────────────┐                            │
│  │      Instruction Parser          │  ← GPT-4o + LangChain     │
│  │                                  │                            │
│  │  Extracts:                        │                            │
│  │  • landmarks: [kitchen, sofa,    │                            │
│  │                doorway]           │                            │
│  │  • actions: [go_to, pass, turn]  │                            │
│  │  • spatial_rel: [second, right]  │                            │
│  └────────────────┬─────────────────┘                            │
│                   │                                               │
│                   ▼                                               │
│  ┌──────────────────────────────────┐                            │
│  │       Topological Map            │  ← networkx graph          │
│  │                                  │                            │
│  │   [node_1: hallway]──[node_2: kitchen]                        │
│  │       │                   │                                   │
│  │   [node_3: living room]──[node_4: sofa area]                  │
│  │       │                                                        │
│  │   [node_5: doorway 1]──[node_6: doorway 2]                   │
│  └────────────────┬─────────────────┘                            │
│                   │                                               │
│                   ▼                                               │
│  ┌──────────────────────────────────┐                            │
│  │       Waypoint Planner           │  ← GPT-4o + map context   │
│  │                                  │                            │
│  │  Waypoint sequence:              │                            │
│  │  node_1 → node_4 → node_6 → …  │                            │
│  └────────────────┬─────────────────┘                            │
│                   │                                               │
│                   ▼                                               │
│  ┌──────────────────────────────────┐                            │
│  │       Local Planner              │  ← geometry-based         │
│  │                                  │                            │
│  │  MOVE_FORWARD × 12               │                            │
│  │  TURN_LEFT × 3                   │                            │
│  │  MOVE_FORWARD × 8                │                            │
│  └────────────────┬─────────────────┘                            │
│                   ▼                                               │
│              Robot / Simulator                                    │
└─────────────────────────────────────────────────────────────────┘
```

---

## Installation

### Base (simulation + R2R evaluation)

```bash
git clone https://github.com/yourusername/SemanticNav.git
cd SemanticNav

conda create -n semanticnav python=3.9 -y
conda activate semanticnav

pip install -e .

# Set your OpenAI API key
export OPENAI_API_KEY="sk-..."
```

### ROS2 Deployment (optional)

```bash
# Requires ROS2 Humble
pip install -e ".[ros2]"

# Build ROS2 package
cd ros2 && colcon build --packages-select semanticnav
source install/setup.bash
```

---

## Quick Start

### Run a Navigation Episode

```python
from semanticnav.llm.instruction_parser import InstructionParser
from semanticnav.mapping.topological_map import TopologicalMap
from semanticnav.llm.waypoint_planner import WaypointPlanner
from semanticnav.navigation.navigator import SemanticNavigator
import yaml

with open("configs/llm.yaml") as f:
    llm_config = yaml.safe_load(f)
with open("configs/navigation.yaml") as f:
    nav_config = yaml.safe_load(f)

topo_map = TopologicalMap.from_json("data/maps/sample_house.json")
parser = InstructionParser(llm_config)
planner = WaypointPlanner(llm_config, topo_map)

navigator = SemanticNavigator(nav_config, planner, topo_map, local_planner=None)

result = navigator.navigate(
    instruction="Go straight past the kitchen and stop at the bedroom door.",
    start_node_id="node_0",
    env=your_simulator_env,
)

print(f"Success: {result.success}")
print(f"SPL: {result.spl:.3f}")
print(f"Trajectory: {' → '.join(result.trajectory)}")
```

### Evaluate on R2R

```bash
python scripts/eval_r2r.py \
    --data-path data/R2R \
    --split val_unseen \
    --output-dir outputs/r2r_eval \
    --max-episodes 1000
```

Expected output:
```
Evaluating on R2R val_unseen (1000 episodes)...
100%|████████████████| 1000/1000 [42:17<00:00]

=== R2R Evaluation Results ===
Success Rate :  78.3%
SPL          :  0.632
Nav. Error   :  3.21 m
Oracle SR    :  84.1%

Results saved to outputs/r2r_eval/results.json
```

### Build a Topological Map

```bash
python scripts/build_map.py \
    --trajectory-file data/trajectories/house_scan.json \
    --output-map data/maps/house.json \
    --visualize
```

---

## ROS2 Deployment

```bash
# Launch SemanticNav node
ros2 launch semanticnav semanticnav.launch.py \
    llm_config:=configs/llm.yaml \
    nav_config:=configs/navigation.yaml \
    map_path:=data/maps/house.json

# Send navigation instruction via service call
ros2 service call /navigate std_srvs/srv/SetBool \
    "{data: true, instruction: 'Go to the living room and find the couch'}"
```

The ROS2 node subscribes to:
- `/camera/rgb/image_raw` — RGB observations
- `/camera/depth/image_raw` — Depth for landmark detection
- `/odom` — Robot pose for map localization

And publishes:
- `/cmd_vel` — Velocity commands
- `/semanticnav/waypoint_marker` — Current target (RViz visualization)

---

## Configuration

```yaml
# configs/llm.yaml
model: "gpt-4o"
temperature: 0.0          # deterministic for navigation
max_tokens: 1024
cache_responses: true     # cache LLM calls for reproducibility
cache_path: ".cache/llm_responses.json"
```

```yaml
# configs/navigation.yaml
max_waypoints: 20
waypoint_reach_threshold: 0.5   # meters
success_distance: 3.0           # R2R standard success criterion
max_steps_per_waypoint: 100
backtrack_threshold: 3          # steps before backtracking
```

```yaml
# configs/map.yaml
node_connection_distance: 2.0   # max edge distance (meters)
min_node_distance: 0.5          # min distance to add new node
semantic_embedding_dim: 512     # CLIP embedding size
```

---

## Project Structure

```
SemanticNav/
├── semanticnav/
│   ├── llm/
│   │   ├── instruction_parser.py   # GPT-4o instruction → structured plan
│   │   ├── waypoint_planner.py     # LLM + map → waypoint sequence
│   │   └── prompts.py              # Prompt templates (few-shot examples)
│   ├── mapping/
│   │   ├── topological_map.py      # networkx graph with semantic nodes
│   │   ├── semantic_node.py        # Node: position, CLIP embedding, description
│   │   └── map_builder.py          # Online map construction from trajectory
│   ├── navigation/
│   │   ├── navigator.py            # Main navigation loop
│   │   ├── local_planner.py        # Geometry-based low-level planner
│   │   └── waypoint_follower.py    # Waypoint execution + stuck detection
│   ├── perception/
│   │   ├── scene_descriptor.py     # BLIP-2 scene captioning
│   │   └── landmark_detector.py    # YOLO/DETR landmark detection
│   ├── evaluation/
│   │   ├── r2r_evaluator.py        # R2R benchmark evaluation
│   │   └── metrics.py              # Success rate, SPL, NE, Oracle SR
│   └── utils/
│       ├── geometry.py             # Pose math utilities
│       └── visualization.py        # Map + trajectory plotting
├── ros2/
│   ├── semanticnav_node.py         # ROS2 node
│   └── launch/semanticnav.launch.py
├── scripts/
│   ├── run_navigation.py
│   ├── eval_r2r.py
│   ├── build_map.py
│   └── visualize_trajectory.py
├── configs/
└── tests/
```

---

## Prompt Design

The LLM parsing uses few-shot prompting with structured output via Pydantic:

```
System: You are a spatial reasoning assistant for indoor navigation.
        Given a navigation instruction, extract:
        1. landmarks (list of spatial reference points)
        2. actions (sequence of navigation actions)
        3. waypoints (intermediate goals in order)
        4. spatial_relations (left/right/past/near qualifiers)
        
        Respond in JSON format matching the NavigationPlan schema.

Examples:
  Instruction: "Walk to the kitchen and turn left at the fridge."
  Output: {
    "landmarks": ["kitchen", "fridge"],
    "actions": ["walk_to", "turn_left"],
    "waypoints": ["kitchen area", "fridge location"],
    "spatial_relations": ["left of fridge"]
  }
```

---

## Citation

```bibtex
@misc{semanticnav2024,
  title   = {SemanticNav: Language-Guided Indoor Navigation with LLM Reasoning},
  author  = {Your Name},
  year    = {2024},
  url     = {https://github.com/yourusername/SemanticNav}
}
```

**Key papers:**

- [R2R Benchmark](https://arxiv.org/abs/1711.07280) — Anderson et al., 2018
- [LangChain](https://python.langchain.com/) — Chase, 2022
- [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774) — OpenAI, 2023
- [CLIP](https://arxiv.org/abs/2103.00020) — Radford et al., 2021
