# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OmniVLA is an omni-modal Vision-Language-Action model for robot navigation. It builds on OpenVLA-OFT and supports multiple goal modalities: language instructions, goal images, GPS pose, and satellite imagery. The model generates waypoint trajectories for robot navigation.


## Key Commands

### Inference
```bash
# Download checkpoints first
git clone https://huggingface.co/NHirose/omnivla-original
git clone https://huggingface.co/NHirose/omnivla-finetuned-cast

# Run inference (generates trajectory visualization)
python inference/run_omnivla.py
python inference/run_omnivla_edge.py  # For OmniVLA-edge variant
```


### API Server
```bash
# Run FastAPI server
python omnivla_api_server.py --port 8000
# Or with uvicorn:
uvicorn omnivla_api_server:app --host 0.0.0.0 --port 8000
```

## Architecture

### Core Model Components
- **`prismatic/extern/hf/modeling_prismatic.py`**: OpenVLAForActionPrediction_MMNv1 - the main VLA model class extending transformers
- **`prismatic/extern/hf/configuration_prismatic.py`**: OpenVLAConfig - model configuration
- **`prismatic/extern/hf/processing_prismatic.py`**: PrismaticProcessor/PrismaticImageProcessor - input processing

### Vision Backbone
- **`prismatic/models/backbones/vision/`**: Vision encoders (SigLIP, DINOv2, CLIP variants)
- Supports fused backbones (concatenating features from multiple encoders)
- Configurable number of input images via `set_num_images_in_input()`

### Action Heads
- **`prismatic/models/action_heads.py`**:
  - `L1RegressionActionHead_idcat`: MLP-based action prediction with task ID conditioning
  - `L1RegressionDistHead`: Distance prediction head

### Projectors
- **`prismatic/models/projectors.py`**:
  - `ProprioProjector`: Projects pose/GPS state into LLM embedding space (POSE_DIM=4 → llm_dim)
  - `NoisyActionProjector`: For diffusion-based action generation

### Key Constants (`prismatic/vla/constants.py`)
- `NUM_ACTIONS_CHUNK`: 8 (predicts 8 waypoints)
- `ACTION_DIM`: 4 (x, y, cos(theta), sin(theta))
- `POSE_DIM`: 4 (goal pose in local frame)
- Normalization: BOUNDS_Q99 (quantile-based normalization to [-1, 1])

### Multi-Modal Goal Conditioning
The model supports 9 modality combinations via `modality_id` tensor:
- 0: satellite only
- 1: pose + satellite
- 2: satellite + image
- 3: all modalities
- 4: pose only
- 5: pose + image
- 6: image only
- 7: language only
- 8: language + pose


## Important Files

- **Inference**: `inference/run_omnivla.py` - modality flags (pose_goal, satellite, image_goal, lan_prompt) at line ~570
- **API Server**: `omnivla_api_server.py` - FastAPI endpoints for robot integration

## Model Checkpoint Paths

Checkpoints are loaded based on `vla_path` and `resume_step`:
- `omnivla-original`: resume_step=120000 (paper version)
- `omnivla-original-balance`: resume_step=285000 (balanced LeLaN)
- `omnivla-finetuned-cast`: resume_step=210000 (CAST fine-tuned)

Checkpoint files follow pattern: `{module_name}--{step}_checkpoint.pt` for pose_projector, action_head.

## Coordinate Convention

Generated trajectories use robot coordinate frame: X is forward, Y is left. Waypoints are normalized by `metric_waypoint_spacing` (default 0.1m for inference, 0.125m for training).