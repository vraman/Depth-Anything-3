# Depth-Anything-3 RTSP Setup Guide

## 📋 Overview

This guide will help you set up Depth-Anything-3 to process your RTSP camera feed on your MacBook with MPS acceleration.

## 🖥️ Hardware Recommendations

### MacBook (MPS) - Recommended for Starting
- **Pros**: Easy setup, MPS acceleration available, good for prototyping
- **Best models**: DA3-SMALL or DA3-BASE (good balance of speed/quality)
- **Expected FPS**: 5-15 FPS depending on model and resolution

### Jetson AGX - For Production/Higher Performance
- **Pros**: Better sustained performance, can handle larger models
- **Best models**: DA3-BASE or DA3-LARGE
- **Expected FPS**: 10-30+ FPS with optimization
- **When to use**: If MacBook performance is insufficient or for deployment

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Mac/Linux
# or: venv\Scripts\activate  # On Windows

# Clone and install Depth-Anything-3
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
cd Depth-Anything-3

# Install all features
pip install -e ".[all]"

# Install additional dependencies for RTSP
pip install opencv-python opencv-contrib-python

# Verify PyTorch MPS support
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
```

### 2. Test Your RTSP Stream

First, verify your RTSP feed works:

```bash
# Test RTSP connection with ffplay (if you have ffmpeg)
ffplay rtsp://YOUR_CAMERA_IP:554/stream

# Or use VLC media player: File → Open Network Stream
```

Common RTSP URLs:
- Generic: `rtsp://192.168.1.100:554/stream`
- Hikvision: `rtsp://username:password@192.168.1.100:554/Streaming/Channels/101`
- Dahua: `rtsp://username:password@192.168.1.100:554/cam/realmonitor?channel=1&subtype=0`
- Axis: `rtsp://192.168.1.100:554/axis-media/media.amp`

### 3. Run Depth Estimation

```bash
# Basic usage - live display only
python rtsp_depth_processor.py rtsp://YOUR_CAMERA_IP:554/stream

# With video recording
python rtsp_depth_processor.py rtsp://YOUR_CAMERA_IP:554/stream --save-video

# Use smaller model for better performance
python rtsp_depth_processor.py rtsp://YOUR_CAMERA_IP:554/stream --model depth-anything/DA3-SMALL

# Process every other frame (2x faster)
python rtsp_depth_processor.py rtsp://YOUR_CAMERA_IP:554/stream --skip-frames 1

# Headless mode (no display, just save video)
python rtsp_depth_processor.py rtsp://YOUR_CAMERA_IP:554/stream --no-display --save-video

# Save individual frames periodically
python rtsp_depth_processor.py rtsp://YOUR_CAMERA_IP:554/stream --save-frames
```

### 4. Keyboard Controls (when display is shown)

- **'q'**: Quit the application
- **'s'**: Save snapshot of current frame

## 🎛️ Model Selection Guide

| Model | Size | Speed on MPS | Quality | Recommendation |
|-------|------|--------------|---------|----------------|
| DA3-SMALL | 80M | ~15-20 FPS | Good | Start here for real-time |
| DA3-BASE | 120M | ~10-15 FPS | Better | Best balance |
| DA3-LARGE | 350M | ~5-8 FPS | Best | If quality > speed |
| DA3-GIANT | 1.15B | ~2-4 FPS | Excellent | High-end only |

## 🔧 Optimization Tips

### For MacBook (MPS)

1. **Reduce Resolution**: Pre-process frames to lower resolution
```python
# In the script, before inference:
frame_resized = cv2.resize(frame, (640, 480))
```

2. **Skip Frames**: Process every Nth frame
```bash
python rtsp_depth_processor.py rtsp://... --skip-frames 2  # Process every 3rd frame
```

3. **Use Smaller Model**: Start with DA3-SMALL
```bash
python rtsp_depth_processor.py rtsp://... --model depth-anything/DA3-SMALL
```

4. **Close Other Apps**: Free up system resources

### For Jetson AGX

If you move to Jetson later:

1. **Install JetPack** (includes CUDA toolkit)
2. **Install PyTorch for Jetson**:
```bash
# Follow: https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
```

3. **Use TensorRT** for optimization (advanced):
```bash
# Convert model to TensorRT for 2-3x speedup
pip install torch2trt
```

## 📊 Output Formats

The script produces:
- **Live display**: Side-by-side original and depth view
- **Video output**: MP4 file with both views (if `--save-video`)
- **Frame snapshots**: Individual PNG files (if `--save-frames` or press 's')

Output structure:
```
output/
├── depth_output_20250115_143022.mp4  # Video recording
├── frame_000030.png                   # Periodic frames
├── frame_000060.png
└── snapshot_20250115_143045.png      # Manual snapshots
```

## 🔍 Advanced: Multi-View Processing

Depth-Anything-3 can also do multi-view depth estimation (better quality):

```python
from depth_anything_3.api import DepthAnything3
import torch

model = DepthAnything3.from_pretrained("depth-anything/DA3-BASE")
model = model.to(device=torch.device("mps"))

# Process multiple frames together for better consistency
frames = [frame1, frame2, frame3]  # List of RGB images
prediction = model.inference(frames)

# Get consistent depth maps
depths = prediction.depth  # [N, H, W]
# Get camera poses
poses = prediction.extrinsics  # [N, 3, 4]
```

## 🐛 Troubleshooting

### "Failed to open RTSP stream"
- Check IP address and port
- Verify credentials if required
- Test with VLC or ffplay first
- Check firewall settings

### Low FPS / Lag
- Use smaller model (DA3-SMALL)
- Skip frames with `--skip-frames`
- Lower input resolution
- Close other applications

### MPS Not Available
```bash
# Check PyTorch version
pip install --upgrade torch torchvision

# If still issues, install nightly build
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cpu
```

### Out of Memory
- Use DA3-SMALL model
- Process lower resolution frames
- Close other applications
- Consider Jetson AGX for more VRAM

## 🎯 Next Steps

1. **Start Simple**: Test with DA3-SMALL and default settings
2. **Optimize**: Adjust model size and frame skip based on performance
3. **Experiment**: Try different colormaps (edit COLORMAP_INFERNO in script)
4. **Integrate**: Export depth maps for your downstream applications

## 📚 Additional Resources

- [Depth-Anything-3 Paper](https://arxiv.org/abs/2511.10647)
- [Project Page](https://depth-anything-3.github.io)
- [GitHub Repository](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [Hugging Face Demo](https://huggingface.co/spaces/depth-anything/Depth-Anything-3)

## 💡 Use Cases

- **Robotics**: Obstacle detection and navigation
- **AR/VR**: Scene understanding
- **Surveillance**: 3D scene monitoring
- **Content Creation**: Depth-based effects
- **3D Reconstruction**: Building 3D models from video

---

Need help? Check the script with `python rtsp_depth_processor.py --help`
