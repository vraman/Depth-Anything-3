# Depth-Anything-3 Examples

Real-time depth estimation examples for RTSP camera streams.

## Quick Start

### CLI Tool (Simple)

```bash
# Install dependencies
pip install opencv-python

# Run with auto-detected settings
python rtsp_depth_cli.py rtsp://your-camera-ip:554/stream

# With authentication
python rtsp_depth_cli.py rtsp://user:pass@camera-ip:554/stream

# Save video output
python rtsp_depth_cli.py rtsp://camera/stream --save-video --output-dir ./output
```

### Web Viewer (Full Featured)

```bash
# Install additional dependencies
pip install flask

# Run web server
python rtsp_depth_webapp.py --rtsp rtsp://camera/stream --port 5000

# Open browser to http://localhost:5000
```

## Examples Overview

| File | Lines | Features |
|------|-------|----------|
| `rtsp_depth_cli.py` | ~250 | CLI, side-by-side view, video saving |
| `rtsp_depth_webapp.py` | ~3000 | Web UI, 3D point cloud, Gaussian Splat rendering |

## Platform Support

Both examples auto-detect the best available device:

- **NVIDIA Jetson** (CUDA) - Full support, tested on AGX Orin
- **NVIDIA GPU** (CUDA) - Full support
- **Apple Silicon** (MPS) - Supported, may need smaller models
- **CPU** - Supported but slow

## Model Selection

| Model | Size | Speed | Quality | Recommended For |
|-------|------|-------|---------|-----------------|
| `DA3-SMALL` | 80M | Fast | Good | Jetson, real-time |
| `DA3-BASE` | 120M | Medium | Better | Balanced |
| `DA3-LARGE` | 300M | Slow | Best | High quality |
| `DA3METRIC-LARGE` | 300M | Slow | Best | Metric depth (meters) |

## CLI Options

```
python rtsp_depth_cli.py --help

Options:
  rtsp_url              RTSP stream URL (required)
  --model MODEL         Model name (auto-selected if not specified)
  --output-dir DIR      Output directory (default: output)
  --save-video          Save output video
  --no-display          Headless mode (no GUI)
  --skip-frames N       Process every Nth frame
  --max-frames N        Stop after N frames
  --resize FACTOR       Resize input (0.5 = half size, faster)
```

## Keyboard Controls (CLI)

- `q` - Quit
- `s` - Save snapshot

## Common RTSP URL Formats

| Camera Brand | URL Format |
|--------------|------------|
| Generic | `rtsp://ip:554/stream` |
| Hikvision | `rtsp://user:pass@ip:554/Streaming/Channels/101` |
| Dahua/Amcrest | `rtsp://user:pass@ip:554/cam/realmonitor?channel=1&subtype=0` |
| Reolink | `rtsp://user:pass@ip:554/h264Preview_01_main` |
| Axis | `rtsp://ip:554/axis-media/media.amp` |
| Ubiquiti | `rtsp://ip:7447/stream` |

## Troubleshooting

### RTSP Connection Issues

```bash
# Test RTSP URL with ffplay first
ffplay rtsp://camera-ip:554/stream

# Or use VLC: Media → Open Network Stream
```

### Jetson Specific

See [docs/INSTALL_JETSON.md](../docs/INSTALL_JETSON.md) for Jetson setup instructions.

```bash
# Disable xformers if you get errors
export XFORMERS_DISABLED=1
```

### Memory Issues

```bash
# Use smaller model
python rtsp_depth_cli.py rtsp://... --model depth-anything/DA3-SMALL

# Reduce input resolution
python rtsp_depth_cli.py rtsp://... --resize 0.5

# Skip frames
python rtsp_depth_cli.py rtsp://... --skip-frames 2
```
