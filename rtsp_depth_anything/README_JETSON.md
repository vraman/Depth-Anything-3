# Depth-Anything-3 RTSP Processing for Jetson AGX

Real-time depth estimation from RTSP camera feeds, optimized for NVIDIA Jetson devices.

## ✅ Quick Start

```bash
# Run with default settings (DA3-SMALL model)
python3 rtsp_depth_processor_jetson.py rtsp://192.168.1.100:554/stream

# With authentication
python3 rtsp_depth_processor_jetson.py rtsp://admin:password@192.168.1.100:554/stream

# Save video output
python3 rtsp_depth_processor_jetson.py rtsp://YOUR_IP:554/stream --save-video

# Better FPS: process every 3rd frame
python3 rtsp_depth_processor_jetson.py rtsp://YOUR_IP:554/stream --skip-frames 2

# Faster processing: resize input to 50%
python3 rtsp_depth_processor_jetson.py rtsp://YOUR_IP:554/stream --resize 0.5
```

## 🎯 Performance on Jetson

| Configuration | Expected FPS | Use Case |
|--------------|--------------|----------|
| DA3-SMALL, full res | 5-10 FPS | Best quality |
| DA3-SMALL, --resize 0.5 | 10-15 FPS | Balanced |
| DA3-SMALL, --skip-frames 2 | 10-15 FPS | Balanced (every 3rd frame) |
| DA3-SMALL, --resize 0.5 --skip-frames 2 | 15-20 FPS | Maximum speed |

**Recommendation:** Start with `--skip-frames 1` (process every other frame) for good balance.

## 📱 Common RTSP URLs

Replace with your camera's credentials:

```bash
# Generic IP camera
rtsp://192.168.1.100:554/stream

# Hikvision
rtsp://admin:password@192.168.1.100:554/Streaming/Channels/101

# Dahua / Amcrest
rtsp://admin:password@192.168.1.100:554/cam/realmonitor?channel=1&subtype=0

# Reolink
rtsp://admin:password@192.168.1.100:554/h264Preview_01_main

# Axis
rtsp://192.168.1.100:554/axis-media/media.amp
```

## 🎮 Keyboard Controls

While the display window is active:
- **'q'**: Quit application
- **'s'**: Save snapshot of current frame
- **'p'**: Print current stats to console

## 💡 Usage Examples

### Basic Live View
```bash
python3 rtsp_depth_processor_jetson.py rtsp://192.168.1.100:554/stream
```

### Record Session
```bash
python3 rtsp_depth_processor_jetson.py rtsp://192.168.1.100:554/stream \
    --save-video \
    --save-frames
```

### Headless Mode (No Display)
Perfect for running as a background service:
```bash
python3 rtsp_depth_processor_jetson.py rtsp://192.168.1.100:554/stream \
    --no-display \
    --save-video
```

### Maximum Performance
```bash
python3 rtsp_depth_processor_jetson.py rtsp://192.168.1.100:554/stream \
    --resize 0.5 \
    --skip-frames 2
```

### Process Limited Duration
```bash
# Process 300 frames then stop
python3 rtsp_depth_processor_jetson.py rtsp://192.168.1.100:554/stream \
    --max-frames 300 \
    --save-video
```

## 📂 Output Files

All outputs are saved to the `output/` directory:

- **depth_output_TIMESTAMP.mp4**: Recorded video (side-by-side original and depth)
- **frame_XXXXXX.png**: Periodic frame saves (every 100 frames if `--save-frames`)
- **snapshot_TIMESTAMP.png**: Manual snapshots (press 's')

## 🔧 Troubleshooting

### Can't Connect to RTSP Stream
```bash
# Test with ffplay first
ffplay rtsp://192.168.1.100:554/stream

# Or VLC: Media → Open Network Stream
```

### Low FPS
1. **Use skip-frames**: `--skip-frames 2` (process every 3rd frame)
2. **Resize input**: `--resize 0.5` (half resolution, 4x faster)
3. **Lower camera resolution** in camera settings
4. **Check camera encoding**: H.264 is faster than H.265

### CUDA Out of Memory
```bash
# Use smaller model
python3 rtsp_depth_processor_jetson.py rtsp://YOUR_IP:554/stream \
    --model depth-anything/DA3-SMALL

# Resize input frames
python3 rtsp_depth_processor_jetson.py rtsp://YOUR_IP:554/stream \
    --resize 0.5
```

### Stream Drops/Reconnects
The script automatically reconnects if the stream drops. If it happens frequently:
- Check network stability
- Reduce camera bitrate
- Use wired ethernet instead of WiFi
- Lower camera FPS setting

## 🎓 Advanced Usage

### Run as Background Service
```bash
# Using nohup
nohup python3 rtsp_depth_processor_jetson.py rtsp://YOUR_IP:554/stream \
    --no-display --save-video > depth_processor.log 2>&1 &

# Check it's running
ps aux | grep rtsp_depth

# Stop it
pkill -f rtsp_depth_processor
```

### Monitor GPU Usage
```bash
# In another terminal, watch GPU usage
watch -n 1 tegrastats
```

### Test Different Models
```bash
# Small (80M params) - Default, recommended
python3 rtsp_depth_processor_jetson.py rtsp://YOUR_IP:554/stream --model depth-anything/DA3-SMALL

# Base (120M params) - Better quality, slower
python3 rtsp_depth_processor_jetson.py rtsp://YOUR_IP:554/stream --model depth-anything/DA3-BASE
```

## 📊 Understanding the Output

The display shows:
- **Left side**: Original camera feed
- **Right side**: Depth map visualization
  - **Red/Orange**: Closer objects
  - **Blue/Purple**: Farther objects
  - **Color intensity**: Confidence/distance

On-screen stats:
- **FPS**: Processing frames per second
- **Inference**: Model inference time in milliseconds
- **Frames**: Total processed frames
- **Depth**: Min-max depth range in meters

## 🔗 Integration Ideas

Once running, you can:
1. **Export depth data** for robotics applications
2. **Trigger alerts** when objects get too close
3. **Create 3D maps** by combining multiple views
4. **Track objects** in 3D space
5. **SLAM/navigation** for autonomous systems

## 📝 Notes

- The script automatically handles reconnections if the stream drops
- XFORMERS is automatically disabled for Jetson compatibility
- First run will download the model (~300MB for SMALL)
- GPU memory usage: ~2GB for DA3-SMALL, ~4GB for DA3-BASE
- Tested on Jetson AGX with JetPack 6.0

## 🆘 Get Help

```bash
# Show all options
python3 rtsp_depth_processor_jetson.py --help
```

---

**Ready to process your camera feed? Start with:**
```bash
python3 rtsp_depth_processor_jetson.py rtsp://YOUR_CAMERA_IP:554/stream --skip-frames 1
```
