# RTSP Depth Viewer for Jetson

Real-time depth estimation from RTSP camera streams, optimized for NVIDIA Jetson devices.

## Features

- **Web-based viewer**: Access from any device on your network via browser
- **Real-time depth estimation**: Using Depth-Anything-3 models
- **Configurable performance modes**: Balance between latency and quality
- **CUDA acceleration**: Optimized for Jetson GPU
- **Low-latency streaming**: Multiple optimization strategies

## Performance Modes

### Low-Latency Mode (default)
- **Latency**: ~500-700ms
- **FPS**: ~3-4 FPS
- **Use case**: Real-time monitoring, robotics, interactive applications
- **Settings**:
  - Buffer flush: 5 frames (~167ms at 30fps)
  - JPEG quality: 60
  - Transport: UDP (minimal buffering)

### Balanced Mode
- **Latency**: ~400-500ms
- **FPS**: ~4-5 FPS
- **Use case**: General purpose with good quality
- **Settings**:
  - Buffer flush: 2 frames (~67ms at 30fps)
  - JPEG quality: 75
  - Transport: UDP

### Quality Mode
- **Latency**: ~1-2 seconds
- **FPS**: ~6 FPS
- **Use case**: Recording, analysis where quality matters more than latency
- **Settings**:
  - Buffer flush: 0 frames (no skipping)
  - JPEG quality: 85
  - Transport: TCP (reliable)

## Usage

### Basic Usage (Low-Latency Mode)
```bash
python3 rtsp_depth_webapp.py rtsp://username:password@camera-ip:554/stream1
```

### Balanced Mode
```bash
python3 rtsp_depth_webapp.py rtsp://camera-ip/stream1 --mode balanced
```

### Quality Mode
```bash
python3 rtsp_depth_webapp.py rtsp://camera-ip/stream1 --mode quality
```

### All Options
```bash
python3 rtsp_depth_webapp.py rtsp://camera-ip/stream1 \
  --mode low-latency \
  --model depth-anything/DA3-SMALL \
  --port 5000 \
  --skip-frames 0
```

## Optimization Details

### Why FPS Goes Down in Low-Latency Mode

The relationship between latency and FPS is a **trade-off**:

**Without buffer flushing (Quality Mode):**
- Camera streams at 30 FPS
- We process every frame (or every Nth frame with skip-frames)
- Latency: Network buffer + camera buffer + processing = 1-2 seconds
- FPS: ~6 FPS (limited by inference time ~190ms)

**With buffer flushing (Low-Latency Mode):**
- We **discard** 5 old frames before processing the latest one
- This ensures we're always processing the most recent frame
- Time spent: Flush 5 frames (~167ms) + Process 1 frame (~190ms) = ~357ms per cycle
- Effective FPS: 1000ms / 357ms = ~2.8 FPS
- Latency: Much lower because we skip old buffered frames

**The Math:**
```
Quality Mode (0 frame flush):
- Processing time: 190ms
- FPS: 5.26 (1000/190)
- Latency: 1-2 seconds (old frames in buffer)

Low-Latency Mode (5 frame flush at 30fps camera):
- Flush time: 5 * (1000/30) = 167ms
- Processing time: 190ms
- Total cycle: 357ms
- FPS: 2.8 (1000/357)
- Latency: 500-700ms (always fresh frames)
```

### Impact of Buffer Flushing

Buffer flushing uses `cv2.VideoCapture.grab()` to **discard frames without decoding them**:

1. **Without flushing (0 frames)**:
   - You process whatever frame is next in the buffer
   - That frame might be 1-2 seconds old due to network/camera buffering
   - Result: High latency, but high FPS

2. **With flushing (5 frames)**:
   - You throw away 5 old frames (very fast, ~167ms total)
   - You process the 6th frame, which is much more recent
   - Result: Low latency, but lower FPS (because you're skipping frames)

3. **The sweet spot (2 frames - Balanced Mode)**:
   - Flush 2 frames (~67ms)
   - Process time: 190ms
   - Total: 257ms per cycle
   - FPS: ~3.9 FPS
   - Latency: ~400-500ms

### CUDA Optimizations

1. **cuDNN Benchmark Mode**
   ```python
   torch.backends.cudnn.benchmark = True
   ```
   - Auto-tunes cuDNN convolution algorithms for your specific input size
   - First few iterations are slower (benchmarking)
   - Subsequent iterations are faster (uses cached optimal algorithm)
   - Benefit: ~5-10% speedup after warmup

2. **TF32 (TensorFloat-32)**
   ```python
   torch.backends.cuda.matmul.allow_tf32 = True
   ```
   - Uses TF32 format for matrix multiplications (on Ampere+ GPUs)
   - 19-bit precision instead of 23-bit (FP32)
   - Benefit: ~2x speedup on compatible operations
   - Negligible accuracy loss for deep learning

3. **CUDA Graphs** (future optimization)
   - Could reduce kernel launch overhead
   - Requires static computation graph
   - Potential 10-20% speedup

### Network Optimizations

1. **UDP Transport**
   ```
   rtsp_transport;udp|fflags;nobuffer|flags;low_delay
   ```
   - **UDP**: No TCP handshaking, lower latency (but can drop packets)
   - **nobuffer**: Disables FFmpeg's internal buffering
   - **low_delay**: Prioritizes low latency over throughput
   - Benefit: ~200-500ms latency reduction

2. **TCP Transport** (Quality Mode)
   ```
   rtsp_transport;tcp
   ```
   - Reliable delivery, no packet loss
   - Higher latency due to handshaking and retransmission
   - Better for poor network conditions

### Encoding Optimizations

1. **JPEG Quality**
   - Quality 60: Faster encoding (~5-10ms), slightly lower quality
   - Quality 85: Slower encoding (~15-20ms), better quality
   - For web streaming, quality 60-75 is usually sufficient

2. **JPEG Optimization Disabled**
   ```python
   cv2.IMWRITE_JPEG_OPTIMIZE, 0
   ```
   - Skips Huffman table optimization
   - Faster encoding (~2-5ms savings)
   - Slightly larger file size

## Architecture

```
RTSP Camera (30 FPS)
    ↓
OpenCV VideoCapture (UDP/TCP)
    ↓
Buffer Flushing (grab() N frames)
    ↓
Frame Decode (retrieve())
    ↓
Depth Inference (CUDA, ~190ms)
    ↓
Visualization (colormap, overlay)
    ↓
JPEG Encoding (quality-dependent)
    ↓
Flask MJPEG Stream
    ↓
Browser (http://jetson-ip:5000)
```

## Latency Breakdown

**Low-Latency Mode (~500-700ms total):**
- Network transmission: 50-100ms
- Camera encoding: 33ms (1 frame at 30fps)
- RTSP buffering: 50-100ms (minimized with UDP + nobuffer)
- Buffer flush: 167ms (5 frames)
- Depth inference: 190ms
- JPEG encoding: 10ms
- Browser rendering: 16-33ms

**Quality Mode (~1-2 seconds total):**
- Network transmission: 50-100ms
- Camera encoding: 33ms
- RTSP buffering: 500-1000ms (TCP buffering for reliability)
- Buffer flush: 0ms
- Depth inference: 190ms
- JPEG encoding: 20ms
- Browser rendering: 16-33ms

## Troubleshooting

### High Latency
- Try `--mode low-latency`
- Check network quality (WiFi vs Ethernet)
- Reduce camera bitrate/GOP settings if possible
- Try UDP transport (default in low-latency mode)

### Low FPS
- Try `--mode quality` (no buffer flushing)
- Use smaller model: `--model depth-anything/DA3-SMALL`
- Use `--skip-frames N` to process every Nth frame

### Poor Quality
- Try `--mode quality`
- Use larger model: `--model depth-anything/DA3-BASE`
- Check camera resolution and bitrate

### Stream Drops
- Try `--mode quality` (uses TCP instead of UDP)
- Check network stability
- Reduce camera bitrate

## Requirements

- NVIDIA Jetson device (AGX, Xavier, Orin, etc.)
- JetPack 6.0+ with CUDA 12.2+
- PyTorch for Jetson
- Depth-Anything-3 installed

## License

Same as Depth-Anything-3 project.
