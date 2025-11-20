#!/usr/bin/env python3
"""
Web-based RTSP Depth Viewer for Jetson
Access from your MacBook via browser
"""

import os
os.environ['XFORMERS_DISABLED'] = '1'

import cv2
import torch
import numpy as np
import argparse
from datetime import datetime
import time
from pathlib import Path
from flask import Flask, Response, render_template_string
import threading

from depth_anything_3.api import DepthAnything3

app = Flask(__name__)

class DepthStreamProcessor:
    # Performance mode presets
    MODES = {
        'low-latency': {
            'buffer_flush_frames': 5,
            'jpeg_quality': 60,
            'use_udp': True,
            'description': 'Ultra-low latency (~500ms) with acceptable quality'
        },
        'balanced': {
            'buffer_flush_frames': 2,
            'jpeg_quality': 75,
            'use_udp': True,
            'description': 'Balanced latency (~400ms) and quality'
        },
        'quality': {
            'buffer_flush_frames': 0,
            'jpeg_quality': 85,
            'use_udp': False,
            'description': 'Maximum quality with higher latency (~1-2s)'
        }
    }

    def __init__(self, rtsp_url, model_name="depth-anything/DA3-SMALL", mode='low-latency'):
        self.rtsp_url = rtsp_url
        self.running = False
        self.current_frame = None
        self.fps = 0
        self.inference_time = 0
        self.frame_lock = threading.Lock()

        # Load mode configuration
        if mode not in self.MODES:
            raise ValueError(f"Invalid mode. Choose from: {list(self.MODES.keys())}")
        self.mode_config = self.MODES[mode]
        self.mode_name = mode

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"✅ Using device: {self.device}")

        # Load model
        print(f"🔄 Loading model: {model_name}...")
        self.model = DepthAnything3.from_pretrained(model_name)
        self.model = self.model.to(device=self.device)
        self.model.eval()
        print("✅ Model loaded!")

        # Enable CUDA optimizations
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            print("✅ CUDA optimizations enabled")

    def connect_stream(self):
        """Connect to RTSP stream with mode-specific settings"""
        import os

        # Configure FFmpeg options based on mode
        if self.mode_config['use_udp']:
            # UDP transport with minimal buffering for low latency
            os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;udp|fflags;nobuffer|flags;low_delay'
            transport = "UDP (low latency)"
        else:
            # TCP transport for reliability (higher latency but better quality)
            os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp'
            transport = "TCP (reliable)"

        self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)

        # Set buffer size (1 = minimal buffering)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to connect to {self.rtsp_url}")

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"✅ Connected: {width}x{height}")
        print(f"   Transport: {transport}")

    def process_stream(self, skip_frames=1):
        """Process RTSP stream in background thread"""
        self.running = True
        self.connect_stream()

        frame_count = 0
        last_time = time.time()
        fps_count = 0

        try:
            while self.running:
                # Buffer flushing based on mode configuration
                # More frames = lower latency but lower FPS
                flush_frames = self.mode_config['buffer_flush_frames']
                for _ in range(flush_frames):
                    if not self.cap.grab():
                        break

                # Retrieve and decode the latest frame
                ret, frame = self.cap.retrieve()

                if not ret or frame is None:
                    print("⚠️ Reconnecting...")
                    self.cap.release()
                    time.sleep(2)
                    self.connect_stream()
                    continue

                frame_count += 1

                # Skip frames for performance (0 = process every frame)
                if skip_frames > 0 and frame_count % (skip_frames + 1) != 0:
                    # Even when skipping, keep flushing the buffer
                    continue

                # Process frame
                start_time = time.time()
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Run inference (model already in FP16 if enabled)
                with torch.no_grad():
                    prediction = self.model.inference([frame_rgb])

                depth = prediction.depth[0]
                self.inference_time = (time.time() - start_time) * 1000  # ms

                # Visualize depth
                depth_norm = ((depth - depth.min()) / (depth.max() - depth.min()) * 255).astype(np.uint8)
                depth_colored = cv2.applyColorMap(depth_norm, cv2.COLORMAP_TURBO)
                depth_colored = cv2.resize(depth_colored, (frame.shape[1], frame.shape[0]))

                # Create side-by-side
                display = np.hstack([frame, depth_colored])

                # Add info overlay
                fps_count += 1
                elapsed = time.time() - last_time
                if elapsed > 1.0:
                    self.fps = fps_count / elapsed
                    fps_count = 0
                    last_time = time.time()

                info = [
                    f"FPS: {self.fps:.1f}",
                    f"Inference: {self.inference_time:.0f}ms",
                    f"Depth: {depth.min():.1f}-{depth.max():.1f}m"
                ]

                y = 30
                for text in info:
                    cv2.putText(display, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                               0.8, (0, 255, 0), 2)
                    y += 35

                # Update current frame
                with self.frame_lock:
                    self.current_frame = display.copy()

        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            self.cap.release()
            self.running = False

    def get_frame(self):
        """Get current frame for streaming with mode-specific encoding"""
        with self.frame_lock:
            if self.current_frame is not None:
                # JPEG quality based on mode (lower = faster encoding, higher = better quality)
                quality = self.mode_config['jpeg_quality']
                ret, jpeg = cv2.imencode('.jpg', self.current_frame,
                                        [cv2.IMWRITE_JPEG_QUALITY, quality,
                                         cv2.IMWRITE_JPEG_OPTIMIZE, 0])  # No optimization for speed
                return jpeg.tobytes()
        return None

    def stop(self):
        """Stop processing"""
        self.running = False

# Global processor
processor = None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>RTSP Depth Viewer</title>
    <style>
        body {
            margin: 0;
            padding: 20px;
            background: #1a1a1a;
            color: #fff;
            font-family: Arial, sans-serif;
            text-align: center;
        }
        h1 {
            color: #4CAF50;
            margin-bottom: 10px;
        }
        .info {
            color: #888;
            margin-bottom: 20px;
        }
        .stream-container {
            max-width: 100%;
            margin: 0 auto;
        }
        img {
            max-width: 100%;
            height: auto;
            border: 2px solid #4CAF50;
            border-radius: 8px;
        }
        .controls {
            margin-top: 20px;
        }
        button {
            background: #4CAF50;
            color: white;
            border: none;
            padding: 10px 20px;
            font-size: 16px;
            border-radius: 5px;
            cursor: pointer;
            margin: 5px;
        }
        button:hover {
            background: #45a049;
        }
        .status {
            margin-top: 10px;
            padding: 10px;
            background: #333;
            border-radius: 5px;
            display: inline-block;
        }
    </style>
</head>
<body>
    <h1>🚀 RTSP Depth Estimation Viewer</h1>
    <div class="info">
        <div>Original Feed | Depth Map</div>
        <div class="status">
            <span>Press F11 for fullscreen</span>
        </div>
    </div>

    <div class="stream-container">
        <img src="{{ url_for('video_feed') }}" alt="Depth Stream">
    </div>

    <div class="controls">
        <button onclick="location.reload()">🔄 Refresh</button>
        <button onclick="window.open('{{ url_for('snapshot') }}', '_blank')">📸 Snapshot</button>
    </div>

    <div class="info" style="margin-top: 20px;">
        <small>Running on Jetson AGX | Model: DA3-SMALL</small>
    </div>
</body>
</html>
"""

@app.route('/')
def index():
    """Main page"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    def generate():
        while True:
            frame = processor.get_frame()
            if frame is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            else:
                time.sleep(0.01)  # Small delay only if no frame available

    return Response(generate(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/snapshot')
def snapshot():
    """Save and return current snapshot"""
    frame = processor.get_frame()
    if frame is not None:
        return Response(frame, mimetype='image/jpeg')
    return "No frame available", 404

@app.route('/stats')
def stats():
    """Return current stats as JSON"""
    return {
        'fps': processor.fps,
        'inference_ms': processor.inference_time,
        'running': processor.running
    }

def main():
    parser = argparse.ArgumentParser(
        description='Web-based RTSP Depth Viewer with configurable performance modes',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Performance Modes:
  low-latency  : Ultra-low latency (~500ms) with acceptable quality
  balanced     : Balanced latency (~400ms) and quality
  quality      : Maximum quality with higher latency (~1-2s)
        """
    )
    parser.add_argument('rtsp_url', help='RTSP stream URL')
    parser.add_argument('--model', default='depth-anything/DA3-SMALL',
                       help='Model to use (default: DA3-SMALL)')
    parser.add_argument('--mode', default='low-latency',
                       choices=['low-latency', 'balanced', 'quality'],
                       help='Performance mode (default: low-latency)')
    parser.add_argument('--port', type=int, default=5000,
                       help='Web server port (default: 5000)')
    parser.add_argument('--host', default='0.0.0.0',
                       help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--skip-frames', type=int, default=0,
                       help='Skip N frames between processing (0=process all, default: 0)')

    args = parser.parse_args()

    global processor

    print("=" * 60)
    print("🌐 RTSP Depth Viewer - Jetson Optimized")
    print("=" * 60)

    # Create processor with selected mode
    processor = DepthStreamProcessor(args.rtsp_url, args.model, mode=args.mode)

    # Start processing in background thread
    processing_thread = threading.Thread(
        target=processor.process_stream,
        args=(args.skip_frames,),
        daemon=True
    )
    processing_thread.start()

    # Wait for first frame
    print("⏳ Waiting for first frame...")
    while processor.current_frame is None:
        time.sleep(0.1)

    mode_config = processor.mode_config
    print(f"\n✅ Stream ready!")
    print(f"\n⚡ Performance Mode: {args.mode.upper()}")
    print(f"   {mode_config['description']}")
    print(f"\n🔧 Active Optimizations:")
    print(f"   • Buffer flush: {mode_config['buffer_flush_frames']} frames")
    print(f"   • JPEG quality: {mode_config['jpeg_quality']}")
    print(f"   • Transport: {'UDP (low latency)' if mode_config['use_udp'] else 'TCP (reliable)'}")
    print(f"   • CUDA optimizations: enabled")
    print(f"   • cuDNN benchmark: enabled")
    print(f"   • TF32 math: enabled")
    print(f"\n📱 Access from your MacBook:")
    print(f"   http://<JETSON_IP>:{args.port}")
    print(f"\n   Example: http://10.0.0.100:{args.port}")
    print(f"\n💡 Tips:")
    print(f"   - Use --mode balanced for better quality")
    print(f"   - Use --mode quality for maximum quality")
    print(f"   - Press Ctrl+C to stop")
    print("\n" + "=" * 60 + "\n")

    # Run Flask app
    try:
        app.run(host=args.host, port=args.port, threaded=True, debug=False)
    except KeyboardInterrupt:
        print("\n\n⚠️ Shutting down...")
        processor.stop()
        print("✅ Done!")

if __name__ == '__main__':
    main()
