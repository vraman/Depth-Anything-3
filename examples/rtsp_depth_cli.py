#!/usr/bin/env python3
"""
RTSP Depth Estimation CLI using Depth-Anything-3

Cross-platform CLI tool for real-time depth estimation from RTSP streams.
Supports NVIDIA Jetson (CUDA), Apple Silicon (MPS), and x86 (CUDA/CPU).

Usage:
    python rtsp_depth_cli.py rtsp://camera-ip:554/stream
    python rtsp_depth_cli.py rtsp://user:pass@camera-ip:554/stream --model DA3-BASE
"""

import os
import sys
from pathlib import Path

# Add src to path for local development
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "src"))

# Disable xformers for Jetson compatibility
os.environ.setdefault('XFORMERS_DISABLED', '1')

import cv2
import torch
import numpy as np
import argparse
from datetime import datetime
import time
from pathlib import Path

from depth_anything_3.api import DepthAnything3


def get_device():
    """Auto-detect best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Using CUDA GPU: {gpu_name}")
        return device
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS (Metal Performance Shaders)")
        return device
    else:
        print("Using CPU (will be slower)")
        return torch.device("cpu")


class RTSPDepthProcessor:
    """Real-time depth estimation from RTSP streams."""

    # Model recommendations by platform
    MODEL_RECOMMENDATIONS = {
        "cuda": "depth-anything/DA3METRIC-LARGE",  # Jetson/x86 CUDA
        "mps": "depth-anything/DA3-BASE",           # Apple Silicon
        "cpu": "depth-anything/DA3-SMALL",          # CPU fallback
    }

    def __init__(self, rtsp_url: str, model_name: str = None, output_dir: str = "output"):
        """
        Initialize RTSP Depth Processor.

        Args:
            rtsp_url: RTSP stream URL
            model_name: Model to use (auto-selected if None)
            output_dir: Directory for saving outputs
        """
        self.rtsp_url = rtsp_url
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Auto-detect device
        self.device = get_device()

        # Auto-select model if not specified
        if model_name is None:
            model_name = self.MODEL_RECOMMENDATIONS.get(
                self.device.type, "depth-anything/DA3-SMALL"
            )
            print(f"Auto-selected model: {model_name}")

        # Load model
        print(f"Loading model: {model_name}...")
        self.model = DepthAnything3.from_pretrained(model_name)
        self.model = self.model.to(device=self.device)
        self.model.eval()
        print("Model loaded successfully")

        # Enable CUDA optimizations
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            if hasattr(torch.backends.cuda, 'matmul'):
                torch.backends.cuda.matmul.allow_tf32 = True

        # Stats tracking
        self.frame_count = 0
        self.fps = 0
        self.last_time = time.time()
        self.inference_times = []

    def connect_rtsp(self):
        """Connect to RTSP stream."""
        print(f"Connecting to: {self.rtsp_url}")

        # Use FFMPEG backend for better RTSP support
        self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open RTSP stream: {self.rtsp_url}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_stream = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"Connected: {self.width}x{self.height} @ {fps_stream:.1f} FPS")

    def process_frame(self, frame):
        """Process a single frame through depth estimation."""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        start_time = time.time()
        with torch.no_grad():
            prediction = self.model.inference([frame_rgb])
        inference_time = time.time() - start_time

        self.inference_times.append(inference_time)
        if len(self.inference_times) > 30:
            self.inference_times.pop(0)

        # Get depth map
        depth = prediction.depth[0]  # [H, W]

        # Normalize for visualization
        depth_normalized = ((depth - depth.min()) / (depth.max() - depth.min() + 1e-8) * 255).astype(np.uint8)
        depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_TURBO)
        depth_colored = cv2.resize(depth_colored, (frame_rgb.shape[1], frame_rgb.shape[0]))

        return depth, depth_colored, inference_time

    def update_fps(self):
        """Update FPS counter."""
        self.frame_count += 1
        current_time = time.time()
        elapsed = current_time - self.last_time

        if elapsed > 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.last_time = current_time

    def run(self, show_display=True, save_video=False, skip_frames=0,
            max_frames=None, resize_factor=1.0):
        """
        Run depth estimation on RTSP stream.

        Args:
            show_display: Show live visualization window
            save_video: Save output as video file
            skip_frames: Process every Nth frame (0 = all)
            max_frames: Stop after N frames (None = unlimited)
            resize_factor: Resize input (0.5 = half size)
        """
        self.connect_rtsp()

        video_writer = None
        if save_video:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_path = self.output_dir / f"depth_{timestamp}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_width = int(self.width * resize_factor)
            output_height = int(self.height * resize_factor)
            video_writer = cv2.VideoWriter(
                str(video_path), fourcc, 10, (output_width * 2, output_height)
            )
            print(f"Saving video to: {video_path}")

        frame_num = 0
        processed_frames = 0

        try:
            print("\nProcessing stream... Press 'q' to quit, 's' to snapshot")

            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read frame, reconnecting...")
                    self.cap.release()
                    time.sleep(2)
                    self.connect_rtsp()
                    continue

                frame_num += 1
                if skip_frames > 0 and frame_num % (skip_frames + 1) != 0:
                    continue

                if resize_factor != 1.0:
                    frame = cv2.resize(frame, None, fx=resize_factor, fy=resize_factor)

                depth, depth_colored, inf_time = self.process_frame(frame)
                processed_frames += 1
                self.update_fps()

                # Create side-by-side display
                display_frame = np.hstack([frame, depth_colored])

                # Add overlay
                avg_time = np.mean(self.inference_times) if self.inference_times else 0
                info = [
                    f"FPS: {self.fps:.1f}",
                    f"Inference: {avg_time*1000:.0f}ms",
                    f"Depth: {depth.min():.2f}-{depth.max():.2f}m"
                ]
                for i, text in enumerate(info):
                    cv2.putText(display_frame, text, (10, 30 + i*25),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                if video_writer:
                    video_writer.write(display_frame)

                if show_display:
                    cv2.imshow('Depth-Anything-3 RTSP (RGB | Depth)', display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('s'):
                        snapshot_path = self.output_dir / f"snapshot_{datetime.now():%Y%m%d_%H%M%S}.png"
                        cv2.imwrite(str(snapshot_path), display_frame)
                        print(f"Saved: {snapshot_path}")

                if max_frames and processed_frames >= max_frames:
                    break

        except KeyboardInterrupt:
            print("\nInterrupted")
        finally:
            self.cap.release()
            if video_writer:
                video_writer.release()
            cv2.destroyAllWindows()

            if self.inference_times:
                avg = np.mean(self.inference_times)
                print(f"\nStats: {processed_frames} frames, {avg*1000:.0f}ms avg ({1/avg:.1f} FPS)")


def main():
    parser = argparse.ArgumentParser(
        description="Depth-Anything-3 RTSP Depth Estimation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python rtsp_depth_cli.py rtsp://192.168.1.100:554/stream
  python rtsp_depth_cli.py rtsp://admin:pass@camera:554/stream --model DA3-BASE
  python rtsp_depth_cli.py rtsp://camera/stream --save-video --resize 0.5
        """
    )

    parser.add_argument('rtsp_url', help='RTSP stream URL')
    parser.add_argument('--model', default=None,
                       help='Model name (auto-selected if not specified)')
    parser.add_argument('--output-dir', default='output', help='Output directory')
    parser.add_argument('--save-video', action='store_true', help='Save output video')
    parser.add_argument('--no-display', action='store_true', help='Headless mode')
    parser.add_argument('--skip-frames', type=int, default=0,
                       help='Process every Nth frame')
    parser.add_argument('--max-frames', type=int, default=None,
                       help='Stop after N frames')
    parser.add_argument('--resize', type=float, default=1.0,
                       help='Resize factor (0.5 = half size)')

    args = parser.parse_args()

    print("=" * 50)
    print("Depth-Anything-3 RTSP Processor")
    print("=" * 50)

    processor = RTSPDepthProcessor(
        rtsp_url=args.rtsp_url,
        model_name=args.model,
        output_dir=args.output_dir
    )

    processor.run(
        show_display=not args.no_display,
        save_video=args.save_video,
        skip_frames=args.skip_frames,
        max_frames=args.max_frames,
        resize_factor=args.resize
    )


if __name__ == "__main__":
    main()
