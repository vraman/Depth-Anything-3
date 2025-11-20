#!/usr/bin/env python3
"""
RTSP Feed Depth Estimation using Depth-Anything-3
Optimized for NVIDIA Jetson AGX with CUDA
"""

import os
# CRITICAL: Disable xformers for Jetson PyTorch 2.4.0 compatibility
os.environ['XFORMERS_DISABLED'] = '1'

import cv2
import torch
import numpy as np
import argparse
from datetime import datetime
import time
from pathlib import Path

# Import Depth-Anything-3
from depth_anything_3.api import DepthAnything3


class RTSPDepthProcessor:
    def __init__(self, rtsp_url, model_name="depth-anything/DA3-SMALL", output_dir="output"):
        """
        Initialize RTSP Depth Processor for Jetson

        Args:
            rtsp_url: RTSP stream URL (e.g., rtsp://192.168.1.100:554/stream)
            model_name: Model to use. Recommended for Jetson:
                - "depth-anything/DA3-SMALL" (80M params, ~5-10 FPS) - RECOMMENDED
                - "depth-anything/DA3-BASE" (120M params, ~2-5 FPS)
            output_dir: Directory to save outputs
        """
        self.rtsp_url = rtsp_url
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup device - CUDA for Jetson
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            print(f"✅ Using CUDA GPU")
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA Version: {torch.version.cuda}")
        else:
            self.device = torch.device("cpu")
            print("⚠️  CUDA not available, using CPU (will be very slow)")

        # Load model
        print(f"🔄 Loading model: {model_name}...")
        print(f"   (This may take a minute on first run to download)")
        self.model = DepthAnything3.from_pretrained(model_name)
        self.model = self.model.to(device=self.device)
        self.model.eval()  # Set to evaluation mode
        print("✅ Model loaded successfully")

        # Stats tracking
        self.frame_count = 0
        self.fps = 0
        self.last_time = time.time()
        self.inference_times = []

    def connect_rtsp(self):
        """Connect to RTSP stream"""
        print(f"🔄 Connecting to RTSP: {self.rtsp_url}")

        # Use FFMPEG backend for better RTSP support
        self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)

        # Set buffer size to minimize latency
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"❌ Failed to open RTSP stream: {self.rtsp_url}")

        # Get stream properties
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_stream = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"✅ Connected! Stream: {self.width}x{self.height} @ {fps_stream:.1f} FPS")

    def process_frame(self, frame):
        """Process a single frame through depth estimation"""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run inference
        start_time = time.time()
        with torch.no_grad():
            prediction = self.model.inference([frame_rgb])
        inference_time = time.time() - start_time
        self.inference_times.append(inference_time)

        # Keep only last 30 inference times for average
        if len(self.inference_times) > 30:
            self.inference_times.pop(0)

        # Get depth map
        depth = prediction.depth[0]  # [H, W]

        # Normalize depth for visualization (0-255)
        depth_normalized = ((depth - depth.min()) / (depth.max() - depth.min()) * 255).astype(np.uint8)

        # Apply colormap for better visualization (turbo is more perceptually uniform)
        depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_TURBO)

        # Resize depth map to match original frame size
        depth_colored = cv2.resize(depth_colored, (frame_rgb.shape[1], frame_rgb.shape[0]))

        return depth, depth_colored, prediction, inference_time

    def update_fps(self):
        """Update FPS counter"""
        self.frame_count += 1
        current_time = time.time()
        elapsed = current_time - self.last_time

        if elapsed > 1.0:  # Update every second
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.last_time = current_time

    def run(self, show_display=True, save_video=False, save_frames=False,
            skip_frames=0, max_frames=None, resize_factor=1.0):
        """
        Run depth estimation on RTSP stream

        Args:
            show_display: Show live visualization window
            save_video: Save output as video file
            save_frames: Save individual frames periodically
            skip_frames: Process every Nth frame (0 = process all, 2 = every 3rd frame)
            max_frames: Stop after N processed frames (None = run indefinitely)
            resize_factor: Resize input frames (0.5 = half size, faster processing)
        """
        self.connect_rtsp()

        # Setup video writer if needed
        video_writer = None
        if save_video:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_path = self.output_dir / f"depth_output_{timestamp}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            # Combined width for side-by-side display
            output_width = int(self.width * resize_factor)
            output_height = int(self.height * resize_factor)
            video_writer = cv2.VideoWriter(
                str(video_path), fourcc, 10, (output_width * 2, output_height)
            )
            print(f"💾 Saving video to: {video_path}")

        frame_num = 0
        processed_frames = 0

        try:
            print("\n🎬 Processing stream...")
            print("   Press 'q' to quit")
            print("   Press 's' to save snapshot")
            print("   Press 'p' to print stats\n")

            while True:
                ret, frame = self.cap.read()

                if not ret:
                    print("⚠️  Failed to read frame, attempting to reconnect...")
                    self.cap.release()
                    time.sleep(2)
                    self.connect_rtsp()
                    continue

                frame_num += 1

                # Skip frames if requested
                if skip_frames > 0 and frame_num % (skip_frames + 1) != 0:
                    continue

                # Resize if requested
                if resize_factor != 1.0:
                    frame = cv2.resize(frame, None, fx=resize_factor, fy=resize_factor)

                # Process frame
                depth, depth_colored, prediction, inf_time = self.process_frame(frame)
                processed_frames += 1

                # Update FPS
                self.update_fps()

                # Create side-by-side display
                display_frame = np.hstack([frame, depth_colored])

                # Add info overlay
                avg_inf_time = np.mean(self.inference_times) if self.inference_times else 0
                info_text = [
                    f"FPS: {self.fps:.1f}",
                    f"Inference: {avg_inf_time*1000:.0f}ms",
                    f"Frames: {processed_frames}",
                    f"Depth: {depth.min():.2f}-{depth.max():.2f}m"
                ]

                y_pos = 30
                for text in info_text:
                    cv2.putText(display_frame, text, (10, y_pos),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    y_pos += 30

                # Save to video if requested
                if video_writer is not None:
                    video_writer.write(display_frame)

                # Save frame if requested (every 100 frames)
                if save_frames and processed_frames % 100 == 0:
                    frame_path = self.output_dir / f"frame_{processed_frames:06d}.png"
                    cv2.imwrite(str(frame_path), display_frame)

                # Display
                if show_display:
                    cv2.imshow('RTSP Depth Estimation (Original | Depth)', display_frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("\n👋 Quit requested")
                        break
                    elif key == ord('s'):
                        # Save snapshot
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        snapshot_path = self.output_dir / f"snapshot_{timestamp}.png"
                        cv2.imwrite(str(snapshot_path), display_frame)
                        print(f"📸 Snapshot saved: {snapshot_path}")
                    elif key == ord('p'):
                        # Print stats
                        print(f"\n📊 Stats: FPS={self.fps:.1f}, Inf={avg_inf_time*1000:.0f}ms, Frames={processed_frames}")

                # Check max frames
                if max_frames and processed_frames >= max_frames:
                    print(f"\n✅ Reached max frames ({max_frames})")
                    break

        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # Cleanup
            print("\n🧹 Cleaning up...")
            self.cap.release()
            if video_writer is not None:
                video_writer.release()
            cv2.destroyAllWindows()

            # Print final stats
            if self.inference_times:
                avg_time = np.mean(self.inference_times)
                print(f"\n📊 Final Stats:")
                print(f"   Processed frames: {processed_frames}")
                print(f"   Average inference: {avg_time*1000:.0f}ms ({1/avg_time:.1f} FPS)")
                print(f"   Output directory: {self.output_dir.absolute()}")


def main():
    parser = argparse.ArgumentParser(
        description="Depth-Anything-3 RTSP Stream Processor for Jetson",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python %(prog)s rtsp://192.168.1.100:554/stream

  # With authentication
  python %(prog)s rtsp://admin:password@192.168.1.100:554/stream

  # Save video, process every 3rd frame for better FPS
  python %(prog)s rtsp://192.168.1.100:554/stream --save-video --skip-frames 2

  # Headless mode (no display)
  python %(prog)s rtsp://192.168.1.100:554/stream --no-display --save-video

  # Resize input for faster processing
  python %(prog)s rtsp://192.168.1.100:554/stream --resize 0.5
        """
    )

    parser.add_argument('rtsp_url', help='RTSP stream URL')
    parser.add_argument('--model', default='depth-anything/DA3-SMALL',
                       choices=['depth-anything/DA3-SMALL', 'depth-anything/DA3-BASE'],
                       help='Model to use (default: DA3-SMALL - recommended for Jetson)')
    parser.add_argument('--output-dir', default='output',
                       help='Output directory (default: output)')
    parser.add_argument('--save-video', action='store_true',
                       help='Save processed video')
    parser.add_argument('--save-frames', action='store_true',
                       help='Save frames periodically')
    parser.add_argument('--no-display', action='store_true',
                       help='Run without display (headless mode)')
    parser.add_argument('--skip-frames', type=int, default=0,
                       help='Process every Nth frame (default: 0 = all frames)')
    parser.add_argument('--max-frames', type=int, default=None,
                       help='Stop after N frames (default: unlimited)')
    parser.add_argument('--resize', type=float, default=1.0,
                       help='Resize factor for input frames (default: 1.0, try 0.5 for 2x speed)')

    args = parser.parse_args()

    print("=" * 60)
    print("🚀 Depth-Anything-3 RTSP Processor for Jetson")
    print("=" * 60)

    processor = RTSPDepthProcessor(
        rtsp_url=args.rtsp_url,
        model_name=args.model,
        output_dir=args.output_dir
    )

    processor.run(
        show_display=not args.no_display,
        save_video=args.save_video,
        save_frames=args.save_frames,
        skip_frames=args.skip_frames,
        max_frames=args.max_frames,
        resize_factor=args.resize
    )

    print("\n✅ Done!")


if __name__ == "__main__":
    main()
