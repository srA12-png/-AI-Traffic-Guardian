"""
AI Accident Detection System — CLI Entry Point.

Usage:
    # Process a video file
    python main.py --video path/to/video.mp4

    # Process with custom config and output directory
    python main.py --video path/to/video.mp4 --config config/config.yaml --output results/

"""

import argparse
import sys
import os
from pathlib import Path
from uuid import uuid4

# Fix Windows console encoding for emoji characters in log output
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

def main():
    parser = argparse.ArgumentParser(
        description='🚗 AI Accident Detection & Severity Classification System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --video data/sample_videos/accident.mp4
  python main.py --video crash.mp4 --output results/
        """
    )
    parser.add_argument(
        '--video', type=str,
        help='Path to input video file'
    )
    parser.add_argument(
        '--output', type=str, default='output/',
        help='Output directory for annotated video and alerts (default: output/)'
    )
    parser.add_argument(
        '--config', type=str, default='config/config.yaml',
        help='Path to config file (default: config/config.yaml)'
    )
    parser.add_argument(
        '--webcam', action='store_true',
        help='Use webcam instead of video file'
    )
    parser.add_argument(
        '--camera-id', type=int, default=0,
        help='Webcam camera ID (default: 0)'
    )
    parser.add_argument(
        '--latitude', type=float,
        help='Incident GPS latitude (requires --longitude)'
    )
    parser.add_argument(
        '--longitude', type=float,
        help='Incident GPS longitude (requires --latitude)'
    )
    parser.add_argument(
        '--location-label', type=str, default='',
        help='Human-readable GPS/camera location label'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.webcam:
        parser.error("This demo analyzes recorded camera clips. Use --video <path>.")
    if not args.video:
        parser.error("Please provide --video <path>")
        sys.exit(1)
    
    if (args.latitude is None) != (args.longitude is None):
        parser.error("--latitude and --longitude must be provided together")

    if args.video and not os.path.exists(args.video):
        print(f"[ERROR] Video file not found: {args.video}")
        sys.exit(1)
    
    if not os.path.exists(args.config):
        print(f"[ERROR] Config file not found: {args.config}")
        sys.exit(1)
    
    # Import and run pipeline
    from src.pipeline import AccidentDetectionPipeline
    
    print("=" * 60)
    print("🚗 AI Accident Detection & Severity Classification")
    print("=" * 60)
    
    from src.utils import load_config
    from src.runtime_config import configure_detection
    from dotenv import dotenv_values
    config = load_config(args.config)
    bolna = {k: v for k, v in os.environ.items() if k.startswith('BOLNA_')}
    bolna.update({k: v for k, v in dotenv_values('.env').items() if k.startswith('BOLNA_') and v is not None})
    live = os.environ.get('CCAI_ENABLE_LIVE_DEMO') == '1' and os.environ.get('CCAI_FORCE_SIMULATION') != '1'
    if not live:
        bolna['BOLNA_SIMULATION_MODE'] = 'true'
    config.setdefault('emergency', {})['bolna'] = bolna
    pipeline = AccidentDetectionPipeline(config=configure_detection(config, live=live))
    if args.latitude is not None:
        pipeline.config.setdefault('emergency', {})['location'] = {
            'latitude': args.latitude,
            'longitude': args.longitude,
            'label': args.location_label,
            'source': 'gps',
        }
    
    if args.webcam:
        pipeline.process_webcam(camera_id=args.camera_id)
    else:
        root = Path(args.output)
        run_output = (root / 'demo_runs' if root == Path('output') else root) / uuid4().hex
        run_output.mkdir(parents=True, exist_ok=True)
        alerts = pipeline.process_video(
            video_path=args.video,
            output_path=str(run_output)
        )
        
        print(f"\n✅ Processing complete!")
        print(f"   Total accidents detected: {len(alerts)}")
        
        if alerts:
            print(f"\n📋 Alert Summary:")
            for i, alert in enumerate(alerts, 1):
                print(
                    f"   {i}. Frame {alert['frame_idx']} "
                    f"({alert['timestamp_sec']:.1f}s) — "
                    f"{alert['severity']} "
                    f"(score: {alert['score']:.2f})"
                )
            response = next(
                (alert['emergency_response'] for alert in alerts if 'emergency_response' in alert),
                None,
            )
            if response:
                print(f"   Emergency response: {response['status']}")
                print(f"   Location: {response['location']['status']}")
        
        print(f"\n📁 Output saved to: {run_output.resolve()}")


if __name__ == '__main__':
    main()
