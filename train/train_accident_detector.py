import argparse
import os
from ultralytics import YOLO

def train(data_yaml, model_size, epochs, batch_size, imgsz):
    print(f"Starting YOLO training with size: {model_size}")
    
    # Load model
    model_name = f'yolo11{model_size}.pt'
    model = YOLO(model_name)
    
    # Train
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        project='models',
        name='accident_detector',
        mosaic=1.0,
        mixup=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4
    )
    
    print("Training complete.")
    print(f"Best model saved to {os.path.join('models', 'accident_detector', 'weights', 'best.pt')}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True, help='Path to dataset.yaml')
    parser.add_argument('--model-size', type=str, choices=['n', 's', 'm', 'l', 'x'], default='s')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--imgsz', type=int, default=640)
    
    args = parser.parse_args()
    train(args.data, args.model_size, args.epochs, args.batch_size, args.imgsz)
