import os
from ultralytics import YOLO

def main():
    print("Downloading models...")
    # Change directory to ensure models are saved beside the default config and CLI entry point
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    print("Downloading YOLO11s.pt...")
    model1 = YOLO('yolo11s.pt')
    print("YOLO11s.pt downloaded successfully.")
    

if __name__ == "__main__":
    main()
