import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# YOLO training er script ei khane 


def parse_args():
    # command line theke training arguments read kora hocche ekhane
    p = argparse.ArgumentParser(description="Train YOLOv8 on the PPE dataset")
    p.add_argument("--data", default="data/ppe_dataset/data.yaml")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--name", default="ppe_run")
    return p.parse_args()


def main():
    args = parse_args()

    data_path = os.path.abspath(args.data)
    if not os.path.exists(data_path):
        print(f"[ERROR] data.yaml not found at: {data_path}")
        print("        Did you unzip your dataset into data/ppe_dataset/ ?")
        sys.exit(1)

    print(f"[OK] Found dataset config: {data_path}")
    print(f"[INFO] Current working directory: {os.getcwd()}")
    print(f"[INFO] Training will write to: {os.path.abspath('runs/detect/' + args.name)}")
    print()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics is not installed. Run: pip install -r requirements.txt")
        sys.exit(1)

    model = YOLO(args.model)

    print(f"[INFO] Starting training for {args.epochs} epochs at imgsz={args.imgsz}...")
    print("       This can take a long time on CPU. Watch for per-epoch progress below.")
    print()

    results = model.train(
        data=data_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        name=args.name,
    )

    save_dir = str(results.save_dir)
    best_path = os.path.join(save_dir, "weights", "best.pt")

    print()
    if os.path.exists(best_path):
        print(f"[SUCCESS] Training complete. Best weights saved at:\n  {best_path}")
        print()
        print("Next step — copy it into models/ and update config.yaml:")
        print(f"  cp {best_path} models/best.pt")
    else:
        print(f"[WARNING] Training finished but best.pt not found at expected path: {best_path}")
        print(f"          Check what's actually in: {save_dir}")


if __name__ == "__main__":
    main()
