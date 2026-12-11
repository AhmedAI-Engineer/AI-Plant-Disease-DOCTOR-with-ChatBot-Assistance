import argparse
import os
import cv2
from ultralytics import YOLO


def run_inference(source: str, model_path: str = "model.pt", conf: float = 0.25) -> None:
    model = YOLO(model_path)

    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam source {source}")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                results = model.predict(frame, conf=conf, verbose=False)
                annotated = results[0].plot()
                cv2.imshow("Plant Disease Detection (press 'q' to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
    else:
        if not os.path.exists(source):
            raise FileNotFoundError(f"Image source not found: {source}")
        image = cv2.imread(source)
        if image is None:
            raise RuntimeError(f"Failed to read image: {source}")
        results = model.predict(image, conf=conf, verbose=False)
        annotated = results[0].plot()
        cv2.imshow("Plant Disease Detection (press any key to close)", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run YOLO plant disease detection on an image or webcam."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Path to input image or webcam index (default: '0')",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="model.pt",
        help="Path to YOLO model weights (default: 'model.pt')",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)",
    )
    args = parser.parse_args()
    run_inference(source=args.source, model_path=args.model, conf=args.conf)


if __name__ == "__main__":
    main()
