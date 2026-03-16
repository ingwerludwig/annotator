import argparse
import torch
from ultralytics import YOLO

def train_yolo(data_yaml_path, model_weights_path='yolov8n.pt', epochs=100, imgsz=640, device=0):
    """
    Trains a YOLOv8 model.

    Args:
        data_yaml_path (str): Path to the data YAML configuration file (e.g., can_dataset.yaml).
        model_weights_path (str): Path to the pre-trained model weights.  Defaults to 'yolov8n.pt' (YOLOv8 nano).
        epochs (int): Number of training epochs. Defaults to 100.
        imgsz (int): Image size for training. Defaults to 640.
        device (str, int, or list): Device to use for training. Can be:
            - 'cpu': Use CPU.
            - 0 (or any integer): Use GPU with the specified index (e.g., 0 for GPU 0).
            - [0, 1]: Use multiple GPUs with the specified indices.
            Defaults to 0 (GPU 0).
    """

    # Load a model
    model = YOLO(model_weights_path)  # load a pretrained model (recommended for training)

    # Train the model
    try:
        _ = model.train(data=data_yaml_path, epochs=epochs, imgsz=imgsz, device=device)

    except Exception as e:
        print(f"An error occurred during training: {e}")

if __name__ == "__main__":
    '''
    Ultralytics Training Documentations
        https://docs.ultralytics.com/modes/train/#train-settings

    python -m training.train --dataset=configs/dataset/<target_config>.yaml

    '''
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_yaml", required=True)

    # Training configurations
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--pretrained_weights", default="yolov8n.pt")

    args = parser.parse_args()

    data_yaml_path = args.dataset_yaml
    epochs = args.epochs
    imgsz = args.imgsz
    device = args.device

    if torch.cuda.is_available() == False:
        device = "cpu"

    train_yolo(args.dataset_yaml,
               model_weights_path=args.pretrained_weights,
               epochs=epochs, imgsz=imgsz, device=device)
    
    print("Training completed.")