from ultralytics import YOLO

model = YOLO("yolo26n.pt")

model.train(
    data="./coco_dataset/dataset.yaml",
    epochs=2,
    imgsz=640,
    batch=16,
    lr0=1e-3
)