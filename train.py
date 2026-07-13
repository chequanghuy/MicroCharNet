from ultralytics import YOLO

model = YOLO("microcharnet.yaml")

train_results = model.train(
    cfg = "ultralytics/cfg/default.yaml",
    data="license_plate_brazil.yaml",
    epochs=100,
    optimizer="MuSGD",
    imgsz=128,
    device=0,
    end2end=True,
    name="microcharnet",
    project="/home/huycq/MicroCharNet/runs/train"
)