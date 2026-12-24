import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"C:\software\mydemo\yolo_demo\YOLO_MM\ultralytics\cfg\models\11\yolo11.yaml") # select your model.pt path
    model.predict(source=r'C:\software\mydemo\yolo_demo\YOLO_MM\datasets\vedai.yaml',
                  imgsz=640,
                  name='exp',
                  show=False,
                  use_simotm="RGB",
                  channels=3,
                  save=False,
                  project='runs/detect',
                  # conf=0.2,
                  # visualize=True # visualize model features maps
                )