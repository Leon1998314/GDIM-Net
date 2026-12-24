import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
if __name__ == '__main__':
    model = YOLO(r" ")
    model.predict(source=r' ',
                  imgsz=640,
                  project='runs/DroneVehicle_OBB-热力图',
                  name='exp-DroneVehicle_OBB',
                  show=False,
                  save=True,
                  show_conf=False,
                  show_labels=False,
                  #conf=0.2,
                  visualize=True # 可视化特征图 默认是False
                )