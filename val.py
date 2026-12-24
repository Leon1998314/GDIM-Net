import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r'//weights/best.pt')
    model.val(data=r'./datasets/data_dronevehicle.yaml',
              split='val',
              imgsz=640,
              batch=16,
              rect=False,
              # save_json=True, # if you need to cal coco metrice
              project='runs/val',
              name='val_exp',
              )