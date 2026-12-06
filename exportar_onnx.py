"""
Convierte los modelos de PyTorch (.pt) a ONNX para que la página web
los pueda usar desde el navegador.

Se corre una sola vez, desde la carpeta del proyecto:
    pip install ultralytics onnx
    python exportar_onnx.py

Crea dos archivos en la carpeta modelo/:
    semaforos.onnx   el modelo del profe (verde, rojo y amarillo)
    yolov8s.onnx     el YOLOv8 normal, para semáforos de noche o lejanos
                     (recibe una imagen ancha de 1280x448 porque solo revisa
                     la franja de arriba del cuadro, donde están los semáforos)
"""
from ultralytics import YOLO

modelo = YOLO("modelo/semaforos.pt")
ruta = modelo.export(format="onnx", imgsz=640, opset=12)
print("Listo, se creó:", ruta)

general = YOLO("modelo/yolov8s.pt")
ruta = general.export(format="onnx", imgsz=(448, 1280), opset=12)
print("Listo, se creó:", ruta)
