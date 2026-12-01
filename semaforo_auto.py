"""
Copiloto de semáforos (versión 1.1)
Usa el modelo YOLOv8 
para detectar el semáforo en un video de manejo

Uso:  python semaforo_auto.py prueba1.mp4
      python semaforo_auto.py prueba1.mp4 30  
Genera: salida_semaforo.mp4 
"""
import sys
from collections import Counter, deque
import cv2
from ultralytics import YOLO

MODELO = "modelo/semaforos.pt"
CONF_MIN = 0.4      # confianza mínima para aceptar una detección
ANCHO_MAX = 960     # se reduce el video a este ancho para que vaya más rápido
SEGUNDOS_MAX = 60   # por defecto solo se procesan los primeros 60 segundos

# nombre de clase -> (aviso, color BGR para dibujar)
AVISOS = {
    "red":    ("ROJO: FRENA", (0, 0, 255)),
    "yellow": ("AMARILLO: PRECAUCION", (0, 255, 255)),
    "green":  ("VERDE: AVANZA", (0, 200, 0)),
}


def main(ruta, segundos_max=SEGUNDOS_MAX):
    modelo = YOLO(MODELO)
    cap = cv2.VideoCapture(ruta)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    ancho0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    escala = min(1.0, ANCHO_MAX / ancho0)
    ancho, alto = int(ancho0 * escala), int(alto0 * escala)

    limite = int(segundos_max * fps)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total:
        limite = min(limite, total)

    salida = cv2.VideoWriter("salida_semaforo.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (ancho, alto))

    ultimos = deque(maxlen=5)   # para que el aviso no parpadee entre cuadros
    conteo_total = Counter()
    n = 0
    try:
        while n < limite:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if escala < 1.0:
                frame = cv2.resize(frame, (ancho, alto))
            if n % 30 == 0:
                print(f"Procesando... {n}/{limite} cuadros ({100 * n // limite}%)", flush=True)

            r = modelo(frame, conf=CONF_MIN, verbose=False)[0]

            mejor = None   # el semáforo más seguro del cuadro
            for caja in r.boxes:
                nombre = modelo.names[int(caja.cls[0])]
                conf = float(caja.conf[0])
                x1, y1, x2, y2 = map(int, caja.xyxy[0])
                color = AVISOS[nombre][1]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{nombre} {conf:.2f}", (x1, max(y1 - 6, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                if mejor is None or conf > mejor[1]:
                    mejor = (nombre, conf)

            ultimos.append(mejor[0] if mejor else None)
            estado = Counter(x for x in ultimos if x).most_common(1)
            if estado:
                aviso, color = AVISOS[estado[0][0]]
                conteo_total[estado[0][0]] += 1
            else:
                aviso, color = "SIN SEMAFORO A LA VISTA", (200, 200, 200)

            cv2.rectangle(frame, (0, 0), (ancho, 50), (0, 0, 0), -1)
            cv2.putText(frame, aviso, (15, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
            salida.write(frame)
    except KeyboardInterrupt:
        print("Detenido con Ctrl+C, se guarda lo que alcanzó a procesar.")
    finally:
        cap.release()
        salida.release()

    print("Listo: salida_semaforo.mp4")
    print("Cuadros por color detectado:", dict(conteo_total))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python semaforo_auto.py prueba1.mp4")
        sys.exit(1)
    segs = float(sys.argv[2]) if len(sys.argv) > 2 else SEGUNDOS_MAX
    main(sys.argv[1], segs)
