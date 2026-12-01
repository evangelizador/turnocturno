"""
Detector de semaforos en video

python semaforo_auto.py prueba1.mp4           
python semaforo_auto.py prueba1.mp4 30       
python semaforo_auto.py prueba1.mp4 30 120   
"""
import sys
import cv2
from ultralytics import YOLO

# ---------- configuracion ----------
RUTA_MODELO = "modelo/semaforos.pt"
CONFIANZA_MINIMA = 0.4   #0.25  #0.35    
ANCHO_VIDEO = 960          

# aviso y color (BGR) para cada clase del modelo
AVISOS = {
    "red": "ROJO: FRENA",
    "yellow": "AMARILLO: PRECAUCION",
    "green": "VERDE: AVANZA",
}
COLORES = {
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "green": (0, 200, 0),
}


def main():
    if len(sys.argv) < 2:
        print("Uso: python semaforo_auto.py prueba1.mp4")
        return
    ruta_video = sys.argv[1]
    segundos = 60
    inicio = 0
    if len(sys.argv) > 2:
        segundos = float(sys.argv[2])
    if len(sys.argv) > 3:
        inicio = float(sys.argv[3])

    # 2. cargar el modelo y abrir el video
    modelo = YOLO(RUTA_MODELO)
    video = cv2.VideoCapture(ruta_video)
    if not video.isOpened():
        print("No se pudo abrir el video:", ruta_video)
        return

    fps = video.get(cv2.CAP_PROP_FPS)
    ancho = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # tamano nuevo del video (mas chico)
    nuevo_ancho = ANCHO_VIDEO
    nuevo_alto = int(alto * ANCHO_VIDEO / ancho)

    # si queremos empezar en otro segundo
    video.set(cv2.CAP_PROP_POS_FRAMES, int(inicio * fps))

    total_cuadros = int(segundos * fps)

    # 3. preparar el video de salida
    formato = cv2.VideoWriter_fourcc(*"mp4v")
    salida = cv2.VideoWriter("salida_semaforo.mp4", formato, fps, (nuevo_ancho, nuevo_alto))

    ultimos_colores = []   
    cuadros_rojo = 0
    cuadros_amarillo = 0
    cuadros_verde = 0
    cuadros_sin_semaforo = 0

    # 4. revisar el video cuadro por cuadro
    for numero in range(total_cuadros):
        ok, cuadro = video.read()
        if not ok:
            break    # se acabo el video

        cuadro = cv2.resize(cuadro, (nuevo_ancho, nuevo_alto))

        # mostrar el avance cada 30 cuadros
        if numero % 30 == 0:
            print("Procesando cuadro", numero, "de", total_cuadros)

        # el modelo busca los semaforos en este cuadro
        resultado = modelo(cuadro, conf=CONFIANZA_MINIMA, verbose=False)[0]

        mejor_color = None
        mejor_confianza = 0

        for caja in resultado.boxes:
            color = modelo.names[int(caja.cls[0])]   # red, green o yellow
            confianza = float(caja.conf[0])
            x1, y1, x2, y2 = caja.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # dibujar la caja y el texto
            cv2.rectangle(cuadro, (x1, y1), (x2, y2), COLORES[color], 2)
            texto = color + " " + str(round(confianza, 2))
            cv2.putText(cuadro, texto, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORES[color], 2)

            # nos quedamos con el semaforo del que el modelo esta mas seguro
            if confianza > mejor_confianza:
                mejor_confianza = confianza
                mejor_color = color

        # se guarda el color de este cuadro 
        ultimos_colores.append(mejor_color)
        if len(ultimos_colores) > 5:
            ultimos_colores.pop(0)

        # el color final es el que mas se repite en los ultimos 5 cuadros
        color_final = None
        mas_repetido = 0
        for c in ["red", "yellow", "green"]:
            veces = ultimos_colores.count(c)
            if veces > mas_repetido:
                mas_repetido = veces
                color_final = c

        # poner el aviso arriba del video
        cv2.rectangle(cuadro, (0, 0), (nuevo_ancho, 50), (0, 0, 0), -1)
        if color_final is None:
            cuadros_sin_semaforo += 1
            cv2.putText(cuadro, "SIN SEMAFORO A LA VISTA", (15, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 3)
        else:
            cv2.putText(cuadro, AVISOS[color_final], (15, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, COLORES[color_final], 3)
            if color_final == "red":
                cuadros_rojo += 1
            elif color_final == "yellow":
                cuadros_amarillo += 1
            else:
                cuadros_verde += 1

        salida.write(cuadro)

    # 5. cerrar todo y mostrar el resumen
    video.release()
    salida.release()

    print("Se guardo salida_semaforo.mp4")
    print("Cuadros en rojo:", cuadros_rojo)
    print("Cuadros en amarillo:", cuadros_amarillo)
    print("Cuadros en verde:", cuadros_verde)
    print("Cuadros sin semaforo:", cuadros_sin_semaforo)


main()
