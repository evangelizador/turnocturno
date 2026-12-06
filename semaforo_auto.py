"""
Detector de semaforos en video

python semaforo_auto.py prueba1.mp4
python semaforo_auto.py prueba1.mp4 30
python semaforo_auto.py prueba1.mp4 30 120
python semaforo_auto.py prueba1.mp4 30 120 profe

Datos: video, segundos a revisar, desde que segundo empezar y modo.
Modos: combinado (el que se usa si no se pone nada), profe o general.
La parte de IA esta en detector.py
"""
import sys
import cv2
import detector

# ---------- configuracion ----------
CONFIANZA_MINIMA = 0.4   #0.25  #0.35
ANCHO_VIDEO = 1280


def main():
    # 1. leer lo que escribimos en la terminal
    if len(sys.argv) < 2:
        print("Uso: python semaforo_auto.py prueba1.mp4")
        return
    ruta_video = sys.argv[1]
    segundos = 60
    inicio = 0
    modo = "combinado"
    if len(sys.argv) > 2:
        segundos = float(sys.argv[2])
    if len(sys.argv) > 3:
        inicio = float(sys.argv[3])
    if len(sys.argv) > 4:
        modo = sys.argv[4]
    if modo not in ["combinado", "profe", "general"]:
        print("El modo tiene que ser combinado, profe o general")
        return

    # 2. abrir el video
    video = cv2.VideoCapture(ruta_video)
    if not video.isOpened():
        print("No se pudo abrir el video:", ruta_video)
        return

    fps = video.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps:
        fps = 30          # algunos videos no dicen sus fps
    ancho = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # tamano nuevo del video (mas chico)
    nuevo_ancho = min(ANCHO_VIDEO, ancho)
    nuevo_alto = int(alto * nuevo_ancho / ancho)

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

        # el detector busca los semaforos en este cuadro (con el modo que elegimos)
        try:
            lista = detector.detectar(cuadro, modo, CONFIANZA_MINIMA)
        except FileNotFoundError as error:
            print(error)
            break
        detector.dibujar_cajas(cuadro, lista)

        # nos quedamos con el semaforo del que esta mas seguro
        mejor = detector.mejor_deteccion(lista)
        if mejor is None:
            ultimos_colores.append(None)
        else:
            ultimos_colores.append(mejor["color"])
        if len(ultimos_colores) > 5:
            ultimos_colores.pop(0)

        # el color final es el que mas se repite en los ultimos 5 cuadros
        color_final = detector.color_mas_repetido(ultimos_colores)

        # poner el aviso arriba del video
        detector.poner_aviso(cuadro, color_final)
        if color_final is None:
            cuadros_sin_semaforo += 1
        elif color_final == "red":
            cuadros_rojo += 1
        elif color_final == "yellow":
            cuadros_amarillo += 1
        else:
            cuadros_verde += 1

        salida.write(cuadro)

    # 5. cerrar todo y mostrar el resumen
    video.release()
    salida.release()

    print("Se guardo salida_semaforo.mp4 (modo " + modo + ")")
    print("Cuadros en rojo:", cuadros_rojo)
    print("Cuadros en amarillo:", cuadros_amarillo)
    print("Cuadros en verde:", cuadros_verde)
    print("Cuadros sin semaforo:", cuadros_sin_semaforo)


if __name__ == "__main__":
    main()
