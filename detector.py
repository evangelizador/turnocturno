# detector.py
# Aqui esta la parte de IA del proyecto. La usa semaforo_auto.py.
#
# Hay tres formas de detectar (modos):
#   "profe"      -> solo el modelo del repo que nos dio el profe (verde, rojo y amarillo)
#   "general"    -> un YOLO normal que encuentra semaforos + OpenCV para sacar el color
#   "combinado"  -> primero el del profe, y si no ve nada usa el general

import os
import cv2
from ultralytics import YOLO

# las rutas se arman desde la carpeta de este archivo, asi funciona aunque se corra desde otra carpeta
CARPETA = os.path.dirname(os.path.abspath(__file__))
RUTA_MODELO_PROFE = os.path.join(CARPETA, "modelo", "semaforos.pt")
RUTA_MODELO_GENERAL = os.path.join(CARPETA, "modelo", "yolov8s.pt")   # el "s" es mas grande que el "n" y encuentra mas semaforos
CLASE_SEMAFORO = 9           # en el YOLO normal (COCO) la clase 9 es "traffic light"
CONFIANZA_GENERAL = 0.25     # mas alto = menos falsos semaforos (con 0.1 detectaba luces que no eran)
FRANJA_ARRIBA = 0.62         # los semaforos estan arriba, asi que solo se revisa el 62% de arriba del cuadro (se ven mas grandes)

# ZONA DE DETECCION: solo se toman en cuenta los semaforos cuyo centro esta dentro de este
# rectangulo (valores de 0 a 1 respecto al tamano del cuadro). Asi se ignoran los de las
# banquetas, los peatonales, los de otras calles, etc.
ZONA = (0.22, 0.0, 0.85, 0.50)   # (x1, y1, x2, y2)

modelos = {}                 # aqui se guardan los modelos para cargarlos una sola vez


def cargar(nombre, ruta):
    if nombre not in modelos:
        if not os.path.exists(ruta):
            raise FileNotFoundError("No se encontro el modelo: " + ruta)
        modelos[nombre] = YOLO(ruta)
    return modelos[nombre]


def en_zona(caja, cuadro):
    alto, ancho = cuadro.shape[:2]
    cx = (caja[0] + caja[2]) / 2 / ancho
    cy = (caja[1] + caja[3]) / 2 / alto
    return ZONA[0] <= cx <= ZONA[2] and ZONA[1] <= cy <= ZONA[3]


def validar_luz(recorte, color_modelo):
    # Un semaforo de verdad tiene una luz ENCENDIDA. Uno apagado, de lado o de otro carril solo
    # tiene la carcasa (casi siempre amarilla) y el modelo lo confunde con "amarillo".
    # Se cuentan los pixeles de la luz: rojo fuerte, verde fuerte y centro blanco brillante.
    if recorte.size == 0:
        return None
    hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV)
    tono = hsv[:, :, 0].astype(int)
    sat = hsv[:, :, 1].astype(int)
    brillo = hsv[:, :, 2].astype(int)
    rojo = int((((tono < 8) | (tono > 170)) & (sat > 110) & (brillo > 140)).sum())
    verde = int(((tono > 40) & (tono < 90) & (sat > 80) & (brillo > 140)).sum())
    blanco = int(((sat < 60) & (brillo > 235)).sum())
    area = recorte.shape[0] * recorte.shape[1]
    minimo = max(8, area * 0.015)
    if rojo >= minimo and rojo >= verde:
        return "red"            # rojo o verde fuerte gana sobre "amarillo" (la carcasa)
    if verde >= minimo:
        return "green"
    if blanco >= max(6, area * 0.01):
        return color_modelo     # luz encendida de otro color (amarillo)
    return None                 # no hay luz encendida: no es un semaforo prendido


def detectar_profe(cuadro, confianza):
    modelo = cargar("profe", RUTA_MODELO_PROFE)
    resultado = modelo(cuadro, conf=confianza, verbose=False)[0]
    lista = []
    for caja in resultado.boxes:
        x1, y1, x2, y2 = [int(v) for v in caja.xyxy[0]]
        if not en_zona((x1, y1, x2, y2), cuadro):
            continue
        color = validar_luz(cuadro[y1:y2, x1:x2], modelo.names[int(caja.cls[0])])   # red, green o yellow
        if color is None:
            continue
        lista.append({"color": color, "confianza": float(caja.conf[0]), "caja": (x1, y1, x2, y2)})
    return lista


def color_del_recorte(recorte):
    # busca los pixeles mas brillantes (la luz encendida) y ve de que color son
    if recorte.size == 0:
        return None
    hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV)
    tono = hsv[:, :, 0]
    saturacion = hsv[:, :, 1]
    brillo = hsv[:, :, 2]
    luz = (brillo > 180) & (saturacion > 70)
    if luz.sum() < 3:
        return None          # no hay ninguna luz encendida, no parece semaforo
    tonos = tono[luz]
    rojo = ((tonos < 10) | (tonos > 165)).sum()
    amarillo = ((tonos >= 10) & (tonos < 35)).sum()
    verde = ((tonos >= 35) & (tonos < 100)).sum()
    if max(rojo, amarillo, verde) == rojo:
        return "red"
    if max(amarillo, verde) == amarillo:
        return "yellow"
    return "green"


def detectar_general(cuadro):
    modelo = cargar("general", RUTA_MODELO_GENERAL)
    # se recorta la parte de arriba del cuadro: ahi estan los semaforos y asi el modelo los ve mas grandes
    alto_franja = int(cuadro.shape[0] * FRANJA_ARRIBA)
    franja = cuadro[0:alto_franja, :]
    resultado = modelo(franja, conf=CONFIANZA_GENERAL, imgsz=1280, classes=[CLASE_SEMAFORO], verbose=False)[0]
    es_noche = franja.mean() < 70      # de noche la carcasa amarilla no se ve y no confunde
    lista = []
    for caja in resultado.boxes:
        x1, y1, x2, y2 = [int(v) for v in caja.xyxy[0]]
        ancho = x2 - x1
        alto = y2 - y1
        # un semaforo no es ni muy flaco ni muy ancho (asi se quitan anuncios, postes, etc.)
        if ancho < 4 or alto < 4 or alto / ancho > 4 or alto / ancho < 0.3:
            continue
        if not en_zona((x1, y1, x2, y2), cuadro):
            continue
        recorte = franja[y1:y2, x1:x2]
        color_luces = color_del_recorte(recorte)
        if color_luces is None:
            continue
        # de dia se comprueba que haya una luz encendida de verdad (si no, es solo la carcasa amarilla)
        color = validar_luz(recorte, color_luces)
        if color is None and (color_luces != "yellow" or es_noche):
            color = color_luces
        if color is None:
            continue
        lista.append({"color": color, "confianza": float(caja.conf[0]), "caja": (x1, y1, x2, y2)})
    return lista


def detectar(cuadro, modo, confianza):
    if modo == "profe":
        return detectar_profe(cuadro, confianza)
    if modo == "general":
        return detectar_general(cuadro)
    # combinado: primero el del profe, si no ve nada, el general
    lista = detectar_profe(cuadro, confianza)
    if len(lista) == 0:
        lista = detectar_general(cuadro)
    return lista


# ---------- cosas para dibujar y para decidir el color final ----------

AVISOS = {
    "red": "ROJO: FRENA",
    "yellow": "AMARILLO: PRECAUCION",
    "green": "VERDE: AVANZA",
}
COLORES = {              # colores (BGR) para dibujar con OpenCV
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "green": (0, 200, 0),
}


def mejor_deteccion(lista):
    # el semaforo principal: el mas grande y seguro (el mas cercano a nosotros), o None si no hay
    mejor = None
    mejor_puntaje = 0
    for d in lista:
        x1, y1, x2, y2 = d["caja"]
        puntaje = d["confianza"] * ((x2 - x1) * (y2 - y1)) ** 0.5
        if mejor is None or puntaje > mejor_puntaje:
            mejor = d
            mejor_puntaje = puntaje
    return mejor


def dibujar_cajas(cuadro, lista):
    # la zona de deteccion (rectangulo gris)
    alto, ancho = cuadro.shape[:2]
    cv2.rectangle(cuadro, (int(ZONA[0] * ancho), int(ZONA[1] * alto)), (int(ZONA[2] * ancho), int(ZONA[3] * alto)), (150, 150, 150), 1)
    for d in lista:
        x1, y1, x2, y2 = d["caja"]
        color = COLORES[d["color"]]
        cv2.rectangle(cuadro, (x1, y1), (x2, y2), color, 2)
        texto = d["color"] + " " + str(round(d["confianza"], 2))
        cv2.putText(cuadro, texto, (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def color_mas_repetido(ultimos_colores):
    # el color que mas se repite en los ultimos cuadros (asi el aviso no cambia a cada rato)
    color_final = None
    mas_repetido = 0
    for c in ["red", "yellow", "green"]:
        veces = ultimos_colores.count(c)
        if veces > mas_repetido:
            mas_repetido = veces
            color_final = c
    if mas_repetido < 2:
        return None          # un color tiene que salir en al menos 2 de los ultimos cuadros para creerle
    return color_final


def poner_aviso(cuadro, color_final):
    # barra negra arriba del video con el aviso
    ancho = cuadro.shape[1]
    cv2.rectangle(cuadro, (0, 0), (ancho, 50), (0, 0, 0), -1)
    if color_final is None:
        cv2.putText(cuadro, "SIN SEMAFORO A LA VISTA", (15, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 3)
    else:
        cv2.putText(cuadro, AVISOS[color_final], (15, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, COLORES[color_final], 3)
