# detector.py
# Aqui esta la parte de IA del proyecto. La usan semaforo_auto.py y app.py.
#
# Hay tres formas de detectar (modos):
#   "profe"      -> solo el modelo del repo que nos dio el profe (verde, rojo y amarillo)
#   "general"    -> un YOLO normal que encuentra semaforos + OpenCV para sacar el color
#   "combinado"  -> primero el del profe, y si no ve nada usa el general

import cv2
from ultralytics import YOLO

RUTA_MODELO_PROFE = "modelo/semaforos.pt"
RUTA_MODELO_GENERAL = "modelo/yolov8s.pt"   # el "s" es mas grande que el "n" y encuentra mas semaforos
CLASE_SEMAFORO = 9           # en el YOLO normal (COCO) la clase 9 es "traffic light"
CONFIANZA_GENERAL = 0.1      # el modelo general casi nunca esta muy seguro con semaforos chicos
FRANJA_ARRIBA = 0.62         # los semaforos estan arriba, asi que solo se revisa el 62% de arriba del cuadro (se ven mas grandes)

modelos = {}                 # aqui se guardan los modelos para cargarlos una sola vez


def cargar(nombre, ruta):
    if nombre not in modelos:
        modelos[nombre] = YOLO(ruta)
    return modelos[nombre]


def detectar_profe(cuadro, confianza):
    modelo = cargar("profe", RUTA_MODELO_PROFE)
    resultado = modelo(cuadro, conf=confianza, verbose=False)[0]
    lista = []
    for caja in resultado.boxes:
        x1, y1, x2, y2 = [int(v) for v in caja.xyxy[0]]
        lista.append({
            "color": modelo.names[int(caja.cls[0])],   # red, green o yellow
            "confianza": float(caja.conf[0]),
            "caja": (x1, y1, x2, y2),
        })
    return lista


def color_del_recorte(recorte):
    # busca los pixeles mas brillantes (la luz encendida) y ve de que color son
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
    lista = []
    for caja in resultado.boxes:
        x1, y1, x2, y2 = [int(v) for v in caja.xyxy[0]]
        ancho = x2 - x1
        alto = y2 - y1
        # un semaforo no es ni muy flaco ni muy ancho (asi se quitan anuncios, postes, etc.)
        if ancho < 4 or alto < 4 or alto / ancho > 4 or alto / ancho < 0.3:
            continue
        color = color_del_recorte(franja[y1:y2, x1:x2])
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
    # el semaforo del que el modelo esta mas seguro (o None si no hay)
    mejor = None
    for d in lista:
        if mejor is None or d["confianza"] > mejor["confianza"]:
            mejor = d
    return mejor


def dibujar_cajas(cuadro, lista):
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
