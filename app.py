# Como correrla:
#   pip install streamlit
#   streamlit run app.py

import glob
import streamlit as st
import cv2
from ultralytics import YOLO

RUTA_MODELO = "modelo/semaforos.pt"
CONFIANZA_MINIMA = 0.4
ANCHO_VIDEO = 960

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


@st.cache_resource
def cargar_modelo():
    # se carga una sola vez para que la pagina no se ponga lenta
    return YOLO(RUTA_MODELO)


def procesar_video(ruta_video, segundos, inicio, espacio_imagen, barra):
    modelo = cargar_modelo()
    video = cv2.VideoCapture(ruta_video)
    fps = video.get(cv2.CAP_PROP_FPS)
    ancho = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    nuevo_ancho = ANCHO_VIDEO
    nuevo_alto = int(alto * ANCHO_VIDEO / ancho)

    video.set(cv2.CAP_PROP_POS_FRAMES, int(inicio * fps))
    total_cuadros = int(segundos * fps)

    salida = cv2.VideoWriter("salida_semaforo.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (nuevo_ancho, nuevo_alto))

    ultimos_colores = []
    cuenta = {"red": 0, "yellow": 0, "green": 0, "ninguno": 0}

    for numero in range(total_cuadros):
        ok, cuadro = video.read()
        if not ok:
            break
        cuadro = cv2.resize(cuadro, (nuevo_ancho, nuevo_alto))

        resultado = modelo(cuadro, conf=CONFIANZA_MINIMA, verbose=False)[0]

        mejor_color = None
        mejor_confianza = 0
        for caja in resultado.boxes:
            color = modelo.names[int(caja.cls[0])]
            confianza = float(caja.conf[0])
            x1, y1, x2, y2 = [int(v) for v in caja.xyxy[0]]
            cv2.rectangle(cuadro, (x1, y1), (x2, y2), COLORES[color], 2)
            cv2.putText(cuadro, color + " " + str(round(confianza, 2)), (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORES[color], 2)
            if confianza > mejor_confianza:
                mejor_confianza = confianza
                mejor_color = color

        # color mas repetido en los ultimos 5 cuadros
        ultimos_colores.append(mejor_color)
        if len(ultimos_colores) > 5:
            ultimos_colores.pop(0)
        color_final = None
        mas_repetido = 0
        for c in ["red", "yellow", "green"]:
            veces = ultimos_colores.count(c)
            if veces > mas_repetido:
                mas_repetido = veces
                color_final = c

        cv2.rectangle(cuadro, (0, 0), (nuevo_ancho, 50), (0, 0, 0), -1)
        if color_final is None:
            cuenta["ninguno"] += 1
            cv2.putText(cuadro, "SIN SEMAFORO A LA VISTA", (15, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 3)
        else:
            cuenta[color_final] += 1
            cv2.putText(cuadro, AVISOS[color_final], (15, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, COLORES[color_final], 3)

        salida.write(cuadro)

        # mostrar el cuadro en la pagina (BGR porque asi lo maneja OpenCV)
        espacio_imagen.image(cuadro, channels="BGR")
        barra.progress((numero + 1) / total_cuadros)

    video.release()
    salida.release()
    return cuenta


# ---------- pagina ----------
st.title("Turnocturno")
st.write("Elige un video de manejo de la carpeta y el programa detecta los semáforos y avisa qué hacer.")

# buscar los videos .mp4 que hay en la carpeta (sin contar el video de salida)
videos = []
for nombre in sorted(glob.glob("*.mp4")):
    if nombre != "salida_semaforo.mp4":
        videos.append(nombre)

if len(videos) == 0:
    st.warning("No hay videos en la carpeta del proyecto. Pon un video .mp4 junto a app.py y recarga la página.")
else:
    video_elegido = st.selectbox("Video", videos)
    segundos = st.number_input("Segundos a analizar", min_value=5, max_value=120, value=30)
    inicio = st.number_input("Empezar desde el segundo", min_value=0, value=0)

    if st.button("Analizar"):
        espacio_imagen = st.empty()
        barra = st.progress(0)
        cuenta = procesar_video(video_elegido, segundos, inicio, espacio_imagen, barra)

        st.success("Listo")
        st.write("Cuadros en rojo:", cuenta["red"])
        st.write("Cuadros en amarillo:", cuenta["yellow"])
        st.write("Cuadros en verde:", cuenta["green"])
        st.write("Cuadros sin semáforo:", cuenta["ninguno"])

        with open("salida_semaforo.mp4", "rb") as f:
            st.download_button("Descargar video con la detección", f, file_name="salida_semaforo.mp4")
