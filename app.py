# Pagina web del proyecto Turnocturno (Equipo 6)
# Como correrla:
#   pip install streamlit
#   streamlit run app.py

import glob
import streamlit as st
import cv2
import detector

ANCHO_VIDEO = 1280
CONFIANZA_MINIMA = 0.4

MODOS = {
    "Combinado (el del profe y si no ve nada, el general)": "combinado",
    "Solo el modelo del profe": "profe",
    "Solo el general con color de OpenCV": "general",
}


def mostrar_aviso(espacio, color):
    # el aviso grande de la pagina (cambia de color segun el semaforo)
    if color == "red":
        espacio.error("🔴 ROJO: FRENA")
    elif color == "yellow":
        espacio.warning("🟡 AMARILLO: PRECAUCION")
    elif color == "green":
        espacio.success("🟢 VERDE: AVANZA")
    else:
        espacio.info("SIN SEMAFORO A LA VISTA")


def abrir_video(ruta_video, inicio):
    # abre el video, lo pone en el segundo donde queremos empezar y regresa sus datos
    video = cv2.VideoCapture(ruta_video)
    fps = video.get(cv2.CAP_PROP_FPS)
    ancho = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nuevo_ancho = min(ANCHO_VIDEO, ancho)
    nuevo_alto = int(alto * nuevo_ancho / ancho)
    video.set(cv2.CAP_PROP_POS_FRAMES, int(inicio * fps))
    return video, fps, nuevo_ancho, nuevo_alto


def procesar_video(ruta_video, segundos, inicio, modo, confianza, espacio_imagen, espacio_aviso, barra):
    video, fps, nuevo_ancho, nuevo_alto = abrir_video(ruta_video, inicio)
    total_cuadros = int(segundos * fps)

    salida = cv2.VideoWriter("salida_semaforo.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (nuevo_ancho, nuevo_alto))

    ultimos_colores = []
    cuenta = {"red": 0, "yellow": 0, "green": 0, "ninguno": 0}
    aviso_anterior = "nada"

    for numero in range(total_cuadros):
        ok, cuadro = video.read()
        if not ok:
            break
        cuadro = cv2.resize(cuadro, (nuevo_ancho, nuevo_alto))

        lista = detector.detectar(cuadro, modo, confianza)
        detector.dibujar_cajas(cuadro, lista)

        mejor = detector.mejor_deteccion(lista)
        if mejor is None:
            ultimos_colores.append(None)
        else:
            ultimos_colores.append(mejor["color"])
        if len(ultimos_colores) > 5:
            ultimos_colores.pop(0)
        color_final = detector.color_mas_repetido(ultimos_colores)

        detector.poner_aviso(cuadro, color_final)
        if color_final is None:
            cuenta["ninguno"] += 1
        else:
            cuenta[color_final] += 1

        salida.write(cuadro)

        # mostrar el cuadro y el aviso en la pagina (el aviso solo cuando cambia)
        espacio_imagen.image(cuadro, channels="BGR")
        if color_final != aviso_anterior:
            mostrar_aviso(espacio_aviso, color_final)
            aviso_anterior = color_final
        barra.progress((numero + 1) / total_cuadros)

    video.release()
    salida.release()
    return cuenta


def sacar_cuadros(ruta_video, inicio, paso, cantidad, modo, confianza):
    # saca varios cuadros del video (uno cada "paso" segundos) y les pasa el detector
    video, fps, nuevo_ancho, nuevo_alto = abrir_video(ruta_video, inicio)
    lista_cuadros = []
    for i in range(cantidad):
        video.set(cv2.CAP_PROP_POS_FRAMES, int((inicio + i * paso) * fps))
        ok, cuadro = video.read()
        if not ok:
            break
        cuadro = cv2.resize(cuadro, (nuevo_ancho, nuevo_alto))
        lista = detector.detectar(cuadro, modo, confianza)
        detector.dibujar_cajas(cuadro, lista)
        mejor = detector.mejor_deteccion(lista)
        color = None
        if mejor is not None:
            color = mejor["color"]
        lista_cuadros.append({"imagen": cuadro, "color": color, "segundo": inicio + i * paso})
    video.release()
    return lista_cuadros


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
    st.stop()

# opciones que sirven para las dos pestañas
video_elegido = st.selectbox("Video", videos)
modo_elegido = MODOS[st.selectbox("Cómo detectar", list(MODOS.keys()))]
confianza = st.slider("Confianza mínima del modelo del profe", 0.1, 0.9, CONFIANZA_MINIMA, 0.05)

pestana_video, pestana_pruebas = st.tabs(["Analizar video", "Revisar aciertos"])

# ---------- pestaña 1: analizar un tramo del video ----------
with pestana_video:
    segundos = st.number_input("Segundos a analizar", min_value=5, max_value=120, value=30)
    inicio = st.number_input("Empezar desde el segundo", min_value=0, value=0)

    if st.button("Analizar"):
        espacio_aviso = st.empty()
        espacio_imagen = st.empty()
        barra = st.progress(0)
        cuenta = procesar_video(video_elegido, segundos, inicio, modo_elegido, confianza,
                                espacio_imagen, espacio_aviso, barra)

        st.success("Listo")
        st.write("Cuadros en rojo:", cuenta["red"])
        st.write("Cuadros en amarillo:", cuenta["yellow"])
        st.write("Cuadros en verde:", cuenta["green"])
        st.write("Cuadros sin semáforo:", cuenta["ninguno"])

        with open("salida_semaforo.mp4", "rb") as f:
            st.download_button("Descargar video con la detección", f, file_name="salida_semaforo.mp4")

# ---------- pestaña 2: revisar a mano si acertó (para la tabla de pruebas) ----------
with pestana_pruebas:
    st.write("Saca varios cuadros del video y tú marcas si el programa acertó. "
             "Con eso se calcula el porcentaje de aciertos para el reporte.")
    inicio_p = st.number_input("Empezar desde el segundo", min_value=0, value=0, key="inicio_p")
    paso = st.number_input("Un cuadro cada cuántos segundos", min_value=1, value=5)
    cantidad = st.number_input("Cuántos cuadros revisar", min_value=3, max_value=30, value=10)

    if st.button("Sacar cuadros"):
        st.session_state["cuadros"] = sacar_cuadros(video_elegido, inicio_p, paso, cantidad,
                                                    modo_elegido, confianza)

    OPCIONES = [
        "Acertó el color",
        "Se equivocó de color",
        "Había semáforo y no lo vio",
        "Inventó un semáforo que no había",
        "No había semáforo y no detectó nada",
    ]

    if "cuadros" in st.session_state:
        respuestas = []
        for i, c in enumerate(st.session_state["cuadros"]):
            st.image(c["imagen"], channels="BGR", caption="Cuadro " + str(i + 1) + " (segundo " + str(c["segundo"]) + ")")
            if c["color"] is None:
                st.write("El programa dijo: no ve ningún semáforo")
            else:
                st.write("El programa dijo:", detector.AVISOS[c["color"]])
            respuestas.append(st.radio("¿Qué pasó?", OPCIONES, key="resp_" + str(i), index=None))

        if st.button("Calcular resultados"):
            if None in respuestas:
                st.warning("Falta marcar algunos cuadros.")
            else:
                for opcion in OPCIONES:
                    st.write(opcion + ":", respuestas.count(opcion))
                con_semaforo = (respuestas.count(OPCIONES[0]) + respuestas.count(OPCIONES[1])
                                + respuestas.count(OPCIONES[2]))
                if con_semaforo > 0:
                    porcentaje = 100 * respuestas.count(OPCIONES[0]) / con_semaforo
                    st.success("Acierto en los cuadros que sí tenían semáforo: " + str(round(porcentaje)) + "%")
                total = len(respuestas)
                bien = respuestas.count(OPCIONES[0]) + respuestas.count(OPCIONES[4])
                st.success("Acierto en todos los cuadros: " + str(round(100 * bien / total)) + "%")
