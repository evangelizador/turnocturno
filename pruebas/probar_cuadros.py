# pruebas/probar_cuadros.py
# Prueba del detector con cuadros reales sacados de los videos (30 de noche "p1_" y 30 de dia "p2_").
# Para cada cuadro ya esta anotado a ojo el color correcto del semaforo principal (o "none" si no hay).
# Si un cuadro tiene dos respuestas validas (por ejemplo un semaforo muy lejano) se acepta cualquiera.
#
# Uso (desde la carpeta del proyecto):
#   python pruebas/probar_cuadros.py                 -> usa la carpeta ../frames_prueba y el modo combinado
#   python pruebas/probar_cuadros.py ruta/cuadros profe
#
# Los cuadros se sacan con ffmpeg, por ejemplo uno cada 70 segundos:
#   ffmpeg -i prueba1.mp4 -vf fps=1/70,scale=1920:-1 ../frames_prueba/p1_%05d.jpg
#   (los nombres tienen que quedar como p1_00070.jpg, p1_00140.jpg, ... el numero es el segundo)

import glob
import math
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import detector

R, G, N = "red", "green", "none"

# color correcto de cada cuadro (la lista tiene todas las respuestas que se aceptan)
GT={
"p1_00070":[R],"p1_00140":[G],"p1_00210":[N],"p1_00280":[N],"p1_00350":[G],"p1_00420":[R],"p1_00490":[N],
"p1_00560":[G],"p1_00630":[R],"p1_00700":[N],"p1_00770":[G,R],"p1_00840":[N],"p1_00910":[N],"p1_00980":[N,R],
"p1_01050":[N],"p1_01120":[N],"p1_01190":[G],"p1_01260":[N,R],"p1_01330":[G],"p1_01400":[R],"p1_01470":[N],
"p1_01540":[N],"p1_01610":[N,G],"p1_01680":[N],"p1_01750":[R],"p1_01820":[N],"p1_01890":[N,G],"p1_01960":[G,N],
"p1_02030":[R],"p1_02100":[N],
"p2_00170":[G],"p2_00340":[N],"p2_00510":[N],"p2_00680":[G,N],"p2_00850":[N,G],"p2_01020":[G],"p2_01190":[R],
"p2_01360":[G],"p2_01530":[N],"p2_01700":[R],"p2_01870":[R],"p2_02040":[N],"p2_02210":[N,R],"p2_02380":[G],
"p2_02550":[N],"p2_02720":[N,R],"p2_02890":[N],"p2_03060":[N],"p2_03230":[N],"p2_03400":[G,N],"p2_03570":[R],
"p2_03740":[N],"p2_03910":[N],"p2_04080":[R],"p2_04250":[R],"p2_04420":[N],"p2_04590":[N,G],"p2_04760":[G,N],
"p2_04930":[G,N],"p2_05100":[G,N]}


def main():
    carpeta = sys.argv[1] if len(sys.argv) > 1 else os.path.join(detector.CARPETA, "..", "frames_prueba")
    modo = sys.argv[2] if len(sys.argv) > 2 else "combinado"
    aciertos = {"p1": 0, "p2": 0}
    totales = {"p1": 0, "p2": 0}
    errores = []
    for nombre, validos in sorted(GT.items()):
        ruta = os.path.join(carpeta, nombre + ".jpg")
        cuadro = cv2.imread(ruta)
        if cuadro is None:
            continue
        lista = detector.detectar(cuadro, modo, 0.4)
        principal = detector.mejor_deteccion(lista)
        color = principal["color"] if principal else N
        grupo = nombre[:2]
        totales[grupo] += 1
        if color in validos:
            aciertos[grupo] += 1
        else:
            errores.append((nombre, color, validos))
    total = sum(totales.values())
    if total == 0:
        print("No se encontraron cuadros en", carpeta)
        return
    print("Modo:", modo)
    print("Noche:", aciertos["p1"], "de", totales["p1"])
    print("Dia:  ", aciertos["p2"], "de", totales["p2"])
    print("Total:", sum(aciertos.values()), "de", total)
    for nombre, color, validos in errores:
        print("  fallo", nombre, "-> detecto", color, "y era", validos)


if __name__ == "__main__":
    main()
