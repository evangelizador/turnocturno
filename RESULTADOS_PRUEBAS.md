# Resultados de pruebas (Equipo 6 - Turnocturno)

Prueba con 60 cuadros reales sacados de los videos del equipo (30 de noche, prueba1, y 30 de dia, prueba2), uno cada 70 s / 170 s.
La "verdad" se marco a ojo en cada cuadro (color del semaforo principal, o ninguno).
Modo combinado (modelo del profe + yolov8s con validacion de luz), zona de deteccion y confirmacion de 2 cuadros.

| Zona de deteccion (x1-x2, y hasta) | Aciertos | Noche | Dia | Falsos semaforos | Colores mal |
|---|---|---|---|---|---|
| 0.30-0.80, 0-0.50 (antes) | 57/60 | 27/30 | 30/30 | 0 | 2 (+1 sin detectar) |
| 0.15-0.90, 0-0.55 | 52/60 | 27/30 | 25/30 | 6 | 2 |
| 0.20-0.80, 0-0.45 | 54/60 | 27/30 | 27/30 | 0 | 1 (+5 sin detectar) |
| **0.22-0.85, 0-0.50 (final)** | **58/60** | **28/30** | **30/30** | **0** | 2 |

Los 2 errores restantes son luces rojas muy pequenas/lejanas (16x31 px en video de 1920x1080) mientras el verde real esta en el borde de la zona.
Zonas mas grandes meten falsos semaforos de dia (senales, luces de autos); zonas mas chicas pierden semaforos reales.
