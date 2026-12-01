# Turnocturno

Proyecto final de Inteligencia Artificial <br>
Instituto Tecnológico de Chihuahua II

Integrantes: 
- Christian Eduardo Flores Ortega
- Paul Eduardo Neave Durán
- Brandon Federico Lopez Torres

## De qué trata

Este proyecto es un programa que detecta semáforos en un video de manejo, como si fuera la vista desde el parabrisas de un carro, y dice qué color tiene para saber qué hacer:

- Rojo: frena
- Amarillo: precaución
- Verde: avanza


## Cómo funciona

1. El programa abre el video y lo va revisando cuadro por cuadro.
2. Un modelo YOLOv8 busca los semáforos y dice si están en verde, rojo o amarillo.
3. Si el modelo no está muy seguro, esa detección no se toma en cuenta.
4. Para que el aviso no esté cambiando todo el tiempo, se usa el color que más se repitió en los últimos 5 cuadros.
5. Al final se guarda un video nuevo con las cajas dibujadas y el aviso arriba.

## Archivos del proyecto

- `semaforo_auto.py`: el programa principal.
- `modelo/semaforos.pt`: el modelo ya entrenado que detecta semáforos.
- `README.md`: este archivo.
- `.gitignore`: para que no se suban los videos ni archivos de Python que no hacen falta.

## Cómo usarlo

Primero hay que tener Python y bajar el proyecto:

```
git clone https://github.com/evangelizador/turnocturno.git
cd turnocturno
pip install ultralytics opencv-python
```

Después se mete un video de manejo en la carpeta (por ejemplo `prueba1.mp4`) y se corre:

```
python semaforo_auto.py prueba1.mp4
```

## Sobre el modelo

El modelo lo sacamos del repositorio Traffic-Light-Detection-YOLOv8. Tiene licencia MIT. Fue entrenado con unas 1,700 imágenes y reconoce tres cosas: verde, rojo y amarillo.
