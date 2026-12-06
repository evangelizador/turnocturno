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

### Modos de detección (versión 2)

El modelo que nos dio el profe funciona bien con semáforos cercanos y con buena luz, pero en las pruebas de noche o con semáforos lejanos no los veía. Por eso ahora hay tres modos:

- `profe`: solo el modelo del profe (el de la versión 1).
- `general`: un YOLOv8 normal, que ya sabe encontrar semáforos, y el color se saca con OpenCV viendo cuál luz está más brillante.
- `combinado`: primero usa el del profe y, si no ve nada, usa el general. Es el que se usa si no se elige otro.

## Archivos del proyecto

- `semaforo_auto.py`: el programa principal (se corre desde la terminal).
- `detector.py`: la parte de IA, con los tres modos de detección.
- `app.py`: la página web.
- `modelo/semaforos.pt`: el modelo del profe, entrenado para detectar semáforos.
- `modelo/yolov8n.pt`: el YOLOv8 normal que usan los modos `general` y `combinado`.
- `requirements.txt`: las librerías que hay que instalar.
- `README.md`: este archivo.
- `.gitignore`: para que no se suban los videos ni archivos de Python que no hacen falta.

## Cómo usarlo

Primero hay que tener Python y bajar el proyecto:

```
git clone https://github.com/evangelizador/turnocturno.git
cd turnocturno
pip install -r requirements.txt
```

Después se mete un video de manejo en la carpeta y se corre:

```
python semaforo_auto.py prueba1.mp4
```

Se le puede decir cuántos segundos revisar, desde qué segundo empezar y qué modo usar. Por ejemplo, 30 segundos desde el segundo 120 con el modo del profe:

```
python semaforo_auto.py prueba1.mp4 30 120 profe
```

## Página web

Para abrirla:

```
streamlit run app.py
```

Tiene dos pestañas:

- **Analizar video:** se elige un video de la carpeta, el modo y cuántos segundos revisar. Va mostrando el video con la detección y un aviso grande de color.
- **Revisar aciertos:** saca varios cuadros del video y uno marca si el programa acertó o no. Al final calcula el porcentaje de aciertos, que sirve para la tabla de pruebas del reporte.

## Sobre los modelos

El modelo del profe lo sacamos del repositorio Traffic-Light-Detection-YOLOv8. Tiene licencia MIT. Fue entrenado con unas 1,700 imágenes y reconoce tres cosas: verde, rojo y amarillo.

El modelo `yolov8n.pt` es el YOLOv8 que trae la librería Ultralytics, entrenado con la base de datos COCO, en la que "traffic light" es una de las clases.
