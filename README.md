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
- `general`: un YOLOv8 normal (el modelo `yolov8s`), que ya sabe encontrar semáforos, y el color se saca con OpenCV viendo cuál luz está más brillante. Solo revisa la parte de arriba del cuadro, que es donde están los semáforos, para que se vean más grandes.
- `combinado`: primero usa el del profe y, si no ve nada, usa el general. Es el que se usa si no se elige otro.

## Archivos del proyecto

- `semaforo_auto.py`: el programa principal (se corre desde la terminal).
- `detector.py`: la parte de IA, con los tres modos de detección.
- `servidor.py`: servidor sencillo para abrir la página.
- `web/`: la página web (index.html, estilos.css, app.js y la carpeta lib con onnxruntime).
- `pruebas/probar_cuadros.py`: prueba el detector con 60 cuadros reales (30 de noche y 30 de día) que ya tienen anotado el color correcto.
- `RESULTADOS_PRUEBAS.md`: resultados de las pruebas y cómo se escogió la zona de detección.
- `exportar_onnx.py`: pasa los modelos a ONNX para que corran en el navegador (se corre una vez).
- `modelo/semaforos.onnx` y `modelo/yolov8s.onnx`: los modelos ya pasados a ONNX (los crea `exportar_onnx.py`).
- `modelo/semaforos.pt`: el modelo del profe, entrenado para detectar semáforos.
- `modelo/yolov8s.pt`: el YOLOv8 normal que usan los modos `general` y `combinado`.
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

Es una página que simula estar dentro de un carro: el video se ve como parabrisas y abajo está el tablero con el velocímetro y el semáforo detectado. El video no se sube a ningún lado, se elige desde la computadora y se va revisando mientras se reproduce (el modelo corre en el navegador).

Para abrirla, desde la carpeta del proyecto:

```
python servidor.py
```

y en el navegador se entra a `http://localhost:8000/web/index.html`. No hace falta internet.

Cuando detecta rojo el velocímetro baja hasta frenar, con amarillo baja la velocidad y con verde avanza. También tiene aviso por voz y se puede cambiar la confianza mínima.

La página usa el modo combinado igual que el programa de Python: primero el modelo del profe y, si no ve ningún semáforo, el YOLOv8 normal revisando la parte de arriba del cuadro (así detecta los de noche y los lejanos). Si falta `yolov8s.onnx` solo usa el del profe.

## Zona de detección y cómo no inventar semáforos

Para que no marque cosas que no son semáforos, la detección tiene varios filtros (iguales en Python y en la página):

- **Zona:** solo cuenta un semáforo si su centro cae dentro de un rectángulo (en la página se ve punteado). Así se ignoran los de las banquetas, los peatonales y los de otras calles. Está en `ZONA` de `detector.py` y de `web/app.js`.
- **Luz encendida:** se revisa que dentro de la caja haya de verdad una luz roja o verde encendida (o un centro blanco brillante). Si solo está la carcasa amarilla, no se toma como semáforo.
- **Forma:** un semáforo no es ni muy flaco ni muy ancho, así se quitan anuncios y postes.
- **Confirmación:** un color tiene que salir en al menos 2 de los últimos 5 cuadros para creerle.

## Pruebas

Se sacaron 60 cuadros de `prueba1.mp4` (noche) y `prueba2.mp4` (día) y se anotó a ojo el color correcto en cada uno. Para repetir la prueba:

```
python pruebas/probar_cuadros.py
```

Con el modo combinado acierta 58 de 60 (28 de 30 de noche y 30 de 30 de día) y no inventa semáforos. Los detalles están en `RESULTADOS_PRUEBAS.md`.

## Si algo falla

- **"Falta el modelo .onnx":** hay que correr una vez `pip install onnx` y `python exportar_onnx.py`.
- **La página va lenta:** abrirla con `python servidor.py` (así usa varios hilos del procesador) y, si el video es muy pesado (4K), usar uno de menor resolución.
- **"El navegador no pudo reproducir ese video":** el video está en un formato que Chrome no sabe leer (por ejemplo H.265). Hay que pasarlo a MP4 H.264.

## Sobre los modelos

El modelo del profe lo sacamos del repositorio Traffic-Light-Detection-YOLOv8. Tiene licencia MIT. Fue entrenado con unas 1,700 imágenes y reconoce tres cosas: verde, rojo y amarillo.

El modelo `yolov8s.pt` es el YOLOv8 que trae la librería Ultralytics, entrenado con la base de datos COCO, en la que "traffic light" es una de las clases.
