// =====================================================================
//  Turnocturno - Detector de semáforos en el navegador
//  Usa el mismo modelo YOLOv8 del proyecto (modelo/semaforos.pt),
//  exportado a ONNX para poder correrlo con JavaScript (onnxruntime-web).
// =====================================================================

// ---------- configuración ----------
const RUTA_MODELO = "../modelo/semaforos.onnx";
// modelo general (YOLOv8 normal): ayuda con semáforos de noche, chicos o lejanos
const RUTA_MODELO_GENERAL = "../modelo/yolov8s.onnx";
const GENERAL_ANCHO = 1280;     // el modelo general revisa solo la parte de arriba del cuadro,
const GENERAL_ALTO = 448;       // por eso su entrada es ancha (1280x448) y no cuadrada
const FRANJA_ARRIBA = 0.62;     // se revisa el 62% de arriba, ahí están los semáforos
const CONFIANZA_GENERAL = 0.25;  // más alto = menos falsos semáforos (con 0.1 detectaba luces que no eran)
const CLASE_SEMAFORO = 9;       // en COCO la clase 9 es "traffic light"

// ZONA DE DETECCIÓN: solo se toman en cuenta los semáforos cuyo centro cae dentro de este rectángulo
// (valores de 0 a 1 respecto al tamaño del video). Así se ignoran los de las banquetas, los peatonales,
// los de otras calles, etc. Se puede cambiar para hacerla más grande o más chica.
const ZONA = { x1: 0.22, x2: 0.85, y1: 0.0, y2: 0.50 };
const TAMANO = 640;            // el modelo se entrenó con imágenes de 640x640
const IOU_MINIMO = 0.45;       // para quitar cajas repetidas (NMS)
const CUADROS_HISTORIAL = 5;   // igual que en Python: color más repetido en 5 cuadros

// orden de las clases del modelo (sacado de semaforos.pt)
const CLASES = ["green", "red", "yellow"];

const INFO = {
  red:     { aviso: "ROJO: FRENA",          accion: "FRENA",       voz: "Rojo, frena",            color: "#ff3b3b", velocidad: 0,  auto: "Frenando" },
  yellow:  { aviso: "AMARILLO: PRECAUCIÓN", accion: "PRECAUCIÓN",  voz: "Amarillo, precaución",   color: "#ffc928", velocidad: 25, auto: "Bajando velocidad" },
  green:   { aviso: "VERDE: AVANZA",        accion: "AVANZA",      voz: "Verde, avanza",          color: "#22e06b", velocidad: 60, auto: "Avanzando" },
  ninguno: { aviso: "SIN SEMÁFORO A LA VISTA", accion: "—",        voz: "",                       color: "#8a93a3", velocidad: 45, auto: "Crucero" },
};

// ---------- elementos de la página ----------
const $ = (id) => document.getElementById(id);
const video = $("video");
const capa = $("capa");
const ctx = capa.getContext("2d");
const parabrisas = $("parabrisas");

// canvas oculto donde se prepara la imagen para el modelo
const lienzoModelo = document.createElement("canvas");
lienzoModelo.width = TAMANO;
lienzoModelo.height = TAMANO;
const ctxModelo = lienzoModelo.getContext("2d", { willReadFrequently: true });

// canvas oculto para el modelo general (la franja de arriba del cuadro)
const lienzoGeneral = document.createElement("canvas");
lienzoGeneral.width = GENERAL_ANCHO;
lienzoGeneral.height = GENERAL_ALTO;
const ctxGeneral = lienzoGeneral.getContext("2d", { willReadFrequently: true });

// ---------- estado ----------
let sesion = null;              // el modelo del profe
let sesionGeneral = null;       // el modelo general (puede faltar)
let ocupado = false;            // true mientras el modelo analiza un cuadro
let flujoCamara = null;
let cajas = [];                 // detecciones del último cuadro
let ultimosColores = [];
let colorActual = "ninguno";
let velocidad = 0;
let confianzaMinima = 0.4;
const cuenta = { red: 0, yellow: 0, green: 0, ninguno: 0 };
let cuadrosAnalizados = 0;

// =====================================================================
//  1. Cargar el modelo
// =====================================================================
const hayOrt = typeof ort !== "undefined";
if (hayOrt) {
  ort.env.wasm.wasmPaths = new URL("lib/", location.href).href;   // onnxruntime guardado en web/lib (no necesita internet)
  // el modelo corre en un worker aparte para que la página no se trabe mientras analiza
  ort.env.wasm.proxy = true;
  // con servidor.py hay varios hilos disponibles (crossOriginIsolated); con otro servidor solo 1
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
}

async function crearSesion(origen) {
  return ort.InferenceSession.create(origen, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
}

async function cargarModelo() {
  if (!hayOrt) {
    ponerEstadoModelo("error", "No cargó onnxruntime (revisa web/lib)");
    return;
  }
  ponerEstadoModelo("cargando", "Cargando modelo…");
  try {
    const respuesta = await fetch(RUTA_MODELO);
    if (!respuesta.ok) throw new Error("no se encontró " + RUTA_MODELO);
    const datos = new Uint8Array(await respuesta.arrayBuffer());
    sesion = await crearSesion(datos);
    modeloListo();
    cargarModeloGeneral();
  } catch (error) {
    console.warn("No se pudo cargar el modelo automáticamente:", error);
    ponerEstadoModelo("error", "Falta el modelo .onnx");
    $("caja-modelo").classList.remove("oculto");
  }
}

async function cargarModeloGeneral() {
  try {
    const respuesta = await fetch(RUTA_MODELO_GENERAL);
    if (!respuesta.ok) throw new Error("no se encontró " + RUTA_MODELO_GENERAL);
    sesionGeneral = await crearSesion(new Uint8Array(await respuesta.arrayBuffer()));
    ponerEstadoModelo("listo", "Modelo listo + noche");
  } catch (error) {
    console.warn("Sin modelo general (solo funciona el del profe):", error);
    ponerEstadoModelo("listo", "Modelo listo (sin modo noche)");
  }
}

// por si la página se abre sin servidor: el usuario elige el archivo .onnx a mano
$("entrada-modelo").addEventListener("change", async (e) => {
  const archivo = e.target.files[0];
  if (!archivo) return;
  ponerEstadoModelo("cargando", "Cargando modelo…");
  try {
    const datos = new Uint8Array(await archivo.arrayBuffer());
    sesion = await crearSesion(datos);
    modeloListo();
    $("caja-modelo").classList.add("oculto");
  } catch (error) {
    console.error(error);
    ponerEstadoModelo("error", "Ese archivo no es un modelo válido");
  }
});

function modeloListo() {
  ponerEstadoModelo("listo", "Modelo listo");
  // calentar el modelo con un cuadro vacío para que el primero no tarde tanto
  const vacio = new ort.Tensor("float32", new Float32Array(3 * TAMANO * TAMANO), [1, 3, TAMANO, TAMANO]);
  sesion.run({ [sesion.inputNames[0]]: vacio }).catch(() => {});
}

function ponerEstadoModelo(clase, texto) {
  const el = $("estado-modelo");
  el.className = "estado-modelo " + clase;
  el.textContent = texto;
}

// =====================================================================
//  2. Fuentes de video: archivo o cámara
// =====================================================================
function detenerCamara() {
  if (flujoCamara) {
    flujoCamara.getTracks().forEach((t) => t.stop());
    flujoCamara = null;
  }
}

let direccionVideo = null;      // dirección temporal del video elegido (se libera al cambiar de video)

function esVideo(archivo) {
  // algunos videos (.mkv, .mov) llegan sin tipo, por eso también se revisa la extensión
  return archivo.type.startsWith("video") || /\.(mp4|webm|mov|mkv|avi|m4v|ogv)$/i.test(archivo.name);
}

function abrirVideo(archivo) {
  if (!archivo) return;
  if (!esVideo(archivo)) { alertaHud("ESE ARCHIVO NO ES UN VIDEO"); return; }
  detenerCamara();
  video.srcObject = null;
  if (direccionVideo) URL.revokeObjectURL(direccionVideo);
  direccionVideo = URL.createObjectURL(archivo);
  video.src = direccionVideo;
  video.loop = false;
  iniciarRecorrido();
}

async function abrirCamara() {
  try {
    flujoCamara = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 } },
      audio: false,
    });
    video.removeAttribute("src");
    video.srcObject = flujoCamara;
    iniciarRecorrido();
  } catch (error) {
    alertaHud("No se pudo abrir la cámara");
    console.error(error);
  }
}

function iniciarRecorrido() {
  reiniciarConteo();
  $("pantalla-inicio").classList.add("oculto");
  $("boton-pausa").disabled = false;
  $("boton-pausa").textContent = "Pausa";
  video.play();
}

function reiniciarConteo() {
  for (const c in cuenta) cuenta[c] = 0;
  cuadrosAnalizados = 0;
  ultimosColores = [];
  cajas = [];
  cambiarColor("ninguno", 0);
  actualizarEstadisticas();
}

$("entrada-video").addEventListener("change", (e) => abrirVideo(e.target.files[0]));
$("entrada-video-2").addEventListener("change", (e) => abrirVideo(e.target.files[0]));
$("boton-camara").addEventListener("click", abrirCamara);
$("boton-camara-2").addEventListener("click", abrirCamara);

$("boton-pausa").addEventListener("click", () => {
  if (video.paused) { video.play(); $("boton-pausa").textContent = "Pausa"; }
  else              { video.pause(); $("boton-pausa").textContent = "Seguir"; }
});

video.addEventListener("error", () => {
  // pasa, por ejemplo, con videos H.265/HEVC que el navegador no sabe reproducir
  if (!video.currentSrc && !video.srcObject) return;
  $("boton-pausa").disabled = true;
  alertaHud("EL NAVEGADOR NO PUDO REPRODUCIR ESE VIDEO (PRUEBA CON MP4 H.264)");
});

video.addEventListener("ended", () => {
  $("boton-pausa").textContent = "Repetir";
  alertaHud("FIN DEL RECORRIDO");
});

// arrastrar y soltar un video en el parabrisas
parabrisas.addEventListener("dragover", (e) => { e.preventDefault(); parabrisas.classList.add("arrastrando"); });
parabrisas.addEventListener("dragleave", () => parabrisas.classList.remove("arrastrando"));
parabrisas.addEventListener("drop", (e) => {
  e.preventDefault();
  parabrisas.classList.remove("arrastrando");
  abrirVideo(e.dataTransfer.files[0]);
});

$("rango-confianza").addEventListener("input", (e) => {
  confianzaMinima = parseFloat(e.target.value);
  $("valor-confianza").textContent = confianzaMinima.toFixed(2);
});

// =====================================================================
//  3. Preparar el cuadro para el modelo (letterbox a 640x640)
// =====================================================================
function prepararCuadro() {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const escala = Math.min(TAMANO / vw, TAMANO / vh);
  const nw = Math.round(vw * escala);
  const nh = Math.round(vh * escala);
  const padX = (TAMANO - nw) / 2;
  const padY = (TAMANO - nh) / 2;

  // fondo gris como lo hace YOLO y el cuadro centrado
  ctxModelo.fillStyle = "rgb(114,114,114)";
  ctxModelo.fillRect(0, 0, TAMANO, TAMANO);
  ctxModelo.drawImage(video, padX, padY, nw, nh);

  const pixeles = ctxModelo.getImageData(0, 0, TAMANO, TAMANO).data;
  const area = TAMANO * TAMANO;
  const entrada = new Float32Array(3 * area);
  // de RGBA intercalado a 3 canales separados (R, G, B) entre 0 y 1
  for (let i = 0; i < area; i++) {
    entrada[i]            = pixeles[i * 4]     / 255;
    entrada[i + area]     = pixeles[i * 4 + 1] / 255;
    entrada[i + area * 2] = pixeles[i * 4 + 2] / 255;
  }
  return { tensor: new ort.Tensor("float32", entrada, [1, 3, TAMANO, TAMANO]), escala, padX, padY };
}

// =====================================================================
//  4. Leer la salida del modelo
//     YOLOv8 regresa [1, 4 + clases, 8400]: cx, cy, w, h y un puntaje por clase
// =====================================================================
function leerSalida(salida, escala, padX, padY, vw, vh) {
  const datos = salida.data;
  let [, filas, columnas] = salida.dims;
  let transpuesta = false;
  if (filas > columnas) { [filas, columnas] = [columnas, filas]; transpuesta = true; }
  const numClases = filas - 4;
  const valor = (f, c) => (transpuesta ? datos[c * filas + f] : datos[f * columnas + c]);

  const candidatas = [];
  for (let c = 0; c < columnas; c++) {
    let mejorClase = 0;
    let mejorPuntaje = 0;
    for (let k = 0; k < numClases; k++) {
      const p = valor(4 + k, c);
      if (p > mejorPuntaje) { mejorPuntaje = p; mejorClase = k; }
    }
    if (mejorPuntaje < confianzaMinima) continue;

    const cx = valor(0, c), cy = valor(1, c), w = valor(2, c), h = valor(3, c);
    // regresar las coordenadas al tamaño original del video
    const x1 = Math.max(0, (cx - w / 2 - padX) / escala);
    const y1 = Math.max(0, (cy - h / 2 - padY) / escala);
    const x2 = Math.min(vw, (cx + w / 2 - padX) / escala);
    const y2 = Math.min(vh, (cy + h / 2 - padY) / escala);
    candidatas.push({ x1, y1, x2, y2, confianza: mejorPuntaje, clase: CLASES[mejorClase] || "clase" + mejorClase });
  }
  return nms(candidatas);
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

// Non-Maximum Suppression: si dos cajas de la misma clase se enciman mucho, se queda la mejor
function nms(lista) {
  lista.sort((a, b) => b.confianza - a.confianza);
  const finales = [];
  for (const caja of lista) {
    const repetida = finales.some((f) => f.clase === caja.clase && iou(f, caja) > IOU_MINIMO);
    if (!repetida) finales.push(caja);
    if (finales.length >= 50) break;
  }
  return finales;
}

// =====================================================================
//  4b. Modelo general (YOLOv8 normal) para semáforos de noche o lejanos.
//      Mismo método que detector.py: revisa la franja de arriba, saca los
//      semáforos (clase 9) y el color se ve con los pixeles más brillantes.
// =====================================================================
function colorDelRecorte(datos) {
  // datos: pixeles RGBA de la caja. Se cuentan los pixeles brillantes por color (como en OpenCV: H de 0 a 179)
  let rojo = 0, amarillo = 0, verde = 0, luces = 0;
  for (let i = 0; i < datos.length; i += 4) {
    const r = datos[i], g = datos[i + 1], b = datos[i + 2];
    const v = Math.max(r, g, b);
    const mn = Math.min(r, g, b);
    if (v <= 180) continue;
    const s = (v - mn) / v * 255;
    if (s <= 70) continue;
    const d = v - mn;
    let h;
    if (v === r) h = 60 * (((g - b) / d) % 6);
    else if (v === g) h = 60 * ((b - r) / d + 2);
    else h = 60 * ((r - g) / d + 4);
    if (h < 0) h += 360;
    h = h / 2;
    luces++;
    if (h < 10 || h > 165) rojo++;
    else if (h < 35) amarillo++;
    else if (h < 100) verde++;
  }
  if (luces < 3) return null;      // ninguna luz encendida: no parece semáforo
  if (Math.max(rojo, amarillo, verde) === rojo) return "red";
  if (Math.max(amarillo, verde) === amarillo) return "yellow";
  return "green";
}

async function detectarGeneral(vw, vh) {
  const sw = vw, sh = Math.round(vh * FRANJA_ARRIBA);
  const escala = Math.min(GENERAL_ANCHO / sw, GENERAL_ALTO / sh);
  const nw = Math.round(sw * escala), nh = Math.round(sh * escala);
  const padX = Math.floor((GENERAL_ANCHO - nw) / 2), padY = Math.floor((GENERAL_ALTO - nh) / 2);

  ctxGeneral.fillStyle = "rgb(114,114,114)";
  ctxGeneral.fillRect(0, 0, GENERAL_ANCHO, GENERAL_ALTO);
  ctxGeneral.drawImage(video, 0, 0, sw, sh, padX, padY, nw, nh);

  const pixeles = ctxGeneral.getImageData(0, 0, GENERAL_ANCHO, GENERAL_ALTO).data;
  const area = GENERAL_ANCHO * GENERAL_ALTO;
  const entrada = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    entrada[i]            = pixeles[i * 4]     / 255;
    entrada[i + area]     = pixeles[i * 4 + 1] / 255;
    entrada[i + area * 2] = pixeles[i * 4 + 2] / 255;
  }
  const tensor = new ort.Tensor("float32", entrada, [1, 3, GENERAL_ALTO, GENERAL_ANCHO]);
  const salida = (await sesionGeneral.run({ [sesionGeneral.inputNames[0]]: tensor }))[sesionGeneral.outputNames[0]];

  // salida: [1, 84, N]. Las filas 0-3 son la caja y la fila 4+9 es el puntaje de "traffic light"
  const N = salida.dims[2];
  const d = salida.data;
  const candidatas = [];
  for (let c = 0; c < N; c++) {
    const p = d[(4 + CLASE_SEMAFORO) * N + c];
    if (p < CONFIANZA_GENERAL) continue;
    const cx = d[c], cy = d[N + c], w = d[2 * N + c], h = d[3 * N + c];
    const x1 = Math.max(0, Math.round((cx - w / 2 - padX) / escala));
    const y1 = Math.max(0, Math.round((cy - h / 2 - padY) / escala));
    const x2 = Math.min(sw, Math.round((cx + w / 2 - padX) / escala));
    const y2 = Math.min(sh, Math.round((cy + h / 2 - padY) / escala));
    const ancho = x2 - x1, alto = y2 - y1;
    // un semáforo no es ni muy flaco ni muy ancho (así se quitan anuncios, postes, etc.)
    if (ancho < 4 || alto < 4 || alto / ancho > 4 || alto / ancho < 0.3) continue;
    candidatas.push({ x1, y1, x2, y2, confianza: p, clase: "?" });
  }
  const buenas = nms(candidatas).slice(0, 15);

  // ¿es de noche? (brillo promedio de la franja). De noche la carcasa amarilla no se ve y no confunde.
  let suma = 0, muestras = 0;
  for (let i = 0; i < pixeles.length; i += 64) { suma += (pixeles[i] + pixeles[i + 1] + pixeles[i + 2]) / 3; muestras++; }
  const esNoche = suma / muestras < 70;

  const finales = [];
  for (const b of buenas) {
    // el color se saca de la imagen ya preparada (mismos pixeles que vio el modelo)
    const rx = Math.round(b.x1 * escala + padX), ry = Math.round(b.y1 * escala + padY);
    const rw = Math.max(1, Math.round((b.x2 - b.x1) * escala)), rh = Math.max(1, Math.round((b.y2 - b.y1) * escala));
    const recorte = ctxGeneral.getImageData(rx, ry, rw, rh).data;
    const colorLuces = colorDelRecorte(recorte);
    if (!colorLuces) continue;
    // de día se comprueba que haya una luz encendida de verdad (si no, es solo la carcasa amarilla)
    let color = validarLuz(b, colorLuces);
    if (!color && (colorLuces !== "yellow" || esNoche)) color = colorLuces;
    if (color) { b.clase = color; finales.push(b); }
  }
  return finales;
}

// =====================================================================
//  5a. Filtros para quitar semáforos falsos
// =====================================================================
function dentroDeZona(c, vw, vh) {
  const cx = (c.x1 + c.x2) / 2 / vw;
  const cy = (c.y1 + c.y2) / 2 / vh;
  return cx >= ZONA.x1 && cx <= ZONA.x2 && cy >= ZONA.y1 && cy <= ZONA.y2;
}

// Un semáforo de verdad tiene una luz ENCENDIDA. Un semáforo apagado, visto de lado o de otro
// carril solo tiene la carcasa (amarilla casi siempre) y el modelo lo confunde con "amarillo".
// Se cuentan los pixeles de la luz: rojo fuerte, verde fuerte y centro blanco brillante.
const lienzoRecorte = document.createElement("canvas");
const ctxRecorte = lienzoRecorte.getContext("2d", { willReadFrequently: true });

function validarLuz(c, colorModelo) {
  const w = Math.max(1, Math.round(c.x2 - c.x1)), h = Math.max(1, Math.round(c.y2 - c.y1));
  lienzoRecorte.width = w;
  lienzoRecorte.height = h;
  ctxRecorte.drawImage(video, c.x1, c.y1, w, h, 0, 0, w, h);   // recorte con la resolución original del video
  const datos = ctxRecorte.getImageData(0, 0, w, h).data;

  let rojo = 0, verde = 0, blanco = 0;
  for (let i = 0; i < datos.length; i += 4) {
    const r = datos[i], g = datos[i + 1], b = datos[i + 2];
    const v = Math.max(r, g, b), d = v - Math.min(r, g, b);
    const s = v === 0 ? 0 : d / v * 255;
    if (s < 60 && v > 235) { blanco++; continue; }            // centro blanco de una luz encendida
    if (v < 140 || d === 0) continue;
    let tono;
    if (v === r) tono = 60 * (((g - b) / d) % 6);
    else if (v === g) tono = 60 * ((b - r) / d + 2);
    else tono = 60 * ((r - g) / d + 4);
    if (tono < 0) tono += 360;
    tono /= 2;                                                  // como OpenCV: de 0 a 179
    if ((tono < 8 || tono > 170) && s > 110) rojo++;
    else if (tono > 40 && tono < 90 && s > 80) verde++;
  }
  const area = w * h;
  const minimoLuz = Math.max(8, area * 0.015);
  if (rojo >= minimoLuz && rojo >= verde) return "red";       // rojo o verde fuerte gana sobre "amarillo" (la carcasa)
  if (verde >= minimoLuz) return "green";
  if (blanco >= Math.max(6, area * 0.01)) return colorModelo;   // luz encendida de otro color (amarillo)
  return null;                                                  // no hay luz encendida: no es un semáforo prendido
}

// =====================================================================
//  5. Analizar un cuadro
// =====================================================================
async function detectar() {
  ocupado = true;
  try {
    const inicio = performance.now();
    const vw = video.videoWidth, vh = video.videoHeight;
    const { tensor, escala, padX, padY } = prepararCuadro();
    const resultado = await sesion.run({ [sesion.inputNames[0]]: tensor });
    let lista = leerSalida(resultado[sesion.outputNames[0]], escala, padX, padY, vw, vh);
    // solo los que están dentro de la zona y tienen una luz encendida de verdad
    lista = lista.filter((c) => dentroDeZona(c, vw, vh));
    const validas = [];
    for (const c of lista) {
      const color = validarLuz(c, c.clase);
      if (color) { c.clase = color; validas.push(c); }
    }
    lista = validas;
    // modo combinado (igual que en Python): si el del profe no ve nada, se usa el general
    if (lista.length === 0 && sesionGeneral) {
      lista = (await detectarGeneral(vw, vh)).filter((c) => dentroDeZona(c, vw, vh));
    }
    // el principal es el más grande y seguro (el más cercano a nosotros)
    const puntaje = (c) => c.confianza * Math.sqrt((c.x2 - c.x1) * (c.y2 - c.y1));
    lista.sort((p, q) => puntaje(q) - puntaje(p));
    cajas = lista;
    $("ms").textContent = Math.round(performance.now() - inicio);

    const mejor = cajas[0] || null;

    // color más repetido en los últimos 5 cuadros (para que no parpadee)
    ultimosColores.push(mejor ? mejor.clase : null);
    if (ultimosColores.length > CUADROS_HISTORIAL) ultimosColores.shift();
    let colorFinal = "ninguno";
    let masRepetido = 0;
    for (const c of ["red", "yellow", "green"]) {
      const veces = ultimosColores.filter((x) => x === c).length;
      if (veces > masRepetido) { masRepetido = veces; colorFinal = c; }
    }

    // para confirmar un color tiene que salir en al menos 2 de los últimos 5 cuadros (quita detecciones de un solo cuadro)
    if (masRepetido < 2) colorFinal = "ninguno";

    cuadrosAnalizados++;
    cuenta[colorFinal]++;
    cambiarColor(colorFinal, mejor ? mejor.confianza : 0);
    actualizarEstadisticas();
  } catch (error) {
    console.error("Error al analizar el cuadro:", error);
  }
  ocupado = false;
}

// =====================================================================
//  6. Actualizar la cabina
// =====================================================================
function cambiarColor(color, confianza) {
  const info = INFO[color];
  $("confianza").textContent = color === "ninguno" ? "Confianza: —" : "Confianza: " + Math.round(confianza * 100) + "%";
  if (color === colorActual) return;

  colorActual = color;
  document.body.className = "estado-" + color;
  $("hud").className = "hud " + color;
  $("hud-texto").textContent = info.aviso;
  $("accion").textContent = info.accion;
  for (const c of ["red", "yellow", "green"]) {
    $("luz-" + c).classList.toggle("encendida", c === color);
  }
  if (color !== "ninguno") hablar(info.voz);
  if (color === "red") pitido();
}

function alertaHud(texto) {
  $("hud-texto").textContent = texto;
  colorActual = "";   // para que el siguiente cambio sí se aplique
}

function actualizarEstadisticas() {
  for (const c in cuenta) $("cuenta-" + c).textContent = cuenta[c];
  $("cuadros").textContent = cuadrosAnalizados;
}

// el auto acelera o frena según el semáforo
function actualizarVelocidad() {
  const enMovimiento = !video.paused && !video.ended && (video.src || video.srcObject);
  const objetivo = enMovimiento ? (INFO[colorActual] || INFO.ninguno).velocidad : 0;
  const ritmo = objetivo < velocidad ? (colorActual === "red" ? 0.06 : 0.03) : 0.015;
  velocidad += (objetivo - velocidad) * ritmo;
  if (Math.abs(objetivo - velocidad) < 0.05) velocidad = objetivo;

  const maxima = 120;
  const fraccion = Math.min(velocidad / maxima, 1);
  $("velocidad").textContent = Math.round(velocidad);
  $("aguja").style.transform = `rotate(${-135 + fraccion * 270}deg)`;
  $("medidor-arco").style.strokeDashoffset = 377 * (1 - fraccion);
  $("accion-auto").textContent = velocidad < 1 ? "Detenido" : (INFO[colorActual] || INFO.ninguno).auto;
}

// dibujar las cajas encima del video (el video usa object-fit: cover)
function dibujarCajas() {
  const dpr = window.devicePixelRatio || 1;
  const ancho = capa.clientWidth, alto = capa.clientHeight;
  if (capa.width !== ancho * dpr || capa.height !== alto * dpr) {
    capa.width = ancho * dpr;
    capa.height = alto * dpr;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, ancho, alto);
  if (!$("chk-cajas").checked || !video.videoWidth) return;

  const escala = Math.max(ancho / video.videoWidth, alto / video.videoHeight);
  const offX = (ancho - video.videoWidth * escala) / 2;
  const offY = (alto - video.videoHeight * escala) / 2;

  // la zona de detección (rectángulo punteado)
  ctx.save();
  ctx.setLineDash([8, 8]);
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = "rgba(255,255,255,.35)";
  ctx.strokeRect(ZONA.x1 * video.videoWidth * escala + offX, ZONA.y1 * video.videoHeight * escala + offY,
                 (ZONA.x2 - ZONA.x1) * video.videoWidth * escala, (ZONA.y2 - ZONA.y1) * video.videoHeight * escala);
  ctx.restore();

  ctx.lineWidth = 3;
  ctx.font = "700 13px Orbitron, sans-serif";
  for (const c of cajas) {
    const x = c.x1 * escala + offX, y = c.y1 * escala + offY;
    const w = (c.x2 - c.x1) * escala, h = (c.y2 - c.y1) * escala;
    const color = (INFO[c.clase] || INFO.ninguno).color;

    ctx.strokeStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 0;
    ctx.strokeRect(x, y, w, h);
    ctx.shadowBlur = 0;

    const texto = `${c.clase} ${c.confianza.toFixed(2)}`;
    const tw = ctx.measureText(texto).width + 10;
    const ty = y > 22 ? y - 20 : y + h;
    ctx.fillStyle = color;
    ctx.fillRect(x - 1.5, ty, tw, 20);
    ctx.fillStyle = "#05070a";
    ctx.fillText(texto, x + 4, ty + 15);
  }
}

// =====================================================================
//  7. Voz y sonido
// =====================================================================
function hablar(texto) {
  if (!$("chk-voz").checked || !("speechSynthesis" in window) || !texto) return;
  speechSynthesis.cancel();
  const frase = new SpeechSynthesisUtterance(texto);
  frase.lang = "es-MX";
  speechSynthesis.speak(frase);
}

let audio = null;
function pitido() {
  if (!$("chk-voz").checked) return;
  audio = audio || new AudioContext();
  const osc = audio.createOscillator();
  const vol = audio.createGain();
  osc.frequency.value = 880;
  vol.gain.setValueAtTime(0.15, audio.currentTime);
  vol.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.35);
  osc.connect(vol).connect(audio.destination);
  osc.start();
  osc.stop(audio.currentTime + 0.35);
}

// =====================================================================
//  7b. Volante interactivo: se arrastra para girarlo, al soltarlo regresa al centro.
//      Si se da clic en el centro (la T) suena la bocina.
// =====================================================================
const volante = document.querySelector(".volante");
const volanteSvg = document.querySelector(".volante-svg");
let giroVolante = 0;
let anguloInicial = null;

function anguloDelPuntero(e) {
  const r = volanteSvg.getBoundingClientRect();
  return Math.atan2(e.clientY - (r.top + r.height / 2), e.clientX - (r.left + r.width / 2)) * 180 / Math.PI;
}

function bocina() {
  audio = audio || new AudioContext();
  const osc = audio.createOscillator();
  const osc2 = audio.createOscillator();
  const vol = audio.createGain();
  osc.type = osc2.type = "square";
  osc.frequency.value = 400;
  osc2.frequency.value = 500;
  vol.gain.setValueAtTime(0.08, audio.currentTime);
  vol.gain.setValueAtTime(0.08, audio.currentTime + 0.3);
  vol.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.4);
  osc.connect(vol); osc2.connect(vol); vol.connect(audio.destination);
  osc.start(); osc2.start();
  osc.stop(audio.currentTime + 0.4); osc2.stop(audio.currentTime + 0.4);
}

volante.addEventListener("pointerdown", (e) => {
  const r = volanteSvg.getBoundingClientRect();
  const dx = e.clientX - (r.left + r.width / 2);
  const dy = e.clientY - (r.top + r.height / 2);
  if (Math.hypot(dx, dy) < r.width * 0.16) bocina();   // clic en el centro: bocina
  volante.setPointerCapture(e.pointerId);
  volante.classList.add("girando");
  anguloInicial = anguloDelPuntero(e);
});

volante.addEventListener("pointermove", (e) => {
  if (anguloInicial === null) return;
  const ahora = anguloDelPuntero(e);
  let delta = ahora - anguloInicial;
  if (delta > 180) delta -= 360;      // para que no pegue el salto al cruzar los 180 grados
  if (delta < -180) delta += 360;
  anguloInicial = ahora;
  giroVolante = Math.max(-135, Math.min(135, giroVolante + delta));
  volanteSvg.style.transform = `rotate(${giroVolante}deg)`;
});

function soltarVolante() {
  anguloInicial = null;
  giroVolante = 0;
  volante.classList.remove("girando");
  volanteSvg.style.transform = "rotate(0deg)";   // regresa solito al centro
}
volante.addEventListener("pointerup", soltarVolante);
volante.addEventListener("pointercancel", soltarVolante);

// =====================================================================
//  8. Ciclo principal
// =====================================================================
function reloj() {
  const ahora = new Date();
  $("reloj").textContent = ahora.toLocaleTimeString("es-MX", { hour: "2-digit", minute: "2-digit" });
}

function ciclo() {
  requestAnimationFrame(ciclo);
  actualizarVelocidad();
  dibujarCajas();
  const hayCuadro = video.readyState >= 2 && !video.paused && !video.ended;
  if (sesion && hayCuadro && !ocupado) detectar();
}

reloj();
setInterval(reloj, 10000);
cargarModelo();
ciclo();
