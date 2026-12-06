# Servidor sencillo para abrir la página web del proyecto.
# Es igual que "python -m http.server", pero manda dos encabezados extra
# que permiten usar varios hilos del procesador y así la detección va más rápido.
#
# Uso:  python servidor.py
# Luego abrir  http://localhost:8000/web/index.html

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class Servidor(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


if __name__ == "__main__":
    print("Página lista en http://localhost:8000/web/index.html  (Ctrl+C para cerrar)")
    ThreadingHTTPServer(("", 8000), Servidor).serve_forever()
