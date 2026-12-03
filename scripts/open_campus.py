"""Open the campus dashboard locally without building or serving untracked data."""
import argparse
import http.server
import mimetypes
from pathlib import Path
from urllib.parse import unquote,urlsplit
import shutil
import threading
import webbrowser

ROOT=Path(__file__).resolve().parent.parent
PAGES={"index.html","docs/离线预览.html","docs/参考图核对页.html","data/layout.csv",
       "models/campus_textured.glb","models/campus_geometry.glb","models/campus_layout.glb"}
mimetypes.add_type("text/javascript",".js")
mimetypes.add_type("model/gltf-binary",".glb")
class CampusHandler(http.server.BaseHTTPRequestHandler):
    def do_HEAD(self): self._asset(False)
    def do_GET(self): self._asset(True)
    def _asset(self,body):
        name=unquote(urlsplit(self.path).path).lstrip("/") or "index.html"
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT) or p.relative_to(ROOT).as_posix()!=name:
            return self.send_error(404)
        if not (name in PAGES or name.startswith("vendor/three/") or
                (name.startswith("refs/official_") and name.count("/")==1)):
            return self.send_error(404)
        if not p.is_file():return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type",mimetypes.guess_type(p.name)[0] or "application/octet-stream")
        self.send_header("Content-Length",str(p.stat().st_size))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        if body:
            try:
                with p.open("rb") as f:shutil.copyfileobj(f,self.wfile)
            except (BrokenPipeError,ConnectionResetError):pass

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--port",type=int,default=8765)
    ap.add_argument("--open",action="store_true")
    args=ap.parse_args()
    with http.server.ThreadingHTTPServer(("127.0.0.1",args.port),CampusHandler) as server:
        url=f"http://127.0.0.1:{server.server_port}/"
        print(url,flush=True)
        if args.open:threading.Timer(.35,lambda:webbrowser.open(url)).start()
        server.serve_forever()
