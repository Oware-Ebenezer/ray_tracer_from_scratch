"""Upload a photo from a phone and see it hung on the wall of the final scene.

From the project root, with the laptop and the phone on the same Wi-Fi:
    python phone_upload.py              # prints a link (and a QR code if `qrcode` is installed)
    python phone_upload.py --port 8080

Open the link on the phone, pick or take a photo, and the page shows the
preview render when it is ready: about 50 s for "Quick" (320x180) or about
3 minutes for "Sharper" (640x360) on a 2-core laptop. Renders run one at a
time; extra uploads wait in a queue.

The link contains a random key, so only people you show it to can upload.
The server is reachable only on your local network and only while it runs.
Stop it with Ctrl+C. Photos and renders are saved in renders/phone/.
"""

import argparse
import io
import json
import os
import queue
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "renders" / "phone"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024   # phone photos are usually 2-8 MB
MAX_PHOTO_SIZE = 1024                 # longest side kept on disk; the texture is shrunk again to 512
QUALITIES = {
    "quick": ["--preview"],                                              # 320x180, 1 sample
    "sharp": ["--width", "640", "--height", "360", "--sampling", "none"],
}
PROGRESS = re.compile(rb"(\d+)/(\d+) rows")


class PhotoError(ValueError):
    """The upload is not a usable photo; the message is shown on the phone."""


def prepare_photo(data, dest, max_size=MAX_PHOTO_SIZE):
    """Check that `data` is an image, rotate it upright, shrink it and save it as PNG at `dest`.

    Re-saving drops EXIF metadata such as the GPS position the phone may have recorded.
    """
    from PIL import Image, ImageOps, UnidentifiedImageError

    if not data:
        raise PhotoError("The upload was empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise PhotoError(f"That file is too big (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((max_size, max_size), Image.LANCZOS)
            dest = Path(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            image.save(dest, format="PNG")
            return image.size
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise PhotoError(
            "Couldn't read that as a picture. Try a JPEG or PNG "
            "(on iPhone: Settings > Camera > Formats > Most Compatible)."
        ) from None


def parse_progress(output):
    """Last 'N/M rows' in renderer output as (N, M), or None."""
    matches = PROGRESS.findall(output)
    if not matches:
        return None
    done, total = matches[-1]
    return int(done), int(total)


def render_command(photo, output, quality="quick"):
    """Command line that renders the final scene with `photo` on the wall."""
    if quality not in QUALITIES:
        raise ValueError(f"quality must be one of {sorted(QUALITIES)}")
    return [sys.executable, str(PROJECT_ROOT / "render_final.py"), *QUALITIES[quality],
            "--photo", str(photo), "--output", str(output)]


def subprocess_runner(job, update):
    """Render `job` with render_final.py, reporting row progress through update(done, total)."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    process = subprocess.Popen(render_command(job["photo"], job["output"], job["quality"]),
                               cwd=PROJECT_ROOT, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = b""
    while True:
        chunk = process.stdout.read1(4096)
        if not chunk:
            break
        log = (log + chunk)[-4096:]
        progress = parse_progress(log)
        if progress:
            update(*progress)
    if process.wait() != 0:
        lines = log.decode(errors="replace").replace("\r", "\n").strip().splitlines()
        raise RuntimeError(lines[-1] if lines else "render failed")


class PhoneUploadApp:
    """Holds the jobs and renders them one at a time on a background thread."""

    def __init__(self, token, out_dir=DEFAULT_OUT_DIR, runner=subprocess_runner):
        self.token = token
        self.out_dir = Path(out_dir)
        self.runner = runner
        self.jobs = {}
        self.lock = threading.Lock()
        self.queue = queue.Queue()
        threading.Thread(target=self._work, daemon=True).start()

    def submit(self, data, quality):
        if quality not in QUALITIES:
            raise PhotoError("Unknown quality.")
        job_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        photo = self.out_dir / f"{job_id}_photo.png"
        prepare_photo(data, photo)
        job = {"id": job_id, "photo": photo, "output": self.out_dir / f"{job_id}_render.png",
               "quality": quality, "state": "queued", "done": 0, "total": 0,
               "started": None, "seconds": None, "message": ""}
        with self.lock:
            self.jobs[job_id] = job
        self.queue.put(job_id)
        return job_id

    def status(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            waiting = [j for j in self.jobs.values() if j["state"] in ("queued", "rendering")]
            ahead = sum(1 for j in waiting if j["id"] < job_id)
            elapsed = time.time() - job["started"] if job["started"] else 0
            return {"state": job["state"], "done": job["done"], "total": job["total"],
                    "ahead": ahead if job["state"] == "queued" else 0,
                    "elapsed": round(elapsed), "seconds": job["seconds"], "message": job["message"]}

    def result_path(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job and job["state"] == "done":
                return job["output"]
        return None

    def _work(self):
        while True:
            job_id = self.queue.get()
            with self.lock:
                job = self.jobs[job_id]
                job["state"], job["started"] = "rendering", time.time()

            def update(done, total):
                with self.lock:
                    job["done"], job["total"] = done, total

            try:
                self.runner(job, update)
                state, message = "done", ""
            except Exception as error:   # report any failure to the phone instead of crashing
                state, message = "error", str(error)
            with self.lock:
                job["state"], job["message"] = state, message
                job["seconds"] = round(time.time() - job["started"], 1)


def make_handler(app):
    prefix = f"/{app.token}"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):   # keep the terminal quiet apart from our own lines
            pass

        def _send(self, code, body, content_type):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, value):
            self._send(code, json.dumps(value).encode(), "application/json")

        def _route(self):
            path = self.path.split("?", 1)[0]
            if path != prefix and not path.startswith(prefix + "/"):
                return None
            return path[len(prefix):] or "/"

        def do_GET(self):
            route = self._route()
            if route is None:
                self._send(404, b"Not found", "text/plain")
            elif route == "/":
                self._send(200, PAGE.replace("{{PREFIX}}", prefix).encode(), "text/html; charset=utf-8")
            elif m := re.fullmatch(r"/status/([\w-]+)", route):
                status = app.status(m.group(1))
                self._json(200, status) if status else self._json(404, {"message": "Unknown job"})
            elif m := re.fullmatch(r"/result/([\w-]+)\.png", route):
                path = app.result_path(m.group(1))
                if path is None or not path.is_file():
                    self._send(404, b"Not ready", "text/plain")
                else:
                    self._send(200, path.read_bytes(), "image/png")
            else:
                self._send(404, b"Not found", "text/plain")

        def do_POST(self):
            route = self._route()
            if route is None or route != "/upload":
                self._send(404, b"Not found", "text/plain")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length > MAX_UPLOAD_BYTES:
                self._json(413, {"message": "That file is too big (limit 20 MB)."})
                return
            data = self.rfile.read(length)
            quality = "sharp" if "quality=sharp" in self.path else "quick"
            try:
                job_id = app.submit(data, quality)
            except PhotoError as error:
                self._json(400, {"message": str(error)})
                return
            print(f"  photo received ({len(data) // 1024} KB, {quality}) -> job {job_id}")
            self._json(200, {"id": job_id})

    return Handler


def lan_ip():
    """This computer's address on the local network (no packet is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def print_qr(url):
    try:
        import qrcode
    except ImportError:
        print("  (pip install qrcode to show a QR code here)")
        return
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.print_ascii(invert=True)


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hang your photo on the wall</title>
<style>
  body { margin: 0; font-family: system-ui, sans-serif; background: #1E1510; color: #F5EEE3; }
  main { max-width: 560px; margin: 0 auto; padding: 24px 20px 48px; }
  h1 { font-size: 26px; margin: 8px 0 6px; }
  p { color: #D9CBB8; line-height: 1.45; }
  .eyebrow { color: #E39A4C; font-size: 13px; letter-spacing: .12em; text-transform: uppercase; font-weight: 600; margin: 0; }
  label.pick { display: block; margin: 20px 0 12px; padding: 18px; border: 2px dashed #8a6f55; border-radius: 12px; text-align: center; font-size: 18px; }
  input[type=file] { display: none; }
  #thumb { display: none; width: 100%; max-height: 200px; object-fit: contain; border-radius: 8px; margin-bottom: 12px; }
  fieldset { border: 0; padding: 0; margin: 0 0 16px; display: flex; gap: 10px; }
  fieldset label { flex: 1; padding: 12px; background: #2E2219; border-radius: 10px; font-size: 15px; }
  button { width: 100%; padding: 16px; font-size: 18px; font-weight: 600; border: 0; border-radius: 12px; background: #C9762A; color: #1E1510; }
  button:disabled { opacity: .5; }
  .bar { height: 10px; background: #2E2219; border-radius: 5px; overflow: hidden; margin: 12px 0; }
  .bar div { height: 100%; width: 0; background: #E39A4C; transition: width .4s; }
  #result { display: none; width: 100%; border-radius: 8px; margin-top: 8px; }
  a { color: #E39A4C; }
  .error { color: #ffb4a0; }
</style></head>
<body><main>
  <p class="eyebrow">Ray tracer class activity</p>
  <h1>Hang your photo on the wall</h1>
  <p>Your photo goes in a frame on the back wall of our final scene. The ray tracer lights it,
     shadows it and reflects it in the brass and glass balls.</p>
  <label class="pick" for="file">Tap to take or choose a photo</label>
  <input id="file" type="file" accept="image/*">
  <img id="thumb" alt="Your chosen photo">
  <fieldset>
    <label><input type="radio" name="q" value="quick" checked> Quick<br><small>320 × 180, ~1 min</small></label>
    <label><input type="radio" name="q" value="sharp"> Sharper<br><small>640 × 360, ~3 min</small></label>
  </fieldset>
  <button id="go" disabled>Render it</button>
  <div id="status" aria-live="polite"></div>
  <div class="bar"><div id="fill"></div></div>
  <img id="result" alt="The final scene with your photo on the wall">
  <p id="links"></p>
</main>
<script>
const $ = id => document.getElementById(id);
let file = null;
$("file").onchange = e => {
  file = e.target.files[0] || null;
  $("go").disabled = !file;
  if (file) { $("thumb").src = URL.createObjectURL(file); $("thumb").style.display = "block"; }
};
$("go").onclick = async () => {
  const q = document.querySelector("input[name=q]:checked").value;
  $("go").disabled = true; $("result").style.display = "none"; $("links").textContent = "";
  $("fill").style.width = "0"; say("Uploading…");
  let r;
  try { r = await fetch("{{PREFIX}}/upload?quality=" + q, { method: "POST", body: file }); }
  catch (e) { return fail("Upload failed. Is the laptop still running phone_upload.py?"); }
  const body = await r.json();
  if (!r.ok) return fail(body.message);
  poll(body.id);
};
function say(t, cls) { $("status").textContent = t; $("status").className = cls || ""; }
function fail(t) { say(t, "error"); $("go").disabled = !file; }
async function poll(id) {
  const s = await (await fetch("{{PREFIX}}/status/" + id)).json();
  if (s.state === "queued") say(s.ahead ? `Waiting: ${s.ahead} render(s) ahead of yours…` : "Starting…");
  if (s.state === "rendering") {
    const pct = s.total ? Math.round(100 * s.done / s.total) : 0;
    $("fill").style.width = pct + "%";
    say(`Tracing rays… ${s.done}/${s.total || "?"} rows, ${s.elapsed}s`);
  }
  if (s.state === "error") return fail("The render failed: " + s.message);
  if (s.state === "done") {
    $("fill").style.width = "100%";
    say(`Done in ${s.seconds}s.`);
    const url = "{{PREFIX}}/result/" + id + ".png";
    $("result").src = url; $("result").style.display = "block";
    $("links").innerHTML = `<a href="${url}" download="ray_traced_photo.png">Save the image</a> · pick another photo to try again`;
    $("go").disabled = !file;
    return;
  }
  setTimeout(() => poll(id), 1500);
}
</script>
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    app = PhoneUploadApp(secrets.token_urlsafe(6), args.out_dir)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(app))
    url = f"http://{lan_ip()}:{server.server_port}/{app.token}/"
    print("Open this on a phone on the same Wi-Fi:\n")
    print(f"  {url}\n")
    print_qr(url)
    print(f"\nPhotos and renders go to {args.out_dir}. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
