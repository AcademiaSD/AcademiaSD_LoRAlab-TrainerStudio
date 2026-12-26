# -*- coding: utf-8 -*-
"""
trainer_stream.py — Entrenamiento desacoplado del navegador.
Training decoupled from the browser.

El script de entrenamiento y la lectura de su consola viven en un hilo del servidor, no en la
petición HTTP que abre la pestaña: cerrarla ya no cierra la tubería (el proceso hijo moría al
cerrarse el pipe) y la salida queda accesible para cualquier navegador (backlog en memoria +
settings/trainer_console_<id>.log en disco).

Un entrenador abierto por la cola en otro puerto (LORALAB_TRAINER_PORT) escribe su propio
trainer_console_<id>_<puerto>.log, y status() dice por qué paso va (Step N/M o [N/M] de la pre-caché).
"""
import shutil
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

from flask import Response, has_request_context, jsonify, request, send_file

from console_stream import read_console
from i18n import t

MAX_LINES = 4000        # backlog en memoria para reengancharse
PING_SECONDS = 15.0     # keep-alive del SSE a través de proxies

# Progreso de la consola: "<Paso> 120/1000 [██░░]" al entrenar, "[12/161] ..." en la pre-caché.
STEP_RE = re.compile(r"(\d+)/(\d+) \[")
ITEM_RE = re.compile(r"^\[(\d+)/(\d+)\]")
# Líneas que explican un fallo: los avisos "[!] ..." de los scripts y la última línea de un traceback.
ERROR_RE = re.compile(r"^\s*\[!\]|(?:ERROR|Error|Exception)")


# Memoria de PyTorch para todo lo que lanza la GUI (captions, Pre-Cache y entrenamiento), solo en NVIDIA:
# los segmentos ampliables evitan la fragmentación y el umbral devuelve la caché sin usar al pasar del 80 %
# del tope. Medido en Windows (RTX 5080, perfiles de 8 GB): mismo plan de bloques, VRAM parecida y pasos
# iguales o más rápidos (LTX 2.5 un 15 %). En AMD (ROCm) no se ha probado y se deja como estaba. Si el
# usuario ya pone PYTORCH_CUDA_ALLOC_CONF o PYTORCH_ALLOC_CONF, se respeta. Idea de Synergyart (PR 94).
# PyTorch memory settings for everything the GUI launches, NVIDIA only (untested on ROCm).
ALLOC_CONF = (
    "garbage_collection_threshold:0.8"
    if os.name == "nt"
    else "expandable_segments:True,garbage_collection_threshold:0.8"
)
_ROCM = None


def _torch_is_rocm():
    """True con un PyTorch para ROCm. Lee torch/version.py sin importar torch (el servidor no lo carga)."""
    global _ROCM
    if _ROCM is None:
        _ROCM = False
        try:
            import importlib.util
            spec = importlib.util.find_spec("torch")
            path = os.path.join(os.path.dirname(spec.origin), "version.py")
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("hip") and "=" in line:
                        _ROCM = line.split("=", 1)[1].strip() not in ("None", "")
                        break
        except Exception:
            pass
    return _ROCM


def child_env():
    """Entorno del proceso hijo, con el ajuste de memoria de PyTorch en NVIDIA."""
    env = os.environ.copy()
    if "PYTORCH_CUDA_ALLOC_CONF" not in env and "PYTORCH_ALLOC_CONF" not in env and not _torch_is_rocm():
        env["PYTORCH_CUDA_ALLOC_CONF"] = ALLOC_CONF
    return env


def _kill_tree(proc):
    if proc is None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        except Exception:
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass


def _error_lines(lines):
    """Las (hasta seis) últimas líneas de error de las 120 finales de la consola: la cola las usa para
    decir con palabras por qué falló (job_queue.failure_reason)."""
    found = []
    for _, text, _ in list(lines)[-120:]:
        text = text.strip()
        if text and ERROR_RE.search(text) and not text.startswith("Traceback (most recent"):
            found.append(re.sub(r"^\[!\]\s*(?:ERROR:\s*)?", "", text)[:240])
    return found[-6:]


def _sse(kind, payload):
    return f"data: {json.dumps({'type': kind, **payload}, ensure_ascii=False)}\n\n"


class TrainerStream:
    """Ejecuta un script a la vez y mantiene su consola accesible para cualquier cliente."""

    def __init__(self, base_dir, settings_dir, trainer_id):
        self.base_dir = Path(base_dir)
        port = os.environ.get("LORALAB_TRAINER_PORT")
        self.log_path = Path(settings_dir) / (f"trainer_console_{trainer_id}_{port}.log" if port
                                              else f"trainer_console_{trainer_id}.log")
        self._progress = None                  # {"step", "total"} del último proceso
        self._proc = None
        self._script = None
        self._stopping = False
        self._lines = deque(maxlen=MAX_LINES)  # (seq, texto, reemplaza)
        self._seq = 0
        self._done = None                      # (seq, script, código) del último proceso
        self._lock = threading.Lock()
        self._subs = set()
        self._log = None

    # ------------------------------------------------------------------ estado
    def status(self):
        with self._lock:
            proc, script, progress, done, stopping = (
                self._proc, self._script, self._progress, self._done, self._stopping
            )
            # last: cómo acabó la última ejecución (la cola lo usa para saber si terminó, falló o se paró).
            last = {"script": done[1], "code": done[2], "errors": done[3]} if done is not None else None
            if proc is None or proc.poll() is not None:
                return {"running": False, "stopping": False, "script": None, "pid": None, "progress": progress, "last": last}
            return {"running": True, "stopping": bool(stopping), "script": script, "pid": proc.pid, "progress": progress, "last": last}

    def last_code(self):
        """Código de salida de la última ejecución terminada (0 si aún no hubo ninguna)."""
        with self._lock:
            return self._done[2] if self._done is not None else 0

    # -------------------------------------------------------- arranque / parada
    def start(self, script_name, script_path):
        """Lanza el script; devuelve (True, None) o (False, error)."""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return False, t("Process already running: {name}", name=self._script)
            self._lines.clear()
            self._done = None
            self._progress = None
            self._script = script_name
            self._stopping = False
            popen_kwargs = {
                "cwd": str(self.base_dir),
                "env": child_env(),
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                popen_kwargs["start_new_session"] = True
            self._proc = subprocess.Popen(
                [sys.executable, "-u", str(script_path)],
                **popen_kwargs,
            )
            proc = self._proc
        self._open_log(script_name)
        threading.Thread(target=self._pump, args=(proc, script_name), daemon=True).start()
        return True, None

    def stop(self, force=None):
        """Mismo protocolo que el /api/stop actual (SIGINT; CTRL_BREAK en Windows)."""
        if force is None and has_request_context():
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                data = {}
            force = bool(data.get("force")) or (request.args.get("force", "").lower() in ("1", "true"))
        else:
            force = bool(force)
        with self._lock:
            proc, script = self._proc, self._script
            if proc is None or proc.poll() is not None:
                return {"status": "not_running"}
            self._stopping = True
        if force:
            _kill_tree(proc)
            return {"status": "killed", "script": script}
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except OSError:
                    proc.send_signal(signal.SIGINT)
            return {"status": "terminating", "script": script}
        except Exception:
            _kill_tree(proc)
            return {"status": "killed", "script": script}

    # ----------------------------------------------------------------- consola
    def _open_log(self, script_name):
        with self._lock:
            old_log = self._log
            self._log = None
            if old_log is not None:
                try:
                    old_log.close()
                except (OSError, ValueError):
                    pass
            log = None
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                log = self.log_path.open("w", encoding="utf-8")
                log.write(f"[SYSTEM] {t('Launching {script}...', script=script_name)}\n")
                log.flush()
                self._log = log
            except (OSError, ValueError):
                if log is not None:
                    try:
                        log.close()
                    except (OSError, ValueError):
                        pass
                self._log = None

    def _pump(self, proc, script_name):
        # Único lector del pipe: backlog + .log + terminal + suscriptores SSE.
        try:
            if proc.stdout is not None:
                for text, replace in read_console(proc.stdout):
                    self._emit(text, replace)
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except (OSError, ValueError):
                    pass
            rc = proc.wait()
            with self._lock:
                if self._log is not None:
                    try:
                        self._log.close()
                    except (OSError, ValueError):
                        pass
                    self._log = None
            self._emit_done(script_name, rc)

    def _echo(self, text, replace):
        # Barra de progreso en la consola del servidor (issue 108): se reescribe con "\r" en la misma
        # línea, recortada al ancho de la ventana (si se parte en dos, "\r" solo vuelve a la segunda y
        # cada paso acaba en una línea nueva) y con espacios para borrar lo que sobre de la anterior.
        # Una línea normal después de la barra empieza en la línea siguiente, sin pisarla.
        if replace:
            width = max(20, shutil.get_terminal_size((120, 20)).columns - 1)
            line = text[:width]
            pad = " " * max(0, getattr(self, "_echo_len", 0) - len(line))
            print("\r" + line + pad, end="", flush=True)
            self._echo_open, self._echo_len = True, len(line)
        else:
            print(("\n" if getattr(self, "_echo_open", False) else "") + text, flush=True)
            self._echo_open, self._echo_len = False, 0

    def _emit(self, text, replace=False):
        # La copia en la consola del servidor es secundaria: sin consola (servidor de un trabajo de la
        # cola, salida a un archivo) puede no admitir "█░" y no debe tumbar el entrenamiento.
        try:
            self._echo(text, replace)
        except (UnicodeEncodeError, OSError, ValueError):
            pass
        m = STEP_RE.search(text) or ITEM_RE.match(text)
        with self._lock:
            if m:
                self._progress = {"step": int(m.group(1)), "total": int(m.group(2))}
            self._seq += 1
            seq = self._seq
            self._lines.append((seq, text, replace))
            subs = list(self._subs)
            if self._log is not None:
                try:
                    self._log.write(text + ("\r" if replace else "\n"))
                    self._log.flush()
                except (OSError, ValueError):
                    pass
        for q in subs:
            q.put(("line", {"seq": seq, "text": text, "replace": replace}))

    def _emit_done(self, script_name, code):
        with self._lock:
            self._stopping = False
            self._seq += 1
            self._done = (self._seq, script_name, code, _error_lines(self._lines) if code else [])
            subs = list(self._subs)
            done = self._done
        for q in subs:
            q.put(("done", {"seq": done[0], "script": script_name, "code": code}))

    def sse_stream(self, since=0):
        def gen():
            q = queue.Queue()
            with self._lock:
                cursor = 0 if (since < 0 or since > self._seq) else since
                self._subs.add(q)
                backlog = [item for item in self._lines if item[0] > cursor]
                done = self._done
            try:
                for seq, text, replace in backlog:
                    yield _sse("line", {"seq": seq, "text": text, "replace": replace})
                if done is not None:
                    # La ejecución ya terminó: se reenvía el final (si no se vio) y se cierra.
                    if done[0] > cursor:
                        yield _sse("done", {"seq": done[0], "script": done[1], "code": done[2]})
                    return
                while True:
                    try:
                        kind, payload = q.get(timeout=PING_SECONDS)
                    except queue.Empty:
                        yield ": ping\n\n"
                        continue
                    yield _sse(kind, payload)
                    if kind == "done":
                        return
            except GeneratorExit:
                # La pestaña se cerró: solo se quita este suscriptor, el proceso sigue.
                pass
            finally:
                with self._lock:
                    self._subs.discard(q)
        return Response(gen(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------ rutas
    def register(self, app):
        @app.route("/api/console/stream")
        def console_stream():
            return self.sse_stream(request.args.get("since", 0, type=int))

        @app.route("/api/console-log")
        def console_log():
            if not self.log_path.exists():
                return jsonify({"status": "error", "error": t("No log yet.")}), 404
            return send_file(self.log_path, as_attachment=True, download_name=self.log_path.name)
