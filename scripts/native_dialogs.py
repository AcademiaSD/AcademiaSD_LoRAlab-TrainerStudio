import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve()

_DISPLAY_ERROR_MARKERS = (
    "cannot open display",
    "failed to open display",
    "could not connect to display",
    "unable to open display",
    "no protocol specified",
    "cannot initialize gtk",
    "gtk_init",
    "could not load the qt platform plugin",
    "no qt platform plugin could be initialized",
    "no display name",
)

_IMAGE_FILETYPES = (
    ("Images", "*.png *.jpg *.jpeg *.webp"),
    ("All files", "*.*"),
)

_SAFETENSORS_FILETYPES = (
    ("Safetensors", "*.safetensors"),
    ("All files", "*.*"),
)

_PS_FOLDER_SCRIPT = (
    "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false; "
    "Add-Type -AssemblyName System.Windows.Forms; "
    "$owner = New-Object System.Windows.Forms.Form; "
    "$owner.TopMost = $true; "
    "$dialog = New-Object System.Windows.Forms.FolderBrowserDialog; "
    "$dialog.Description = $env:LORALAB_DLG_TITLE; "
    "$dialog.SelectedPath = $env:LORALAB_DLG_DIR; "
    "if ($dialog.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { "
    "[Console]::WriteLine('OK:' + $dialog.SelectedPath) "
    "} else { [Console]::WriteLine('CANCEL') }; "
    "$owner.Dispose()"
)

_PS_FILE_SCRIPT = (
    "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false; "
    "Add-Type -AssemblyName System.Windows.Forms; "
    "$owner = New-Object System.Windows.Forms.Form; "
    "$owner.TopMost = $true; "
    "$dialog = New-Object System.Windows.Forms.OpenFileDialog; "
    "$dialog.Title = $env:LORALAB_DLG_TITLE; "
    "$dialog.InitialDirectory = $env:LORALAB_DLG_DIR; "
    "if ($env:LORALAB_DLG_FILTER) { $dialog.Filter = $env:LORALAB_DLG_FILTER }; "
    "if ($dialog.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { "
    "[Console]::WriteLine('OK:' + $dialog.FileName) "
    "} else { [Console]::WriteLine('CANCEL') }; "
    "$owner.Dispose()"
)

_OSA_FOLDER_SCRIPT = (
    "on run argv\n"
    "set dlgTitle to item 1 of argv\n"
    "set startDir to POSIX file (item 2 of argv)\n"
    "set chosen to choose folder with prompt dlgTitle default location startDir\n"
    "return POSIX path of chosen\n"
    "end run\n"
)

_OSA_FILE_SCRIPT = (
    "on run argv\n"
    "set dlgTitle to item 1 of argv\n"
    "set startDir to POSIX file (item 2 of argv)\n"
    "if (count of argv) > 2 then\n"
    "set extList to items 3 thru -1 of argv\n"
    "set chosen to choose file with prompt dlgTitle default location startDir of type extList\n"
    "else\n"
    "set chosen to choose file with prompt dlgTitle default location startDir\n"
    "end if\n"
    "return POSIX path of chosen\n"
    "end run\n"
)


def _translate(text):
    try:
        from i18n import t
    except ImportError:
        return text
    return t(text)


def _resolve_initial_dir(raw_value, base_dir=None, allow_parent_fallback=False):
    try:
        base = Path(base_dir).resolve() if base_dir else Path.cwd().resolve()
    except (OSError, RuntimeError, ValueError):
        base = Path.cwd()
    fallback = str(base) if base.is_dir() else os.getcwd()

    if not isinstance(raw_value, str):
        return fallback
    raw = raw_value.strip()
    if not raw or "\x00" in raw:
        return fallback

    try:
        candidate = Path(os.path.expandvars(os.path.expanduser(raw)))
        if not candidate.is_absolute():
            candidate = base / candidate
        if candidate.is_dir():
            return str(candidate.resolve())
        if candidate.is_file():
            return str(candidate.parent.resolve())
        if allow_parent_fallback and candidate.parent.is_dir():
            return str(candidate.parent.resolve())
    except (OSError, RuntimeError, ValueError):
        pass
    return fallback


def _normalize_selected_path(chosen):
    if not isinstance(chosen, str) or not chosen or "\x00" in chosen:
        return None
    try:
        return str(Path(chosen).resolve())
    except (OSError, RuntimeError, ValueError):
        return os.path.abspath(chosen)


def _has_linux_display():
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _linux_cli_order():
    desktop = (
        os.environ.get("XDG_CURRENT_DESKTOP", "")
        + " "
        + os.environ.get("DESKTOP_SESSION", "")
    ).lower()
    if any(name in desktop for name in ("kde", "plasma", "lxqt")):
        return ("kdialog", "zenity")
    return ("zenity", "kdialog")


def _looks_like_display_error(stderr_text):
    low = (stderr_text or "").lower()
    return any(marker in low for marker in _DISPLAY_ERROR_MARKERS)


def _kdialog_filter(filetypes):
    parts = []
    for label, patterns in filetypes or ():
        cleaned = ["*" if p == "*.*" else p for p in str(patterns).split()]
        if cleaned:
            parts.append(f"{label} ({' '.join(cleaned)})")
    return ";;".join(parts)


def _zenity_filter_args(filetypes):
    args = []
    for label, patterns in filetypes or ():
        cleaned = ["*" if p == "*.*" else p for p in str(patterns).split()]
        if cleaned:
            args.append(f"--file-filter={label} | {' '.join(cleaned)}")
    return args


def _powershell_filter(filetypes):
    parts = []
    for label, patterns in filetypes or ():
        pats = ";".join(str(patterns).split())
        if pats:
            parts.append(f"{label}|{pats}")
    return "|".join(parts)


def _osascript_extensions(filetypes):
    exts = []
    for _, patterns in filetypes or ():
        for token in str(patterns).split():
            if token in ("*", "*.*"):
                return []
            ext = token.lstrip("*.")
            if ext and ext not in exts:
                exts.append(ext)
    return exts


def _run_kdialog(mode, title, initial_dir, filetypes=None):
    exe = shutil.which("kdialog")
    if not exe:
        return False, None
    if mode == "folder":
        cmd = [exe, "--title", title, "--getexistingdirectory", initial_dir]
    elif mode == "file":
        cmd = [exe, "--title", title, "--getopenfilename", initial_dir]
        flt = _kdialog_filter(filetypes)
        if flt:
            cmd.append(flt)
    else:
        return False, None
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=None,
        )
    except OSError:
        return False, None
    if proc.returncode == 0:
        chosen = proc.stdout.rstrip("\r\n")
        return True, chosen if chosen else None
    if proc.returncode == 1:
        if _looks_like_display_error(proc.stderr):
            return False, None
        return True, None
    return False, None


def _run_zenity(mode, title, initial_dir, filetypes=None):
    exe = shutil.which("zenity")
    if not exe:
        return False, None
    dir_arg = initial_dir if initial_dir.endswith(os.sep) else initial_dir + os.sep
    cmd = [exe, "--file-selection", f"--title={title}", f"--filename={dir_arg}"]
    if mode == "folder":
        cmd.append("--directory")
    elif mode == "file":
        cmd.extend(_zenity_filter_args(filetypes))
    else:
        return False, None
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=None,
        )
    except OSError:
        return False, None
    if proc.returncode == 0:
        chosen = proc.stdout.rstrip("\r\n")
        return True, chosen if chosen else None
    if proc.returncode == 1:
        if _looks_like_display_error(proc.stderr):
            return False, None
        return True, None
    return False, None


def _run_osascript(mode, title, initial_dir, filetypes=None):
    exe = shutil.which("osascript")
    if not exe:
        return False, None
    if mode == "folder":
        script = _OSA_FOLDER_SCRIPT
        args = [title, initial_dir]
    elif mode == "file":
        script = _OSA_FILE_SCRIPT
        args = [title, initial_dir] + _osascript_extensions(filetypes)
    else:
        return False, None
    try:
        proc = subprocess.run(
            [exe, "-"] + args,
            input=script,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=None,
        )
    except OSError:
        return False, None
    if proc.returncode == 0:
        chosen = proc.stdout.rstrip("\r\n")
        return True, chosen if chosen else None
    if "(-128)" in (proc.stderr or ""):
        return True, None
    return False, None


def _run_tk_subprocess(mode, title, initial_dir, filetypes=None):
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        return False, None
    payload = {
        "mode": mode,
        "title": title,
        "initial_dir": initial_dir,
        "filetypes": [list(item) for item in filetypes] if filetypes else [],
    }
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    kwargs = {
        "input": json.dumps(payload, ensure_ascii=False),
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": env,
        "timeout": None,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run([sys.executable, str(_SCRIPT_PATH)], **kwargs)
    except OSError:
        return False, None
    if proc.returncode != 0:
        return False, None
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return False, None
    try:
        result = json.loads(lines[-1])
    except ValueError:
        return False, None
    if not isinstance(result, dict) or result.get("shown") is not True:
        return False, None
    chosen = result.get("path")
    return True, chosen if isinstance(chosen, str) and chosen else None


def _run_powershell_dialog(mode, title, initial_dir, filetypes=None):
    exe = shutil.which("powershell") or shutil.which("pwsh")
    if not exe:
        return False, None
    if mode == "folder":
        script = _PS_FOLDER_SCRIPT
    elif mode == "file":
        script = _PS_FILE_SCRIPT
    else:
        return False, None
    env = dict(os.environ)
    env["LORALAB_DLG_TITLE"] = title
    env["LORALAB_DLG_DIR"] = initial_dir
    env["LORALAB_DLG_FILTER"] = _powershell_filter(filetypes) if mode == "file" else ""
    kwargs = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8-sig",
        "errors": "replace",
        "env": env,
        "timeout": None,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [exe, "-NoProfile", "-NonInteractive", "-STA", "-Command", script],
            **kwargs,
        )
    except OSError:
        return False, None
    if proc.returncode != 0:
        return False, None
    for line in reversed(proc.stdout.splitlines()):
        cleaned = line.rstrip("\r\n").lstrip("\ufeff")
        if cleaned.startswith("OK:"):
            chosen = cleaned[3:]
            return True, chosen if chosen else None
        if cleaned == "CANCEL":
            return True, None
    return False, None


def _platform_backends():
    if sys.platform == "win32":
        return (_run_tk_subprocess, _run_powershell_dialog)
    if sys.platform == "darwin":
        return (_run_osascript, _run_tk_subprocess)
    if sys.platform.startswith("linux"):
        if not _has_linux_display():
            return ()
        cli_map = {"kdialog": _run_kdialog, "zenity": _run_zenity}
        return tuple(cli_map[name] for name in _linux_cli_order()) + (_run_tk_subprocess,)
    return (_run_tk_subprocess,)


def _dispatch_dialog(mode, title, initial_dir, filetypes, unavailable_error):
    for backend in _platform_backends():
        shown, chosen = backend(mode, title, initial_dir, filetypes)
        if shown:
            normalized = _normalize_selected_path(chosen)
            if normalized:
                return {"status": "ok", "path": normalized}
            return {"status": "cancelled", "path": None}
    return {"status": "error", "error": unavailable_error}


def select_folder(initial_dir="", base_dir=None, title=None):
    resolved_dir = _resolve_initial_dir(initial_dir, base_dir, allow_parent_fallback=False)
    dlg_title = title if title is not None else _translate("Select Folder")
    return _dispatch_dialog(
        "folder",
        dlg_title,
        resolved_dir,
        filetypes=None,
        unavailable_error=_translate("No native folder dialog"),
    )


def select_file(initial_path="", base_dir=None, title=None, filetypes=None):
    resolved_dir = _resolve_initial_dir(initial_path, base_dir, allow_parent_fallback=True)
    dlg_title = title if title is not None else _translate("Select Image")
    return _dispatch_dialog(
        "file",
        dlg_title,
        resolved_dir,
        filetypes=filetypes,
        unavailable_error=_translate("No native file dialog"),
    )


def register(app, base_dir, file_mode=None):
    from flask import jsonify, request

    @app.route("/api/select-folder", methods=["POST"])
    def select_folder_native():
        try:
            data = request.get_json(force=True, silent=True)
            if not isinstance(data, dict):
                data = {}
            return jsonify(select_folder(data.get("initial_dir"), base_dir=base_dir))
        except Exception as exc:
            return jsonify({"status": "error", "error": str(exc)}), 500

    if file_mode is not None:
        if file_mode == "image":
            filetypes = _IMAGE_FILETYPES

            def get_title():
                return _translate("Select Image")
        elif file_mode == "safetensors":
            filetypes = _SAFETENSORS_FILETYPES

            def get_title():
                return "Select SDXL checkpoint / Seleccionar checkpoint SDXL"
        else:
            raise ValueError(f"Unknown file_mode: {file_mode}")

        @app.route("/api/select-file", methods=["POST"])
        def select_file_native():
            try:
                data = request.get_json(force=True, silent=True)
                if not isinstance(data, dict):
                    data = {}
                return jsonify(
                    select_file(
                        data.get("initial_path"),
                        base_dir=base_dir,
                        title=get_title(),
                        filetypes=filetypes,
                    )
                )
            except Exception as exc:
                return jsonify({"status": "error", "error": str(exc)}), 500


def _run_tk_worker():
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    try:
        spec = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        sys.exit(2)
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        sys.exit(3)

    mode = spec.get("mode")
    title = str(spec.get("title") or "")
    initial_dir = str(spec.get("initial_dir") or "")
    raw_types = spec.get("filetypes") or []
    filetypes = [
        (str(item[0]), str(item[1]))
        for item in raw_types
        if isinstance(item, (list, tuple)) and len(item) == 2
    ]

    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        try:
            root.update()
            root.focus_force()
        except Exception:
            pass
        if mode == "folder":
            chosen = filedialog.askdirectory(
                parent=root,
                title=title,
                initialdir=initial_dir,
            )
        elif mode == "file":
            file_kwargs = {
                "parent": root,
                "title": title,
                "initialdir": initial_dir,
            }
            if filetypes:
                file_kwargs["filetypes"] = filetypes
            chosen = filedialog.askopenfilename(**file_kwargs)
        else:
            sys.exit(2)
    except Exception:
        sys.exit(4)
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass

    path = str(chosen) if chosen else ""
    sys.stdout.write(json.dumps({"shown": True, "path": path}, ensure_ascii=False) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    _run_tk_worker()
