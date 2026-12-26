# -*- coding: utf-8 -*-
"""Minecraft Skin AI — локальный генератор скинов Minecraft по описанию.

GTX 1660 Super friendly: Stable Diffusion 1.5 (fp16, ~2.5 GB VRAM),
предобученная модель Monadical Labs. Обучать ничего не нужно: при первом
запуске приложение само скачивает PyTorch с CUDA и веса модели (~7 ГБ),
дальше работает полностью офлайн.
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# When frozen by PyInstaller, bundled modules live in sys._MEIPASS; make sure
# they are importable (skinlib / downloader / genworker / minecraft_api).
_MEI = getattr(sys, "_MEIPASS", None)
if _MEI and _MEI not in sys.path:
    sys.path.insert(0, _MEI)
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

APP_NAME = "Minecraft Skin AI"
APP_VERSION = "1.5.7"

PRESETS = [
    ("Рыцарь", "knight in shining armor with a red plume helmet"),
    ("Пират", "pirate captain with a tricorn hat and an eyepatch"),
    ("Ниндзя", "ninja in black outfit with a red scarf"),
    ("Маг", "wizard with a purple robe and a pointed hat"),
    ("Робот", "cute white robot with blue glowing eyes"),
    ("Космонавт", "astronaut in a white spacesuit with a gold visor"),
    ("Кот", "orange cat costume with ears and a tail"),
    ("Викинг", "viking warrior with a horned helmet and fur cloak"),
    ("Супергерой", "superhero in a red and blue suit with a cape"),
    ("Зомби", "zombie with torn green clothes"),
]

NEGATIVE_HINT = ""  # negative prompt is fixed inside the worker


def _is_stopped(proc):
    return proc is None or proc.poll() is not None


def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _looks_like_temp_dir(path) -> bool:
    """True if exe runs from an archiver temp folder (WinRAR 'Rar$EX...',
    7-Zip '7z...' temp) — such folders are recreated on every launch,
    so downloads/config placed there effectively vanish."""
    try:
        # Split on both separators so Windows paths are detected even
        # when this code runs under a different OS (tests/CI).
        parts = [x.lower() for x in str(path).replace("\\", "/").split("/") if x]
    except Exception:
        return False
    def _is_archiver_temp(x):
        return x.startswith("rar$ex") or (x.startswith("7z") and len(x) >= 6 and x[2:].isalnum())
    for part in parts:
        if _is_archiver_temp(part):
            return True
    return False


def _stable_app_dir() -> Path:
    """Persistent per-user folder: %LOCALAPPDATA%\\MinecraftSkinAI on
    Windows (~/Library/... not needed here), ~/.minecraft-skin-ai else.
    Used when the exe itself runs from a temp folder (WinRAR/7-Zip
    'run from archive') — the temp folder is recreated every launch,
    so anything stored next to the exe would be lost."""
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME")
    if base:
        return Path(base) / "MinecraftSkinAI"
    return Path.home() / ".minecraft-skin-ai"


def _is_temp_root() -> bool:
    return _looks_like_temp_dir(app_root())


def _config_path() -> Path:
    # Settings: next to the exe normally; in the stable app dir when the
    # exe runs from a temp folder (otherwise the config vanishes).
    if _is_temp_root():
        d = _stable_app_dir()
        try:
            d.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return d / "skinai_config.json"
    return app_root() / "skinai_config.json"


def load_data_root() -> Path:
    """Folder holding runtime/ (Python+PyTorch) and model/ (~7 GB).

    Defaults to the exe folder; the user can pick another disk in the UI
    ("Место на диске и папка загрузки" -> "Выбрать…").
    """
    try:
        cfg = json.loads(_config_path().read_text(encoding="utf-8"))
        d = cfg.get("data_dir") or cfg.get("install_dir")
        if d:
            cand = Path(str(d)).expanduser()
            if cand.is_absolute():
                return cand
    except Exception as exc:
        print("[config] не удалось прочитать %s: %s" % (_config_path(), exc), file=sys.stderr)
    if _is_temp_root():
        # Running from a WinRAR/7-Zip temp folder: downloads must go to
        # the stable per-user folder, not into the throwaway temp dir.
        return _stable_app_dir()
    return app_root()


def save_data_root(p: Path) -> bool:
    """Persist data_dir next to the exe. False = choice will NOT survive
    a restart (e.g. read-only exe folder) — callers must warn the user."""
    try:
        cfg_path = _config_path()
        cfg = {}
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8")) or {}
        except Exception:
            cfg = {}
        cfg["data_dir"] = str(Path(p).expanduser())
        tmp = cfg_path.with_name(cfg_path.name + ".tmp")
        tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(cfg_path))
        return True
    except Exception as exc:
        print("[config] не удалось сохранить data_dir: %s" % exc, file=sys.stderr)
        return False


def exe_cmd() -> list:
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, str(Path(__file__).resolve().with_name("main.py"))]


def _bundled(name: str):
    base = getattr(sys, "_MEIPASS", None)
    if base:
        p = Path(base) / name
        if p.exists():
            return str(p)
    return str(Path(__file__).resolve().parent / name)


def open_worker(pylibs: Path, args: list):
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    # v1.5.7: force the worker's stdio to UTF-8 regardless of the
    # Windows locale. Without this, an English-locale Windows gives
    # the portable Python a cp437 ("charmap") pipe and the first log
    # line containing "×" (e.g. "768×768") crashed generation with
    # UnicodeEncodeError. The GUI reads this pipe as UTF-8 below.
    env["PYTHONIOENCODING"] = "utf-8:replace"
    pylibs = Path(pylibs)
    # v1.5.6: also put the folder holding genworker.py+skinlib.py
    # (PyInstaller _MEIPASS when frozen, app folder in dev) on
    # PYTHONPATH. The embeddable portable Python runs isolated and
    # does NOT add the script folder itself, which caused
    # "No module named 'skinlib'" at generation time.
    _script = _bundled("genworker.py")
    _script_dir = str(Path(_script).resolve().parent)
    _pp_parts = [str(pylibs), _script_dir]
    if env.get("PYTHONPATH"):
        _pp_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(_pp_parts)
    # CRITICAL: a PyInstaller-frozen worker ignores PYTHONPATH (and
    # PYTHONHOME), so the downloaded runtime must be passed explicitly
    # via --pylibs; genworker inserts it into sys.path before importing
    # torch. Without this the startup check dies with
    # "No module named 'torch'" even though everything downloaded fine.
    # Strip any caller-supplied --pylibs (and its value), then prepend ours.
    cleaned = []
    skip_next = False
    for a in args:
        a = str(a)
        if skip_next:
            skip_next = False
            continue
        if a == "--pylibs":
            skip_next = True
            continue
        if a.startswith("--pylibs="):
            continue
        cleaned.append(a)
    args = ["--pylibs", str(pylibs)] + cleaned
    # v1.5.3: run the worker with the REAL portable CPython 3.10 that
    # ships inside the release zip (python-embed/python.exe), NOT with
    # this PyInstaller exe. The frozen exe only bundles the stdlib
    # modules its own build-time analysis saw; the downloaded runtime
    # (torch/diffusers/transformers) needs many more (pickletools,
    # etc.), so worker runs inside the frozen exe die one module at a
    # time with "No module named ...". The embeddable interpreter has
    # the full stdlib and runs genworker.py directly from _MEIPASS.
    # Unfrozen (dev) runs keep using this interpreter + script path.
    script = _script
    if getattr(sys, "frozen", False):
        pyexe = Path(sys.executable).resolve().parent / "python-embed" / "python.exe"
        if pyexe.is_file():
            cmd = [str(pyexe), script] + args
        else:
            cmd = [sys.executable, "--worker"] + args
    else:
        cmd = [sys.executable, script] + args
    kwargs = dict(
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=str(app_root()),
    )
    if sys.platform.startswith("win"):
        kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    return subprocess.Popen(cmd, **kwargs)


class SkinApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("%s %s" % (APP_NAME, APP_VERSION))
        self.geometry("1000x800")
        self.minsize(900, 640)
        self.configure(bg="#1e1e2e")

        self.root_path = app_root()
        # root_path = exe folder (config + skins/); data_root = where the
        # ~7 GB of downloads live (user-selectable, see load_data_root).
        self.data_root = load_data_root()
        self._skip_automigrate = False
        self.q: queue.Queue = queue.Queue()
        self.worker_proc = None
        self.busy = False
        self.current_skins = []  # list of (skin_path, PIL Image preview)
        self.selected = 0
        self.preview_labels = []
        self.preview_images = []
        self._pil_cache = {}
        self._img_refs = []
        self.minecraft_token = None
        self.minecraft_name = None

        self._build_ui()
        if _looks_like_temp_dir(self.root_path):
            self.after(300, lambda: messagebox.showwarning(
                APP_NAME,
                "Приложение запущено из временной папки архиватора:\n%s\n\n"
                "Распакуй архив в обычную папку (например, C:\\MinecraftSkinAI) "
                "и запускай exe оттуда. Иначе папка загрузки и скачанные файлы "
                "будут теряться при каждом запуске." % self.root_path))
        self._refresh_storage_async()
        self._refresh_free_label()
        self.after(80, self._poll_queue)
        threading.Thread(target=self._startup_checks, daemon=True).start()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _skins_dir(self) -> Path:
        """Where generated skins are saved: next to the exe normally,
        or in the stable app dir when running from a temp folder."""
        if _is_temp_root():
            d = _stable_app_dir() / "skins"
        else:
            d = self.root_path / "skins"
        try:
            d.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return d

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background="#1e1e2e")
        style.configure("TLabel", background="#1e1e2e", foreground="#e6e6f0",
                        font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 17, "bold"), foreground="#ffffff")
        style.configure("Sub.TLabel", font=("Segoe UI", 9), foreground="#9a9ab5")
        style.configure("Status.TLabel", font=("Segoe UI", 9), foreground="#8be9a8")
        style.configure("Warn.TLabel", font=("Segoe UI", 9), foreground="#f9c74f")
        style.configure("TButton", font=("Segoe UI", 10), padding=6)
        style.configure("Accent.TButton", font=("Segoe UI", 11, "bold"), padding=8)
        style.configure("TRadiobutton", background="#1e1e2e", foreground="#e6e6f0",
                        font=("Segoe UI", 10))
        style.configure("TLabelframe", background="#1e1e2e")
        style.configure("TLabelframe.Label", background="#1e1e2e", foreground="#c9c9e0",
                        font=("Segoe UI", 10, "bold"))

        main = ttk.Frame(self, padding=12)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(1, weight=1)

        # Header
        header = ttk.Frame(main)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(header, text="⛏  Minecraft Skin AI", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="  локальная ИИ-генерация скинов • GTX 1660 Super • без обучения",
                  style="Sub.TLabel").pack(side="left", pady=(6, 0))

        # ---- Left column: controls ----
        left = ttk.Frame(main)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 8))

        box_desc = ttk.LabelFrame(left, text="Описание скина (по-английски — так модель понимает лучше)")
        box_desc.pack(fill="x", pady=(0, 8))
        self.prompt_var = tk.StringVar(value="knight in shining armor with a red plume helmet")
        self.prompt_entry = ttk.Entry(box_desc, textvariable=self.prompt_var, font=("Segoe UI", 11))
        self.prompt_entry.pack(fill="x", padx=8, pady=8)
        self.prompt_entry.bind("<Return>", lambda e: self._on_generate())

        presets_frame = ttk.Frame(box_desc)
        presets_frame.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Label(presets_frame, text="Идеи:").pack(side="left", padx=(0, 4))
        for label, prompt in PRESETS:
            b = ttk.Button(presets_frame, text=label,
                           command=lambda p=prompt: self.prompt_var.set(p))
            b.pack(side="left", padx=2)

        box_params = ttk.LabelFrame(left, text="Параметры")
        box_params.pack(fill="x", pady=(0, 8))

        row = ttk.Frame(box_params)
        row.pack(fill="x", padx=8, pady=4)
        ttk.Label(row, text="Качество (шагов):").pack(side="left")
        self.steps_var = tk.IntVar(value=35)
        ttk.Scale(row, from_=15, to=60, variable=self.steps_var,
                  orient="horizontal").pack(side="left", fill="x", expand=True, padx=8)
        self.steps_label = ttk.Label(row, text="35", width=4)
        self.steps_label.pack(side="left")
        self.steps_var.trace_add("write", lambda *a: self.steps_label.config(text=str(int(self.steps_var.get()))))

        row = ttk.Frame(box_params)
        row.pack(fill="x", padx=8, pady=4)
        ttk.Label(row, text="Сила подсказки:").pack(side="left")
        self.guidance_var = tk.DoubleVar(value=7.5)
        ttk.Scale(row, from_=3.0, to=15.0, variable=self.guidance_var,
                  orient="horizontal").pack(side="left", fill="x", expand=True, padx=8)
        self.guidance_label = ttk.Label(row, text="7.5", width=4)
        self.guidance_label.pack(side="left")
        self.guidance_var.trace_add("write", lambda *a: self.guidance_label.config(text="%.1f" % self.guidance_var.get()))

        row = ttk.Frame(box_params)
        row.pack(fill="x", padx=8, pady=4)
        ttk.Label(row, text="Вариантов сразу:").pack(side="left")
        self.count_var = tk.IntVar(value=2)
        for n in (1, 2, 4):
            ttk.Radiobutton(row, text=str(n), variable=self.count_var, value=n).pack(side="left", padx=4)

        row = ttk.Frame(box_params)
        row.pack(fill="x", padx=8, pady=4)
        ttk.Label(row, text="Seed (0 = случайный):").pack(side="left")
        self.seed_var = tk.StringVar(value="0")
        ttk.Entry(row, textvariable=self.seed_var, width=14).pack(side="left", padx=6)
        ttk.Label(row, text="тот же seed + описание = тот же скин", style="Sub.TLabel").pack(side="left")

        self.gen_btn = ttk.Button(left, text="🎲  Сгенерировать скин", style="Accent.TButton",
                                  command=self._on_generate)
        self.gen_btn.pack(fill="x", pady=(2, 4))
        self.stop_btn = ttk.Button(left, text="Остановить", command=self._on_stop)
        self.stop_btn.pack(fill="x", pady=(0, 8))
        self.stop_btn.state(["disabled"])

        self.progress = ttk.Progressbar(left, mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(0, 4))
        self.status_var = tk.StringVar(value="Проверка системы…")
        ttk.Label(left, textvariable=self.status_var, style="Status.TLabel").pack(anchor="w")
        self.device_var = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.device_var, style="Sub.TLabel").pack(anchor="w", pady=(2, 0))

        box_clean = ttk.LabelFrame(left, text="Место на диске и папка загрузки")
        box_clean.pack(fill="x", pady=(10, 0))
        ttk.Label(box_clean, text="Папка для Python и модели (~7 ГБ скачивается сюда):",
                  style="Sub.TLabel").pack(anchor="w", padx=8, pady=(6, 2))
        row_dir = ttk.Frame(box_clean)
        row_dir.pack(fill="x", padx=8, pady=(0, 4))
        self.data_dir_var = tk.StringVar(value=str(self.data_root))
        self.data_dir_entry = ttk.Entry(row_dir, textvariable=self.data_dir_var)
        self.data_dir_entry.pack(side="left", fill="x", expand=True)
        self.data_dir_entry.bind("<Return>", lambda e: self._on_data_dir_typed())
        self.data_dir_entry.bind("<FocusOut>", lambda e: self._on_data_dir_typed())
        self.dir_btn = ttk.Button(row_dir, text="Выбрать…", command=self._on_choose_data_dir)
        self.dir_btn.pack(side="left", padx=(6, 0))
        self.free_var = tk.StringVar(value="")
        ttk.Label(box_clean, textvariable=self.free_var, style="Sub.TLabel").pack(anchor="w", padx=8, pady=(0, 2))
        self.storage_var = tk.StringVar(value="Скачанные файлы: проверяю…")
        ttk.Label(box_clean, textvariable=self.storage_var, style="Sub.TLabel").pack(anchor="w", padx=8, pady=(4, 2))
        self.clean_btn = ttk.Button(box_clean, text="🗑  Удалить скачанные файлы (Python + модель)",
                                    command=self._on_cleanup)
        self.clean_btn.pack(fill="x", padx=8, pady=(2, 8))
        ttk.Label(box_clean, text="Освобождает ~7 ГБ. При следующем запуске всё скачается заново.",
                  style="Sub.TLabel").pack(anchor="w", padx=8, pady=(0, 6))

        box_mc = ttk.LabelFrame(left, text="Minecraft: установить скин на аккаунт")
        box_mc.pack(fill="x", pady=(10, 0))
        row = ttk.Frame(box_mc)
        row.pack(fill="x", padx=8, pady=6)
        self.mc_login_btn = ttk.Button(row, text="Войти в Microsoft", command=self._on_mc_login)
        self.mc_login_btn.pack(side="left")
        self.mc_apply_btn = ttk.Button(row, text="Установить выбранный скин", command=self._on_mc_apply)
        self.mc_apply_btn.pack(side="left", padx=6)
        self.mc_apply_btn.state(["disabled"])
        self.mc_var = tk.StringVar(value="Нужен Java-аккаунт с лицензией Minecraft.")
        ttk.Label(box_mc, textvariable=self.mc_var, style="Sub.TLabel").pack(anchor="w", padx=8, pady=(0, 6))

        # ---- Stages log (left column, expands) ----
        box_stages = ttk.LabelFrame(left, text="Этапы генерации")
        box_stages.pack(fill="both", expand=True, pady=(10, 0))
        self.stages_text = tk.Text(box_stages, height=7, wrap="word",
                                   bg="#14141f", fg="#cfcfe8",
                                   font=("Consolas", 9), borderwidth=0,
                                   highlightthickness=0)
        self.stages_text.pack(fill="both", expand=True, padx=6, pady=6)
        self.stages_text.configure(state="disabled")
        self._stages_seen = set()
        self._stages_log("Готово к работе. Этапы появятся здесь при загрузке и генерации.")

        # ---- Right column: previews ----
        right = ttk.Frame(main)
        right.grid(row=1, column=1, sticky="nsew")
        box_prev = ttk.LabelFrame(right, text="Результат — клик выбирает вариант")
        box_prev.pack(fill="both", expand=True)
        self.preview_frame = ttk.Frame(box_prev)
        self.preview_frame.pack(fill="both", expand=True, padx=8, pady=8)

        # ---- Edit existing skin by area + text ----
        box_edit = ttk.LabelFrame(right, text="Редактировать готовый скин: область + описание")
        box_edit.pack(fill="x", pady=(8, 0))
        row_edit1 = ttk.Frame(box_edit)
        row_edit1.pack(fill="x", padx=8, pady=(6, 4))
        ttk.Button(row_edit1, text="Загрузить скин (.png 64×64)",
                   command=self._on_load_edit_skin).pack(side="left")
        ttk.Button(row_edit1, text="Весь скин целиком",
                   command=self._on_edit_all).pack(side="left", padx=6)
        ttk.Button(row_edit1, text="Очистить область",
                   command=self._on_edit_clear).pack(side="left")
        self.edit_info_var = tk.StringVar(value="Скин для редактирования не загружен.")
        ttk.Label(box_edit, textvariable=self.edit_info_var, style="Sub.TLabel").pack(anchor="w", padx=8)
        ttk.Label(box_edit, text="Кликай по клеткам атласа ниже (левая кнопка — отметить, правая — снять) — "
                                 "модель изменит только отмеченную область. Нет скина? Сначала сгенерируй выше, он подхватится сам.",
                  style="Sub.TLabel").pack(anchor="w", padx=8, pady=(2, 4))
        row_parts = ttk.Frame(box_edit)
        row_parts.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Label(row_parts, text="Быстрый выбор части:").pack(side="left", padx=(0, 4))
        for _lbl, _part in (("Голова", "head"), ("Торс", "torso"), ("Правая рука", "right_arm"),
                            ("Правая нога", "right_leg"), ("Всё тело", "all")):
            ttk.Button(row_parts, text=_lbl,
                       command=lambda p=_part: self._on_edit_part(p)).pack(side="left", padx=2)
        self.edit_canvas = tk.Canvas(box_edit, height=198, bg="#14141f",
                                     highlightthickness=1, highlightbackground="#3a3a55", cursor="crosshair")
        self.edit_canvas.pack(fill="x", padx=8, pady=(0, 6))
        self.edit_canvas.bind("<Button-1>", self._on_edit_canvas_click)
        self.edit_canvas.bind("<B1-Motion>", self._on_edit_canvas_click)
        self.edit_canvas.bind("<Button-3>", self._on_edit_canvas_erase)
        self.edit_canvas.bind("<B3-Motion>", self._on_edit_canvas_erase)
        self._edit_skin_path = None
        self._edit_mask = None  # PIL 64x32 'L', 255 = edit here
        self._edit_photo = None
        self._edit_cell = 6  # pixels per skin cell on canvas (64*6=384 wide)
        row_edit2 = ttk.Frame(box_edit)
        row_edit2.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Label(row_edit2, text="Что изменить:").pack(side="left")
        self.edit_prompt_var = tk.StringVar(value="red pirate coat instead of the current clothes")
        ttk.Entry(row_edit2, textvariable=self.edit_prompt_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Label(row_edit2, text="Сила:").pack(side="left")
        self.edit_strength_var = tk.DoubleVar(value=0.75)
        ttk.Scale(row_edit2, from_=0.3, to=1.0, variable=self.edit_strength_var,
                  orient="horizontal", length=110).pack(side="left", padx=4)
        self.edit_btn = ttk.Button(box_edit, text="✏  Изменить отмеченную область по описанию",
                                   style="Accent.TButton", command=self._on_edit_generate)
        self.edit_btn.pack(fill="x", padx=8, pady=(2, 8))

        # ---- Second layer: procedural build + optional neural finish ----
        box_over = ttk.LabelFrame(right, text="Второй слой (шапка / куртка / рукава / штаны): алгоритм + нейросеть")
        box_over.pack(fill="x", pady=(8, 0))
        row_over1 = ttk.Frame(box_over)
        row_over1.pack(fill="x", padx=8, pady=(6, 2))
        ttk.Label(row_over1, text="Толщина контура:").pack(side="left")
        self.over_expand_var = tk.IntVar(value=1)
        for _v, _lbl in ((0, "тонкий"), (1, "средний"), (2, "толстый")):
            ttk.Radiobutton(row_over1, text=_lbl, variable=self.over_expand_var, value=_v).pack(side="left", padx=3)
        ttk.Label(row_over1, text="Тень:").pack(side="left", padx=(10, 2))
        self.over_shade_var = tk.DoubleVar(value=0.82)
        ttk.Scale(row_over1, from_=0.5, to=1.0, variable=self.over_shade_var,
                  orient="horizontal", length=90).pack(side="left")
        row_over2 = ttk.Frame(box_over)
        row_over2.pack(fill="x", padx=8, pady=(2, 2))
        ttk.Label(row_over2, text="Части:").pack(side="left", padx=(0, 4))
        self.over_parts = {}
        for _lbl, _part in (("Голова", "head"), ("Торс", "torso"), ("Руки", "arms"), ("Ноги", "legs")):
            _v = tk.BooleanVar(value=True)
            self.over_parts[_part] = _v
            ttk.Checkbutton(row_over2, text=_lbl, variable=_v).pack(side="left", padx=3)
        self.over_neural_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row_over2, text="Довести нейросетью",
                        variable=self.over_neural_var).pack(side="left", padx=(10, 0))
        row_over3 = ttk.Frame(box_over)
        row_over3.pack(fill="x", padx=8, pady=(2, 4))
        ttk.Button(row_over3, text="Построить второй слой",
                   command=self._on_build_overlay).pack(side="left")
        ttk.Button(row_over3, text="Убрать второй слой",
                   command=self._on_clear_overlay).pack(side="left", padx=6)
        ttk.Label(box_over, text="Сначала алгоритм строит контур, затем та же SD 1.5 перерисовывает одежду на этих частях "
                                 "и второй слой перестраивается по обновлённой основе. Без галочки — только быстрый алгоритм. "
                                 "В игре второй слой включается в настройках скина.",
                  style="Sub.TLabel").pack(anchor="w", padx=8, pady=(0, 6))

        # ---- Merge several skins into one ----
        box_merge = ttk.LabelFrame(right, text="Объединить скины: собрать один из частей разных скинов")
        box_merge.pack(fill="x", pady=(8, 0))
        ttk.Label(box_merge, text="База — текущий выбранный скин (или загруженный в редакторе). "
                                  "Для частей ниже выбери файлы-доноры; пустое поле = оставить от базы.",
                  style="Sub.TLabel").pack(anchor="w", padx=8, pady=(6, 2))
        self.merge_vars = {}
        for _lbl, _part in (("Голова", "head"), ("Торс", "torso"), ("Правая рука", "right_arm"),
                            ("Левая рука", "left_arm"), ("Правая нога", "right_leg"), ("Левая нога", "left_leg")):
            _row = ttk.Frame(box_merge)
            _row.pack(fill="x", padx=8, pady=1)
            ttk.Label(_row, text=_lbl + ":", width=13).pack(side="left")
            _v = tk.StringVar(value="")
            self.merge_vars[_part] = _v
            ttk.Entry(_row, textvariable=_v).pack(side="left", fill="x", expand=True, padx=4)
            ttk.Button(_row, text="Файл…",
                       command=lambda pp=_part: self._on_merge_pick(pp)).pack(side="left")
            ttk.Button(_row, text="✕",
                       command=lambda pp=_part: self.merge_vars[pp].set("")).pack(side="left", padx=(4, 0))
        self.merge_neural_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(box_merge, text="Довести нейросетью: сгладить стыки между частями (доноры вне швов не перерисовываются)",
                        variable=self.merge_neural_var).pack(anchor="w", padx=8, pady=(4, 0))
        ttk.Button(box_merge, text="Собрать объединённый скин",
                   style="Accent.TButton", command=self._on_merge_build).pack(fill="x", padx=8, pady=(6, 8))

        # ---- Style merge (v1.5): pixel masks per donor + main style ----
        box_style = ttk.LabelFrame(right, text="Объединить СТИЛИ скинов: пиксели доноров под основной стиль")
        box_style.pack(fill="x", pady=(8, 0))
        ttk.Label(box_style, text="Основной скин задаёт стиль (палитру и детализацию). У каждого донора отметь на атласе "
                                  "пиксели, которые берём от него (например, только лицо). Нейросеть перерисует эти "
                                  "пиксели в стиле основного скина; остальное останется от основного бит-в-бит.",
                  style="Sub.TLabel").pack(anchor="w", padx=8, pady=(6, 2))
        row_style_main = ttk.Frame(box_style)
        row_style_main.pack(fill="x", padx=8, pady=(2, 2))
        ttk.Label(row_style_main, text="Основной скин:").pack(side="left")
        self.style_main_var = tk.StringVar(value="")
        ttk.Entry(row_style_main, textvariable=self.style_main_var).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(row_style_main, text="Текущий скин",
                   command=self._on_style_main_current).pack(side="left")
        ttk.Button(row_style_main, text="Файл…",
                   command=self._on_style_main_pick).pack(side="left", padx=(4, 0))
        # Donor slots: file + mask canvas handled by popup editor buttons.
        self.style_donors = []  # list of dicts: path (str), mask (PIL L 64x32)
        self.style_donor_list = tk.Listbox(box_style, height=3, bg="#14141f", fg="#cfcfe8",
                                           selectmode="browse", activestyle="none")
        self.style_donor_list.pack(fill="x", padx=8, pady=(2, 2))
        row_style_donors = ttk.Frame(box_style)
        row_style_donors.pack(fill="x", padx=8, pady=(0, 2))
        ttk.Button(row_style_donors, text="＋ Добавить донора",
                   command=self._on_style_add_donor).pack(side="left")
        ttk.Button(row_style_donors, text="✎ Отметить пиксели донора",
                   command=self._on_style_edit_donor).pack(side="left", padx=6)
        ttk.Button(row_style_donors, text="✕ Убрать донора",
                   command=self._on_style_remove_donor).pack(side="left")
        ttk.Button(row_style_donors, text="Весь донор целиком",
                   command=self._on_style_donor_all).pack(side="left", padx=6)
        self.style_strength_var = tk.DoubleVar(value=0.65)
        row_style_str = ttk.Frame(box_style)
        row_style_str.pack(fill="x", padx=8, pady=(2, 0))
        ttk.Label(row_style_str, text="Сила подгонки стиля:").pack(side="left")
        ttk.Scale(row_style_str, from_=0.3, to=0.9, variable=self.style_strength_var,
                  orient="horizontal", length=130).pack(side="left", padx=4)
        self.style_neural_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row_style_str, text="Подогнать нейросетью под основной стиль",
                        variable=self.style_neural_var).pack(side="left", padx=8)
        ttk.Button(box_style, text="Объединить стили",
                   style="Accent.TButton", command=self._on_style_merge_build).pack(fill="x", padx=8, pady=(6, 8))

        bottom = ttk.Frame(main)
        bottom.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.save_btn = ttk.Button(bottom, text="💾  Сохранить выбранный скин (.png 64×64)",
                                   style="Accent.TButton", command=self._on_save)
        self.save_btn.pack(side="left")
        self.save_btn.state(["disabled"])
        self.open_btn = ttk.Button(bottom, text="Открыть папку со скинами", command=self._on_open_folder)
        self.open_btn.pack(side="left", padx=8)
        ttk.Label(bottom, text="Скин 64×64 можно загрузить на minecraft.net или в лаунчер.",
                  style="Sub.TLabel").pack(side="left", padx=4)

    # ------------------------------------------------------------- startup
    def _startup_checks(self):
        from downloader import (ensure_model, ensure_portable_python,
                                ensure_runtime, model_ready,
                                portable_python_exe, pylibs_dir,
                                runtime_ready)

        root = self.data_root
        print("[startup] exe_dir=%s data_root=%s config=%s temp_root=%s"
              % (self.root_path, root, _config_path(), _is_temp_root()), file=sys.stderr)
        pylibs = pylibs_dir(root)

        # v1.5.3: portable CPython for the worker. ~30 MB, once; runs
        # even when torch/model are already downloaded (upgraders).
        try:
            if not portable_python_exe(root).is_file():
                self.q.put(("status", "Ставлю портативный Python для воркера генерации (~30 МБ, один раз)…"))
                ensure_portable_python(
                    root, lambda msg: self.q.put(("status", msg)))
        except Exception as exc:  # noqa: BLE001
            self.q.put(("fatal", "Не удалось поставить портативный Python: %s" % exc))
            return

        if not runtime_ready(root):
            self.q.put(("status", "Первый запуск: скачиваю PyTorch с CUDA и библиотеки ИИ (~2.8 ГБ). Это один раз…"))
            try:
                ensure_runtime(root, lambda frac, msg: self.q.put(("download", (frac, msg))))
            except Exception as exc:  # noqa: BLE001
                self.q.put(("fatal", "Не удалось скачать библиотеки ИИ: %s" % exc))
                return
        else:
            # v1.5.4: upgraders may already have torch/model but lack
            # newly added deps (numpy/Pillow/...). ensure_runtime()
            # skips everything already extracted and downloads only
            # the missing wheels, then re-verifies completeness.
            try:
                ensure_runtime(root, lambda frac, msg: self.q.put(("download", (frac, msg))))
            except Exception as exc:  # noqa: BLE001
                self.q.put(("fatal", "Не удалось докачать библиотеки ИИ: %s" % exc))
                return

        if not model_ready(root):
            self.q.put(("status", "Скачиваю обученную модель скинов (~4.3 ГБ). Обучать ничего не нужно — модель уже готова…"))
            try:
                ensure_model(root, lambda frac, msg: self.q.put(("download", (frac, msg))))
            except Exception as exc:  # noqa: BLE001
                self.q.put(("fatal", "Не удалось скачать модель: %s" % exc))
                return

        self.q.put(("status", "Проверяю видеокарту…"))
        # v1.5.5: if the worker check fails (missing/corrupt library
        # file), do NOT just show the error — wipe the runtime marker,
        # let ensure_runtime() re-download+re-extract whatever is
        # incomplete (it verifies every top-level package on disk),
        # then check once more. Only a second failure is fatal, and
        # its message includes the worker's own diagnostic lines.
        check_err = None
        for attempt in (1, 2):
            check_err = None
            diag = []
            try:
                proc = open_worker(pylibs, ["--check"])
                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.strip()
                    if line.startswith("CHECK_CUDA"):
                        cuda_ok = line.split()[-1] == "True"
                        self.q.put(("cuda", cuda_ok))
                    elif line.startswith("CHECK_DEVICE"):
                        self.q.put(("device", line.split(" ", 1)[1] if " " in line else ""))
                    elif line.startswith("ERROR"):
                        check_err = line[5:].strip()
                    elif line.startswith("STAGE runtime"):
                        diag.append(line)
                proc.wait(timeout=30)
            except Exception as exc:  # noqa: BLE001
                check_err = str(exc)
            if not check_err:
                break
            if attempt == 1:
                self.q.put(("status", "Проверка нашла битую библиотеку (%s). Восстанавливаю автоматически…" % check_err[:80]))
                try:
                    ok_marker = pylibs / ".ok"
                    if ok_marker.exists():
                        ok_marker.unlink()
                except OSError:
                    pass
                try:
                    ensure_runtime(root, lambda frac, msg: self.q.put(("download", (frac, msg))))
                except Exception as exc:  # noqa: BLE001
                    self.q.put(("fatal", "Не удалось восстановить библиотеки ИИ: %s" % exc))
                    return
                self.q.put(("status", "Проверяю видеокарту ещё раз…"))
        if check_err:
            self.q.put(("fatal", "Ошибка проверки: %s" % check_err))
            return
        self.q.put(("status", "Готово! Опиши скин слева и нажми «Сгенерировать»."))

    # --------------------------------------------------------------- queue
    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                self._handle(kind, payload)
        except queue.Empty:
            pass
        self.after(80, self._poll_queue)

    def _handle(self, kind, payload):
        if kind == "status":
            self.status_var.set(payload)
        elif kind == "download":
            frac, msg = payload
            self.progress["value"] = frac * 100
            self.status_var.set(msg)
        elif kind == "cuda":
            self._cuda_ok = payload
            if not payload:
                self.device_var.set("⚠ CUDA не найдена — генерация будет на CPU (медленно, 3–8 мин за скин).")
            self.gen_btn.state(["!disabled"])
        elif kind == "stage":
            code, text = payload
            self._show_stage(code, text)
        elif kind == "device":
            if payload and payload != "CPU":
                self.device_var.set("Видеокарта: %s — отлично, генерация на GPU (~10–30 сек)." % payload)
        elif kind == "storage":
            mb = payload
            if mb >= 10:
                self.storage_var.set("Скачанные файлы на диске: %.2f ГБ (Python + модель)" % (mb / 1024.0))
            else:
                self.storage_var.set("Скачанные файлы не найдены (при первом запуске скачаются ~7 ГБ)")
        elif kind == "clean_confirm":
            mb = payload
            if mb < 1:
                self.status_var.set("Нечего удалять: скачанные файлы не найдены.")
            elif messagebox.askyesno(
                APP_NAME,
                "Удалить скачанные файлы (%.2f ГБ)?\n\n"
                "Удалятся папки runtime (Python/PyTorch) и model. "
                "Сам exe и папка skins останутся.\n"
                "При следующем запуске приложение скачает всё заново (~7 ГБ, нужен интернет)." % (mb / 1024.0),
            ):
                self.status_var.set("Удаляю скачанные файлы…")
                threading.Thread(target=self._cleanup_thread, args=(mb,), daemon=True).start()
        elif kind == "cleaned":
            self.storage_var.set("Скачанные файлы удалены — место на диске освобождено")
            self.gen_btn.state(["disabled"])
            self.status_var.set("Готово: Python и модель удалены. Перезапусти приложение — при следующем запуске всё скачается заново.")
        elif kind == "dir_moved":
            new_str, moved, errors = payload
            self._after_dir_moved(new_str, moved, errors)
        elif kind == "dir_error":
            self.dir_btn.state(["!disabled"])
            self.gen_btn.state(["!disabled"])
            self.status_var.set("Не удалось сменить папку загрузки.")
            messagebox.showerror(APP_NAME, payload)
        elif kind == "fatal":
            self.status_var.set(payload)
            messagebox.showerror(APP_NAME, payload + "\n\nПроверь интернет и попробуй запустить ещё раз.")
        elif kind == "gen_status":
            self.status_var.set(payload)
        elif kind == "gen_progress":
            i, k, n = payload
            self.progress["value"] = 100.0 * k / max(n, 1)
            self.status_var.set("Генерация варианта %d… шаг %d/%d" % (i + 1, k, n))
            self._show_step(i, k, n)
        elif kind == "var_done":
            self._load_preview(payload)
        elif kind == "gen_done":
            self._finish_generation()
        elif kind == "gen_error":
            self._finish_generation()
            messagebox.showerror(APP_NAME, "Ошибка генерации:\n%s" % payload)

    # ----------------------------------------------------------- generation
    def _on_generate(self):
        if self.busy:
            return
        prompt = self.prompt_var.get().strip()
        if not prompt:
            messagebox.showwarning(APP_NAME, "Сначала опиши скин!")
            return
        try:
            seed = int(self.seed_var.get().strip() or "0")
        except ValueError:
            seed = 0
        if seed == 0:
            seed = int(time.time()) % 1000000000

        from downloader import model_dir, pylibs_dir

        outdir = self._skins_dir()
        outdir.mkdir(parents=True, exist_ok=True)
        # clear previous run files
        for f in outdir.glob("skin_*.png"):
            try:
                f.unlink()
            except OSError:
                pass
        for f in outdir.glob("gen_*.png"):
            try:
                f.unlink()
            except OSError:
                pass

        self.current_skins = []
        self.selected = 0
        self._clear_previews()
        self._img_refs = []

        self.busy = True
        self.gen_btn.state(["disabled"])
        try:
            self.edit_btn.state(["disabled"])
        except Exception:
            pass
        self.stop_btn.state(["disabled"])
        self.progress["value"] = 0
        self._stages_clear()
        self._stages_log("• Запускаю генератор: %s" % prompt[:80])
        self._stages_log("• Параметры: шагов=%d, сила подсказки=%.1f, вариантов=%d, seed=%d"
                         % (int(self.steps_var.get()), self.guidance_var.get(),
                            int(self.count_var.get()), seed))
        self.status_var.set("Загружаю ИИ-модель на видеокарту (первый раз ~10 сек)…")

        args = [
            "--pylibs", str(pylibs_dir(self.data_root)),
            "--model", str(model_dir(self.data_root)),
            "--prompt", prompt,
            "--seed", str(seed),
            "--steps", str(int(self.steps_var.get())),
            "--guidance", "%.2f" % self.guidance_var.get(),
            "--count", str(int(self.count_var.get())),
            "--outdir", str(outdir),
        ]
        self._gen_args = args
        self._gen_outdir = outdir
        self._gen_count = int(self.count_var.get())
        self._spawn_worker()

    def _spawn_worker(self):
        from downloader import pylibs_dir

        self.worker_proc = open_worker(pylibs_dir(self.data_root), self._gen_args)
        self._worker_started = time.time()
        threading.Thread(target=self._read_worker, daemon=True).start()

    def _read_worker(self):
        proc = self.worker_proc
        if proc is None or proc.stdout is None:
            self.q.put(("gen_error", "Не удалось запустить генератор"))
            return
        seen_ready = False
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            if line.startswith("STAGE"):
                parts = line.split(None, 2)
                code = parts[1] if len(parts) > 1 else ""
                text = parts[2] if len(parts) > 2 else line
                self.q.put(("stage", (code, text)))
            elif line.startswith("READY"):
                seen_ready = True
                self.q.put(("gen_status", "Модель загружена, генерирую…"))
            elif line.startswith("VAR_DONE"):
                try:
                    idx = int(line.split()[-1])
                except Exception:
                    idx = 0
                self.q.put(("var_done", idx))
            elif line.startswith("VAR "):
                try:
                    idx = int(line.split()[-1])
                except Exception:
                    idx = 0
                self.q.put(("gen_status", "Генерация варианта %d…" % (idx + 1)))
            elif line.startswith("STEP"):
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        self.q.put(("gen_progress", (int(parts[1]), int(parts[2]), int(parts[3]))))
                    except ValueError:
                        pass
            elif line.startswith("ERROR"):
                self.q.put(("gen_error", line[5:].strip() or "неизвестная ошибка"))
                return
            elif line.startswith("DONE"):
                self.q.put(("gen_done", None))
                return
        # stream ended without DONE
        if seen_ready:
            self.q.put(("gen_done", None))
        else:
            if _is_stopped(proc):
                # User pressed Stop (or closed the app): not an error.
                self.q.put(("gen_done", None))
            else:
                self.q.put(("gen_error", "Генератор завершился неожиданно (код %s)" % proc.poll()))

    def _on_stop(self):
        proc = self.worker_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        self._finish_generation()
        self.status_var.set("Генерация остановлена.")

    def _finish_generation(self):
        self.busy = False
        self.gen_btn.state(["!disabled"])
        try:
            self.edit_btn.state(["!disabled"])
        except Exception:
            pass
        self.stop_btn.state(["disabled"])
        if self.current_skins:
            self.save_btn.state(["!disabled"])
            finish_label = getattr(self, "_finish_label", None)
            if finish_label:
                self.status_var.set(finish_label)
                self._stages_log("✓ " + finish_label)
            else:
                self.status_var.set("Готово! Выбери вариант кликом и сохрани PNG 64×64.")
                self._stages_log("✓ Готово: сгенерировано вариантов — %d. Выбери вариант кликом." % len([s for s in self.current_skins if s]))
            self._finish_label = None
        self.progress["value"] = 100 if self.current_skins else self.progress["value"]

    # ------------------------------------------------------------- stages log
    def _stages_log(self, text):
        try:
            self.stages_text.configure(state="normal")
            self.stages_text.insert("end", text + "\n")
            self.stages_text.see("end")
            self.stages_text.configure(state="disabled")
        except Exception:
            pass

    def _stages_clear(self):
        try:
            self.stages_text.configure(state="normal")
            self.stages_text.delete("1.0", "end")
            self.stages_text.configure(state="disabled")
        except Exception:
            pass
        self._stages_seen = set()

    def _show_stage(self, code, text):
        self.status_var.set(text)
        marker = "✓ " if code in ("runtime", "device", "model_ready",
                                  "variant_done", "all_done") else "• "
        self._stages_log(marker + text)

    def _show_step(self, i, k, n):
        key = "diffusion_%d" % i
        if key not in self._stages_seen:
            self._stages_seen.add(key)
            self._stages_log("• Диффузия (вариант %d): шаги 1…%d" % (i + 1, n))
        if k == n:
            self._stages_log("✓ Диффузия варианта %d завершена (%d/%d шагов)" % (i + 1, k, n))

    # ------------------------------------------------------------- previews
    def _clear_previews(self):
        for w in self.preview_frame.winfo_children():
            w.destroy()
        self.preview_labels = []

    def _load_preview(self, idx):
        skin_path = self._gen_outdir / ("skin_%d.png" % idx)
        if not skin_path.exists():
            return
        from skinlib import render_front_preview

        try:
            from PIL import Image, ImageTk

            skin = Image.open(skin_path).convert("RGBA")
            preview = render_front_preview(skin, scale=9)
            photo = ImageTk.PhotoImage(preview)
        except Exception as exc:  # noqa: BLE001
            self.q.put(("gen_status", "Не удалось показать превью: %s" % exc))
            return

        self._img_refs.append(photo)
        while len(self.current_skins) <= idx:
            self.current_skins.append(None)
        self.current_skins[idx] = (str(skin_path), preview)

        # lay out in a grid of 2 columns
        col = idx % 2
        row = idx // 2
        self.preview_frame.columnconfigure(col, weight=1)
        lbl = tk.Label(self.preview_frame, image=photo, bg="#1e1e2e", cursor="hand2",
                       highlightthickness=2, highlightbackground="#1e1e2e")
        lbl.grid(row=row, column=col, padx=6, pady=6, sticky="n")
        lbl.bind("<Button-1>", lambda e, i=idx: self._select_variant(i))
        self.preview_labels.append((idx, lbl))
        if idx == 0:
            try:
                self._edit_load_skin(str(skin_path))
            except Exception:
                pass
        if len(self.current_skins) == 1 and idx == 0:
            self._select_variant(0)
        self.save_btn.state(["!disabled"])

    def _select_variant(self, idx):
        self.selected = idx
        for i, lbl in self.preview_labels:
            color = "#8be9a8" if i == idx else "#1e1e2e"
            try:
                lbl.config(highlightbackground=color)
            except Exception:
                pass
        self.status_var.set("Выбран вариант %d. Нажми «Сохранить скин»." % (idx + 1))

    # ------------------------------------------------------------ save / mc
    def _storage_size_mb(self):
        total = 0
        for sub in ("runtime", "model"):
            base = self.data_root / sub
            if base.exists():
                for p in base.rglob("*"):
                    if p.is_file():
                        try:
                            total += p.stat().st_size
                        except OSError:
                            pass
        return total / 1024.0 / 1024.0

    def _refresh_storage_async(self):
        def _run():
            self.q.put(("storage", self._storage_size_mb()))

        threading.Thread(target=_run, daemon=True).start()

    def _on_cleanup(self):
        if self.busy:
            messagebox.showwarning(APP_NAME, "Дождись окончания генерации или нажми «Остановить», затем удаляй файлы.")
            return
        self.status_var.set("Считаю размер скачанных файлов…")

        def _run():
            self.q.put(("clean_confirm", self._storage_size_mb()))

        threading.Thread(target=_run, daemon=True).start()

    def _cleanup_thread(self, freed_mb):
        for sub in ("runtime", "model"):
            target = self.data_root / sub
            try:
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
            except Exception:
                pass
        self.q.put(("cleaned", freed_mb))

    # ------------------------------------------------------- data folder
    def _free_space_text(self, p: Path) -> str:
        try:
            probe = p
            while not probe.exists() and probe.parent != probe:
                probe = probe.parent
            free = shutil.disk_usage(str(probe)).free
            gb = free / 1024.0 ** 3
            need = " — хватает (нужно ~7 ГБ)" if gb >= 7.5 else " — ВНИМАНИЕ: нужно ~7 ГБ!"
            return "Свободно на диске: %.1f ГБ%s" % (gb, need)
        except Exception:
            return ""

    def _refresh_free_label(self):
        try:
            self.free_var.set(self._free_space_text(self.data_root))
        except Exception:
            pass

    def _on_choose_data_dir(self):
        if self.busy:
            messagebox.showwarning(APP_NAME, "Дождись окончания генерации или нажми «Остановить».")
            return
        chosen = filedialog.askdirectory(
            title="Выбери папку для скачивания Python и модели (~7 ГБ)",
            initialdir=str(self.data_root),
        )
        if not chosen:
            return
        self._apply_data_dir(Path(chosen))

    def _on_data_dir_typed(self):
        """User typed/pasted a path into the entry by hand."""
        if getattr(self, "_applying_dir", False):
            return
        raw = self.data_dir_var.get().strip().strip('"')
        if not raw:
            self.data_dir_var.set(str(self.data_root))
            return
        cand = Path(raw).expanduser()
        if not cand.is_absolute():
            cand = (self.root_path / cand)
        try:
            if cand.resolve() == self.data_root.resolve():
                self.data_dir_var.set(str(self.data_root))
                return
        except Exception:
            pass
        self._apply_data_dir(cand)

    def _apply_data_dir(self, new_root: Path):
        """Save the new downloads folder FIRST (so the choice survives
        even if the ~7 GB move is interrupted), then move files in bg."""
        if self.busy:
            messagebox.showwarning(APP_NAME, "Дождись окончания генерации или нажми «Остановить».")
            return
        try:
            if new_root.resolve() == self.data_root.resolve():
                return
        except Exception:
            if str(new_root) == str(self.data_root):
                return
        free_txt = self._free_space_text(new_root)
        if "ВНИМАНИЕ" in free_txt:
            if not messagebox.askyesno(
                APP_NAME,
                "На выбранном диске может не хватить места.\n%s\n\nВсё равно выбрать эту папку?" % free_txt,
            ):
                self.data_dir_var.set(str(self.data_root))
                return
        try:
            new_root.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            self.data_dir_var.set(str(self.data_root))
            messagebox.showerror(APP_NAME, "Не удалось создать папку %s:\n%s" % (new_root, exc))
            return
        # 1) Persist immediately — the folder choice is now durable.
        if not save_data_root(new_root):
            self.data_dir_var.set(str(self.data_root))
            messagebox.showerror(
                APP_NAME,
                "Не удалось сохранить выбор папки рядом с exe.\n\n"
                "Папка с программой, похоже, защищена от записи. "
                "Перемести exe в обычную папку (например, C:\\MinecraftSkinAI) "
                "и попробуй ещё раз.")
            return
        old_root = self.data_root
        self.data_root = new_root
        self._applying_dir = True
        self.data_dir_var.set(str(new_root))
        self._applying_dir = False
        self._refresh_free_label()
        self._refresh_storage_async()
        # 2) Move already-downloaded files in the background (best effort).
        self.status_var.set("Папка загрузки: %s. Переношу скачанные файлы в фоне…" % new_root)
        self.dir_btn.state(["disabled"])
        threading.Thread(target=self._migrate_data_thread,
                         args=(old_root, new_root), daemon=True).start()

    def _migrate_data_thread(self, old_root: Path, new_root: Path):
        moved = []
        errors = []
        try:
            new_root.mkdir(parents=True, exist_ok=True)
            for sub in ("runtime", "model"):
                src = old_root / sub
                dst = new_root / sub
                if not src.exists():
                    continue
                if dst.exists():
                    continue  # already present there; startup will use new one
                try:
                    shutil.move(str(src), str(dst))
                    moved.append(sub)
                except Exception as exc:  # noqa: BLE001
                    errors.append("%s: %s" % (sub, exc))
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))
        self.q.put(("dir_moved", (str(new_root), moved, errors)))

    def _after_dir_moved(self, new_str, moved, errors):
        self.dir_btn.state(["!disabled"])
        self._refresh_storage_async()
        if errors:
            self.status_var.set("Папка загрузки изменена на %s (часть файлов не перенеслась — скачается заново)." % new_str)
            messagebox.showwarning(
                APP_NAME,
                "Папка загрузки теперь: %s\n\nНе удалось перенести: %s\n"
                "Эти файлы приложение скачает заново при следующем запуске." % (new_str, "; ".join(errors)))
        elif moved:
            self.status_var.set("Готово: файлы перенесены в %s." % new_str)
            messagebox.showinfo(
                APP_NAME,
                "Папка загрузки изменена на:\n%s\n\nПеренесено: %s.\n"
                "Можно продолжать работу без перезапуска." % (new_str, ", ".join(moved)))
        else:
            self.status_var.set("Папка загрузки: %s" % new_str)
            messagebox.showinfo(
                APP_NAME,
                "Папка загрузки изменена на:\n%s\n\nФайлов для переноса не было — "
                "при первом запуске всё скачается уже сюда." % new_str)

    # --------------------------------------------------- edit existing skin
    def _edit_load_skin(self, path):
        from PIL import Image
        try:
            skin = Image.open(str(path)).convert("RGBA")
        except Exception as exc:
            messagebox.showerror(APP_NAME, "Не удалось открыть скин: %s" % exc)
            return
        if skin.size == (64, 32):
            from skinlib import classic_to_modern
            skin = classic_to_modern(skin)
        elif skin.size != (64, 64):
            messagebox.showwarning(APP_NAME, "Нужен скин 64×64 (или старый 64×32). Этот файл: %dx%d."
                                 % (skin.size[0], skin.size[1]))
            return
        self._edit_skin_path = str(path)
        from skinlib import modern_to_classic
        self._edit_mask = Image.new("L", (64, 32), 0)
        self._edit_base_classic = modern_to_classic(skin)
        self.edit_info_var.set("Загружен: %s\nКликай по клеткам атласа, чтобы отметить область." % Path(str(path)).name)
        self._draw_edit_canvas()

    def _draw_edit_canvas(self):
        try:
            from PIL import Image, ImageTk
            c = self.edit_canvas
            c.delete("all")
            cell = self._edit_cell
            if getattr(self, "_edit_base_classic", None) is None:
                c.create_text(10, 14, anchor="w", fill="#8be9a8", font=("Segoe UI", 10),
                              text="Загрузи скин или сгенерируй новый — здесь появится атлас 64×32.")
                return
            base = self._edit_base_classic.resize((64 * cell, 32 * cell), Image.NEAREST)
            self._edit_photo = ImageTk.PhotoImage(base)
            c.create_image(0, 0, anchor="nw", image=self._edit_photo)
            # grid
            for x in range(0, 65):
                c.create_line(x * cell, 0, x * cell, 32 * cell, fill="#000000", width=1)
            for y in range(0, 33):
                c.create_line(0, y * cell, 64 * cell, y * cell, fill="#000000", width=1)
            # part labels (visual only)
            for _txt, _lx, _ly in (("HEAD", 33, 1), ("R LEG", 1, 32), ("TORSO", 17, 32), ("R ARM", 41, 32)):
                c.create_text(_lx * cell, (_ly + 32) * cell + 2, anchor="nw", fill="#9a9ab5",
                              font=("Segoe UI", 7), text=_txt)
            # mask overlay
            if self._edit_mask is not None:
                px = self._edit_mask.load()
                for yy in range(32):
                    for xx in range(64):
                        if px[xx, yy]:
                            c.create_rectangle(xx * cell, yy * cell, (xx + 1) * cell, (yy + 1) * cell,
                                               fill="#ff3b6b", outline="", stipple="gray50")
        except Exception:
            pass

    def _on_edit_canvas_click(self, event):
        if getattr(self, "_edit_base_classic", None) is None or self._edit_mask is None:
            return
        cell = self._edit_cell
        cx, cy = int(event.x // cell), int(event.y // cell)
        if 0 <= cx < 64 and 0 <= cy < 32:
            px = self._edit_mask.load()
            px[cx, cy] = 255
            self._draw_edit_canvas()

    def _on_edit_part(self, part):
        if getattr(self, "_edit_base_classic", None) is None or self._edit_mask is None:
            messagebox.showwarning(APP_NAME, "Сначала загрузи скин для редактирования.")
            return
        from PIL import Image
        from skinlib import CLASSIC
        self._edit_mask = Image.new("L", (64, 32), 0)
        if part == "all":
            self._edit_mask = Image.new("L", (64, 32), 255)
            self.edit_info_var.set("Отмечен весь скин целиком.")
        else:
            px = self._edit_mask.load()
            for (x, y, w, h) in CLASSIC[part].values():
                for yy in range(y, y + h):
                    for xx in range(x, x + w):
                        px[xx, yy] = 255
            self.edit_info_var.set("Отмечена часть: %s. Опиши справа, что там изменить." % part)
        self._draw_edit_canvas()

    def _on_edit_canvas_erase(self, event):
        if getattr(self, "_edit_base_classic", None) is None or self._edit_mask is None:
            return
        cell = self._edit_cell
        cx, cy = int(event.x // cell), int(event.y // cell)
        if 0 <= cx < 64 and 0 <= cy < 32:
            px = self._edit_mask.load()
            px[cx, cy] = 0
            self._draw_edit_canvas()

    def _on_edit_all(self):
        if self._edit_mask is None:
            messagebox.showwarning(APP_NAME, "Сначала загрузи скин.")
            return
        from PIL import Image
        self._edit_mask = Image.new("L", (64, 32), 255)
        self._draw_edit_canvas()
        self.edit_info_var.set("Отмечен весь скин целиком.")

    def _on_edit_clear(self):
        if self._edit_mask is None:
            return
        from PIL import Image
        self._edit_mask = Image.new("L", (64, 32), 0)
        self._draw_edit_canvas()

    def _on_load_edit_skin(self):
        chosen = filedialog.askopenfilename(
            title="Выбери готовый скин Minecraft",
            filetypes=[("PNG скины", "*.png"), ("Все файлы", "*.*")],
        )
        if chosen:
            self._edit_load_skin(chosen)

    def _on_edit_generate(self):
        if self.busy:
            return
        if not self._edit_skin_path:
            messagebox.showwarning(APP_NAME, "Сначала загрузи скин для редактирования (или сгенерируй новый — он подхватится сам).")
            return
        prompt = self.edit_prompt_var.get().strip()
        if not prompt:
            messagebox.showwarning(APP_NAME, "Напиши, что изменить, например: \"black tricorn hat instead of the current hat\"")
            return
        if self._edit_mask is None or not any(self._edit_mask.getdata()):
            if not messagebox.askyesno(APP_NAME, "Область не отмечена. Редактировать весь скин целиком?"):
                return
            self._on_edit_all()
        from downloader import model_dir, pylibs_dir
        outdir = self._skins_dir()
        outdir.mkdir(parents=True, exist_ok=True)
        mask_path = outdir / "edit_mask.png"
        try:
            if Path(self._edit_skin_path).resolve() == mask_path.resolve():
                mask_path = outdir / "edit_mask_current.png"
        except Exception:
            pass
        self._edit_mask.save(mask_path)
        try:
            seed = int(self.seed_var.get().strip() or "0")
        except ValueError:
            seed = 0
        if seed == 0:
            seed = int(time.time()) % 1000000000
        self.current_skins = []
        self.selected = 0
        self._clear_previews()
        self._img_refs = []
        self.busy = True
        self.gen_btn.state(["disabled"])
        self.edit_btn.state(["disabled"])
        self.stop_btn.state(["disabled"])
        self.progress["value"] = 0
        self._stages_clear()
        self._stages_log("• Редактирую готовый скин по описанию: %s" % prompt[:80])
        self._stages_log("• Исходник: %s" % self._edit_skin_path)
        self.status_var.set("Редактирую отмеченную область скина…")
        args = [
            "--pylibs", str(pylibs_dir(self.data_root)),
            "--model", str(model_dir(self.data_root)),
            "--prompt", prompt,
            "--seed", str(seed),
            "--steps", str(int(self.steps_var.get())),
            "--guidance", "%.2f" % self.guidance_var.get(),
            "--count", str(int(self.count_var.get())),
            "--outdir", str(outdir),
            "--edit-skin", str(self._edit_skin_path),
            "--edit-mask", str(mask_path),
            "--edit-strength", "%.2f" % float(self.edit_strength_var.get()),
        ]
        self._gen_args = args
        self._gen_outdir = outdir
        self._gen_count = int(self.count_var.get())
        self._spawn_worker()

    def _on_save(self):
        if not self.current_skins or self.selected >= len(self.current_skins):
            return
        item = self.current_skins[self.selected]
        if item is None:
            return
        src = Path(item[0])
        default = "skin_%s.png" % time.strftime("%Y%m%d_%H%M%S")
        dest = filedialog.asksaveasfilename(
            title="Сохранить скин Minecraft 64×64",
            initialfile=default,
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
        )
        if not dest:
            return
        try:
            import shutil

            shutil.copyfile(src, dest)
            self.status_var.set("Скин сохранён: %s" % dest)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(APP_NAME, "Не удалось сохранить: %s" % exc)

    # ------------------------------------------------- second layer / merge
    def _current_skin_image(self):
        """Skin used by overlay/merge: editor skin first, then selected variant."""
        from PIL import Image

        if getattr(self, "_edit_skin_path", None):
            try:
                skin = Image.open(self._edit_skin_path).convert("RGBA")
                if skin.size == (64, 32):
                    from skinlib import classic_to_modern
                    skin = classic_to_modern(skin)
                if skin.size == (64, 64):
                    return skin
            except Exception:
                pass
        if self.current_skins and 0 <= self.selected < len(self.current_skins):
            item = self.current_skins[self.selected]
            if item:
                try:
                    return Image.open(item[0]).convert("RGBA")
                except Exception:
                    pass
        return None

    def _show_result_skin(self, skin, label):
        """Save a processed skin under skins/, show it as the selected variant."""
        from PIL import Image, ImageTk
        from skinlib import render_front_preview

        outdir = self._skins_dir()
        outdir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        # result_ prefix: next generation only deletes skin_*.png / gen_*.png,
        # so a built overlay / merged skin stays on disk until the user saves it.
        path = outdir / ("result_%s.png" % stamp)
        skin.convert("RGBA").save(path)
        preview = render_front_preview(skin, scale=9)
        photo = ImageTk.PhotoImage(preview)
        self._img_refs = [photo]
        self.current_skins = [(str(path), preview)]
        self.selected = 0
        self._clear_previews()
        lbl = tk.Label(self.preview_frame, image=photo, bg="#1e1e2e", cursor="hand2",
                       highlightthickness=2, highlightbackground="#8be9a8")
        lbl.grid(row=0, column=0, padx=6, pady=6, sticky="n")
        lbl.bind("<Button-1>", lambda e: self._select_variant(0))
        self.preview_labels = [(0, lbl)]
        self.save_btn.state(["!disabled"])
        try:
            self._edit_load_skin(str(path))
        except Exception:
            pass
        self.status_var.set(label)
        self._stages_log("✓ " + label)

    def _overlay_parts(self):
        parts = []
        if self.over_parts["head"].get():
            parts.append("head")
        if self.over_parts["torso"].get():
            parts.append("torso")
        if self.over_parts["arms"].get():
            parts.extend(["right_arm", "left_arm"])
        if self.over_parts["legs"].get():
            parts.extend(["right_leg", "left_leg"])
        return tuple(parts)

    def _on_build_overlay(self):
        if self.busy:
            messagebox.showwarning(APP_NAME, "Дождись окончания генерации или нажми «Остановить».")
            return
        skin = self._current_skin_image()
        if skin is None:
            messagebox.showwarning(APP_NAME, "Сначала сгенерируй скин или загрузи готовый PNG в редакторе выше.")
            return
        parts = self._overlay_parts()
        if not parts:
            messagebox.showwarning(APP_NAME, "Отметь хотя бы одну часть: голову, торс, руки или ноги.")
            return
        if getattr(self, "over_neural_var", None) is not None and self.over_neural_var.get():
            self._start_neural_finish(skin, "overlay", parts)
            return
        try:
            from skinlib import build_second_layer
            result = build_second_layer(
                skin,
                expand=int(self.over_expand_var.get()),
                shade=float(self.over_shade_var.get()),
                parts=parts,
            )
            self._show_result_skin(result, "Второй слой построен своим алгоритмом: контур по деталям основы, затемнённая тень. Сохрани PNG и включи второй слой в настройках скина в игре.")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(APP_NAME, "Не удалось построить второй слой: %s" % exc)

    def _on_clear_overlay(self):
        if self.busy:
            messagebox.showwarning(APP_NAME, "Дождись окончания генерации или нажми «Остановить».")
            return
        skin = self._current_skin_image()
        if skin is None:
            messagebox.showwarning(APP_NAME, "Сначала сгенерируй скин или загрузи готовый PNG в редакторе выше.")
            return
        parts = self._overlay_parts()
        if not parts:
            messagebox.showwarning(APP_NAME, "Отметь хотя бы одну часть: голову, торс, руки или ноги.")
            return
        try:
            from skinlib import clear_second_layer
            result = clear_second_layer(skin, parts=parts)
            self._show_result_skin(result, "Второй слой убран для выбранных частей; основа скина не изменилась.")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(APP_NAME, "Не удалось убрать второй слой: %s" % exc)

    def _on_merge_pick(self, part):
        chosen = filedialog.askopenfilename(
            title="Выбери скин-донор (%s)" % part,
            filetypes=[("PNG скины", "*.png"), ("Все файлы", "*.*")],
        )
        if chosen:
            self.merge_vars[part].set(chosen)

    def _load_skin_for_merge(self, path):
        from PIL import Image
        from skinlib import classic_to_modern

        skin = Image.open(str(path)).convert("RGBA")
        if skin.size == (64, 32):
            skin = classic_to_modern(skin)
        if skin.size != (64, 64):
            raise ValueError("нужен скин 64×64 или 64×32, а этот файл %dx%d" % skin.size)
        return skin

    def _on_merge_build(self):
        if self.busy:
            messagebox.showwarning(APP_NAME, "Дождись окончания генерации или нажми «Остановить».")
            return
        base = self._current_skin_image()
        if base is None:
            messagebox.showwarning(APP_NAME, "Сначала сгенерируй скин или загрузи базовый PNG в редакторе выше.")
            return
        donors = {}
        for part, var in self.merge_vars.items():
            chosen = var.get().strip()
            if not chosen:
                continue
            try:
                donors[part] = self._load_skin_for_merge(chosen)
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror(APP_NAME, "Не удалось открыть донора части «%s»:\n%s" % (part, exc))
                return
        if not donors:
            messagebox.showwarning(APP_NAME, "Выбери хотя бы одного донора: укажи файл рядом с нужной частью тела.")
            return
        try:
            from skinlib import merge_skins
            assembled = merge_skins(base, donors)
            if getattr(self, "merge_neural_var", None) is not None and self.merge_neural_var.get():
                self._start_neural_finish(assembled, "merge", tuple(sorted(donors)))
                return
            result = assembled
            names = ", ".join(sorted(donors))
            self._show_result_skin(result, "Объединённый скин собран. Заменённые части: %s. Теперь сохрани PNG." % names)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(APP_NAME, "Не удалось объединить скины: %s" % exc)

    def _start_neural_finish(self, skin, mode, parts):
        """Run the same SD1.5 (img2img) to polish an assembled skin.

        `skin` is already pixel-exact (procedural overlay or donor merge).
        The worker only accepts model pixels inside the neural mask, so the
        assembled parts can never be repainted away.
        """
        from downloader import model_dir, pylibs_dir
        from skinlib import overlay_neural_mask, merge_neural_mask

        outdir = self._skins_dir()
        outdir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        src_path = outdir / ("finish_src_%s.png" % stamp)
        mask_path = outdir / ("finish_mask_%s.png" % stamp)
        skin.convert("RGBA").save(src_path)
        if mode == "overlay":
            mask = overlay_neural_mask(parts, dilate=1)
            prompt = ("minecraft skin texture, detailed pixel-art clothing: "
                      "hat, jacket, sleeves and pants with clear folds, seams and trim, "
                      "matching the existing outfit colors and style")
            log_line = "• Нейросеть доводит второй слой: перерисовывает одежду, затем второй слой перестраивается по основе…"
        else:
            mask = merge_neural_mask(parts, dilate=1)
            prompt = ("minecraft skin texture, seamless pixel-art outfit, "
                      "smoothly blended clothing between head, torso, arms and legs, "
                      "consistent colors and style across all body parts")
            log_line = "• Нейросеть доводит объединение: сглаживает стыки между частями…"
        mask.save(mask_path)
        try:
            seed = int(self.seed_var.get().strip() or "0")
        except ValueError:
            seed = 0
        if seed == 0:
            seed = int(time.time()) % 1000000000
        self._finish_mode = mode
        self._finish_label = ("Второй слой доведён нейросетью и перестроен по обновлённой одежде. "
                              "Сохрани PNG и включи второй слой в настройках скина в игре."
                              if mode == "overlay" else
                              "Объединённый скин собран и доведён нейросетью: стыки сглажены, доноры сохранены. Теперь сохрани PNG.")
        self.current_skins = []
        self.selected = 0
        self._clear_previews()
        self._img_refs = []
        self.busy = True
        self.gen_btn.state(["disabled"])
        try:
            self.edit_btn.state(["disabled"])
        except Exception:
            pass
        self.stop_btn.state(["disabled"])
        self.progress["value"] = 0
        self._stages_clear()
        self._stages_log(log_line)
        self.status_var.set("Нейросеть доводит скин…")
        args = [
            "--pylibs", str(pylibs_dir(self.data_root)),
            "--model", str(model_dir(self.data_root)),
            "--prompt", prompt,
            "--seed", str(seed),
            "--steps", str(int(self.steps_var.get())),
            "--guidance", "%.2f" % self.guidance_var.get(),
            "--count", "1",
            "--outdir", str(outdir),
            "--edit-skin", str(src_path),
            "--edit-mask", str(mask_path),
            "--edit-strength", "0.45" if mode == "merge" else "0.55",
            "--finish-mode", mode,
            "--finish-parts", ",".join(parts),
            "--finish-expand", str(int(self.over_expand_var.get())),
            "--finish-shade", "%.2f" % float(self.over_shade_var.get()),
        ]
        self._gen_args = args
        self._gen_outdir = outdir
        self._gen_count = 1
        self._spawn_worker()

    def _on_open_folder(self):
        folder = self._skins_dir()
        folder.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(folder))  # Windows
        except Exception:
            try:
                subprocess.Popen(["xdg-open", str(folder)])
            except Exception:
                pass

    # ------------------------------------------------- style merge (v1.5)
    def _style_donor_refresh(self):
        try:
            self.style_donor_list.delete(0, "end")
            for i, d in enumerate(getattr(self, "style_donors", [])):
                m = d.get("mask")
                cnt = 0
                if m is not None:
                    cnt = sum(1 for v in m.getdata() if v > 127)
                self.style_donor_list.insert(
                    "end", "%d. %s — отмечено пикселей: %d" % (i + 1, Path(d["path"]).name, cnt))
        except Exception:
            pass

    def _on_style_main_current(self):
        skin = self._current_skin_image()
        if skin is None:
            messagebox.showwarning(APP_NAME, "Сначала сгенерируй скин или загрузи PNG в редакторе выше — он станет основным.")
            return
        outdir = self._skins_dir()
        outdir.mkdir(parents=True, exist_ok=True)
        p = outdir / ("style_main_%s.png" % time.strftime("%Y%m%d_%H%M%S"))
        skin.convert("RGBA").save(p)
        self.style_main_var.set(str(p))
        self.status_var.set("Основной скин (стиль): %s" % p.name)

    def _on_style_main_pick(self):
        chosen = filedialog.askopenfilename(
            title="Выбери ОСНОВНОЙ скин (его стиль сохраняем)",
            filetypes=[("PNG скины", "*.png"), ("Все файлы", "*.*")])
        if chosen:
            self.style_main_var.set(chosen)

    def _on_style_add_donor(self):
        chosen = filedialog.askopenfilename(
            title="Выбери скин-донор (от него отметишь пиксели)",
            filetypes=[("PNG скины", "*.png"), ("Все файлы", "*.*")])
        if not chosen:
            return
        from PIL import Image
        self.style_donors.append({"path": chosen, "mask": Image.new("L", (64, 32), 0)})
        self._style_donor_refresh()
        try:
            self.style_donor_list.selection_set(len(self.style_donors) - 1)
        except Exception:
            pass
        self._on_style_edit_donor()

    def _on_style_remove_donor(self):
        try:
            sel = self.style_donor_list.curselection()
        except Exception:
            sel = ()
        if not sel:
            messagebox.showwarning(APP_NAME, "Сначала выбери донора в списке выше.")
            return
        del self.style_donors[int(sel[0])]
        self._style_donor_refresh()

    def _on_style_donor_all(self):
        try:
            sel = self.style_donor_list.curselection()
        except Exception:
            sel = ()
        if not sel:
            messagebox.showwarning(APP_NAME, "Сначала выбери донора в списке выше.")
            return
        from PIL import Image
        self.style_donors[int(sel[0])]["mask"] = Image.new("L", (64, 32), 255)
        self._style_donor_refresh()

    def _on_style_edit_donor(self):
        try:
            sel = self.style_donor_list.curselection()
        except Exception:
            sel = ()
        if not sel:
            messagebox.showwarning(APP_NAME, "Сначала добавь донора кнопкой «＋ Добавить донора» "
                                             "и выбери его в списке.")
            return
        idx = int(sel[0])
        donor = self.style_donors[idx]
        try:
            skin = self._load_skin_for_merge(donor["path"])
        except Exception as exc:
            messagebox.showerror(APP_NAME, "Не удалось открыть донора:\n%s" % exc)
            return
        from skinlib import modern_to_classic
        win = tk.Toplevel(self)
        win.title("Пиксели донора: %s" % Path(donor["path"]).name)
        win.configure(bg="#1e1e2e")
        ttk.Label(win, text="Кликай по атласу донора: левая кнопка — взять пиксель от этого донора, "
                            "правая — снять. Отмеченное потом перерисует нейросеть в стиле основного скина.",
                  style="Sub.TLabel").pack(anchor="w", padx=8, pady=(8, 4))
        cell = 7
        canvas = tk.Canvas(win, width=64 * cell, height=32 * cell, bg="#14141f",
                           highlightthickness=1, highlightbackground="#3a3a55", cursor="crosshair")
        canvas.pack(padx=8, pady=(0, 6))
        base_classic = modern_to_classic(skin)
        holder = {}

        def _draw():
            from PIL import Image as _I
            from PIL import ImageTk
            canvas.delete("all")
            big = base_classic.resize((64 * cell, 32 * cell), _I.NEAREST)
            holder["photo"] = ImageTk.PhotoImage(big)
            canvas.create_image(0, 0, anchor="nw", image=holder["photo"])
            for gx in range(65):
                canvas.create_line(gx * cell, 0, gx * cell, 32 * cell, fill="#000000", width=1)
            for gy in range(33):
                canvas.create_line(0, gy * cell, 64 * cell, gy * cell, fill="#000000", width=1)
            px = donor["mask"].load()
            for yy in range(32):
                for xx in range(64):
                    if px[xx, yy]:
                        canvas.create_rectangle(xx * cell, yy * cell, (xx + 1) * cell, (yy + 1) * cell,
                                                fill="#ff3b6b", outline="", stipple="gray50")

        def _paint(ev, val):
            cx, cy = int(ev.x // cell), int(ev.y // cell)
            if 0 <= cx < 64 and 0 <= cy < 32:
                donor["mask"].load()[cx, cy] = val
                _draw()

        canvas.bind("<Button-1>", lambda e: _paint(e, 255))
        canvas.bind("<B1-Motion>", lambda e: _paint(e, 255))
        canvas.bind("<Button-3>", lambda e: _paint(e, 0))
        canvas.bind("<B3-Motion>", lambda e: _paint(e, 0))
        _draw()

        def _part(part):
            from PIL import Image as _I2
            from skinlib import CLASSIC as _CL
            donor["mask"] = _I2.new("L", (64, 32), 0)
            if part == "all":
                donor["mask"] = _I2.new("L", (64, 32), 255)
            else:
                pxm = donor["mask"].load()
                for (x, y, w, h) in _CL[part].values():
                    for yy in range(y, y + h):
                        for xx in range(x, x + w):
                            pxm[xx, yy] = 255
            _draw()

        rowb = ttk.Frame(win)
        rowb.pack(fill="x", padx=8, pady=(0, 4))
        for _lbl, _p in (("Лицо+голова", "head"), ("Торс", "torso"),
                         ("Правая рука", "right_arm"), ("Правая нога", "right_leg"), ("Весь скин", "all")):
            ttk.Button(rowb, text=_lbl, command=lambda pp=_p: _part(pp)).pack(side="left", padx=2)

        def _done():
            self._style_donor_refresh()
            win.destroy()

        ttk.Button(win, text="Готово", style="Accent.TButton", command=_done).pack(fill="x", padx=8, pady=(0, 8))
        win.wait_window()
        self._style_donor_refresh()

    def _on_style_merge_build(self):
        if self.busy:
            messagebox.showwarning(APP_NAME, "Дождись окончания генерации или нажми «Остановить».")
            return
        main_path = (self.style_main_var.get().strip() if getattr(self, "style_main_var", None) else "")
        if not main_path:
            self._on_style_main_current()
            main_path = self.style_main_var.get().strip()
            if not main_path:
                return
        donors = getattr(self, "style_donors", [])
        if not donors:
            messagebox.showwarning(APP_NAME, "Добавь хотя бы одного донора кнопкой «＋ Добавить донора» "
                                             "и отметь его пиксели.")
            return
        try:
            main_skin = self._load_skin_for_merge(main_path)
            specs = []
            for d in donors:
                if d.get("mask") is None or not any(d["mask"].getdata()):
                    continue
                specs.append((self._load_skin_for_merge(d["path"]), d["mask"]))
        except Exception as exc:
            messagebox.showerror(APP_NAME, "Не удалось открыть основной скин или донора:\n%s" % exc)
            return
        if not specs:
            messagebox.showwarning(APP_NAME, "Ни у одного донора не отмечены пиксели. "
                                             "Выбери донора в списке и нажми «Отметить пиксели донора».")
            return
        try:
            from skinlib import assemble_style_merge
            assembled, union = assemble_style_merge(main_skin, specs)
            if getattr(self, "style_neural_var", None) is not None and self.style_neural_var.get():
                self._start_style_finish(assembled, union)
                return
            self._show_result_skin(assembled, "Стили объединены пиксельно: отмеченные пиксели доноров на основном скине. "
                                              "Нейросетевая подгонка стиля выключена — включи галочку, чтобы модель перерисовала донорские пиксели в стиле основного.")
        except Exception as exc:
            messagebox.showerror(APP_NAME, "Не удалось объединить стили: %s" % exc)

    def _start_style_finish(self, assembled, union):
        """Neural style adaptation: same SD1.5 img2img redraws donor-marked
        pixels in the MAIN skin's style. Final assembly restores every
        main-skin pixel outside the donor union bit-for-bit."""
        from downloader import model_dir, pylibs_dir
        from skinlib import style_merge_adapt_mask
        from PIL import Image as _Im
        outdir = self._skins_dir()
        outdir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        src_path = outdir / ("style_src_%s.png" % stamp)
        adapt_path = outdir / ("style_adapt_%s.png" % stamp)
        union_path = outdir / ("style_union_%s.png" % stamp)
        assembled.convert("RGBA").save(src_path)
        style_merge_adapt_mask(union, dilate=2).save(adapt_path)
        _Im.fromarray((union.astype("uint8") * 255), "L").save(union_path)
        prompt = ("minecraft skin texture in ONE consistent pixel-art style, "
                  "all parts matching the main outfit: same color palette, same shading, "
                  "same level of detail and clean pixel edges everywhere, "
                  "seamless unified character design, head torso arms and legs in one style")
        try:
            seed = int(self.seed_var.get().strip() or "0")
        except ValueError:
            seed = 0
        if seed == 0:
            seed = int(time.time()) % 1000000000
        self._finish_mode = "style"
        self._finish_label = ("Стили объединены: нейросеть подогнала донорские пиксели под основной стиль, "
                              "остальной скин остался от основного бит-в-бит. Теперь сохрани PNG.")
        self.current_skins = []
        self.selected = 0
        self._clear_previews()
        self._img_refs = []
        self.busy = True
        self.gen_btn.state(["disabled"])
        try:
            self.edit_btn.state(["disabled"])
        except Exception:
            pass
        self.stop_btn.state(["disabled"])
        self.progress["value"] = 0
        self._stages_clear()
        self._stages_log("• Нейросеть объединяет стили: перерисовывает отмеченные пиксели доноров "
                         "в стиле основного скина (палитра, тени, детализация)…")
        self.status_var.set("Нейросеть подгоняет доноров под основной стиль…")
        args = [
            "--pylibs", str(pylibs_dir(self.data_root)),
            "--model", str(model_dir(self.data_root)),
            "--prompt", prompt,
            "--seed", str(seed),
            "--steps", str(int(self.steps_var.get())),
            "--guidance", "%.2f" % self.guidance_var.get(),
            "--count", "1",
            "--outdir", str(outdir),
            "--edit-skin", str(src_path),
            "--edit-mask", str(adapt_path),
            "--edit-strength", "%.2f" % float(self.style_strength_var.get()),
            "--finish-mode", "style",
            "--finish-union", str(union_path),
            "--finish-expand", str(int(self.over_expand_var.get())),
            "--finish-shade", "%.2f" % float(self.over_shade_var.get()),
        ]
        self._gen_args = args
        self._gen_outdir = outdir
        self._gen_count = 1
        self._spawn_worker()

    # --------------------------------------------------------- Minecraft API
    def _on_mc_login(self):
        self.mc_var.set("Открываю вход Microsoft в браузере…")
        threading.Thread(target=self._mc_login_thread, daemon=True).start()

    def _mc_login_thread(self):
        try:
            import minecraft_api as mc

            code_url = mc.start_device_login()
            self.after(0, lambda: webbrowser.open(code_url))
            self.after(0, lambda: self.mc_var.set("Введи код на открывшейся странице Microsoft (код на экране браузера), затем дождись входа…"))
            # The device-code page shows the code itself; poll for completion.
            token = mc.wait_for_token()
            name = mc.get_profile_name(token)
            self.minecraft_token = token
            self.minecraft_name = name
            self.after(0, lambda: self._mc_logged_in(name))
        except Exception as exc:  # noqa: BLE001
            self.after(0, lambda e=str(exc): self.mc_var.set("Ошибка входа: %s" % e))

    def _mc_logged_in(self, name):
        self.mc_var.set("Вход выполнен: %s. Теперь выбери скин и нажми «Установить»." % name)
        self.mc_apply_btn.state(["!disabled"])
        self.mc_login_btn.config(text="Войти снова (другой аккаунт)")

    def _on_mc_apply(self):
        if not self.minecraft_token:
            messagebox.showwarning(APP_NAME, "Сначала войди в Microsoft.")
            return
        if not self.current_skins or self.selected >= len(self.current_skins):
            messagebox.showwarning(APP_NAME, "Сначала сгенерируй скин.")
            return
        item = self.current_skins[self.selected]
        if item is None:
            return
        path = item[0]
        self.mc_var.set("Загружаю скин на аккаунт %s…" % self.minecraft_name)
        threading.Thread(target=self._mc_apply_thread, args=(path,), daemon=True).start()

    def _mc_apply_thread(self, path):
        try:
            import minecraft_api as mc

            mc.upload_skin(self.minecraft_token, path, model="classic")
            self.after(0, lambda: self.mc_var.set("Скин установлен на аккаунт %s! Обновится в игре за минуту." % self.minecraft_name))
        except Exception as exc:  # noqa: BLE001
            self.after(0, lambda e=str(exc): self.mc_var.set("Не удалось установить скин: %s" % e))

    def _on_close(self):
        proc = self.worker_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        self.destroy()


def worker_entry(argv):
    """--worker ... : run generation inside this same exe."""
    # genworker must be importable from the bundled modules.
    import genworker

    return genworker.worker_main(argv)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        sys.exit(worker_entry(sys.argv[2:]))
    app = SkinApp()
    app.mainloop()


if __name__ == "__main__":
    main()
