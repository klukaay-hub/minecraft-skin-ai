"""First-run downloader.

Downloads (once, ~7 GB total):
  * PyTorch 2.0.1 + CUDA 11.8 wheel (Windows, CPython 3.10) + its small
    pure/binary dependencies, extracted into <root>/runtime/pylibs
  * The pre-trained Minecraft skin model (monadical-labs fine-tuned
    Stable Diffusion 1.5, safetensors) into <root>/model

After this the app works fully offline. The user trains nothing.
"""
import json
import os
import urllib.request
import urllib.error
import zipfile
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MinecraftSkinAI/1.0"}

TORCH_URL = (
    "https://download.pytorch.org/whl/cu118/"
    "torch-2.0.1%2Bcu118-cp310-cp310-win_amd64.whl"
)

# v1.5.3: portable CPython 3.10 (embeddable zip from python.org). The
# generation worker runs under this real interpreter instead of inside
# the PyInstaller-frozen exe, whose bundled stdlib lacks modules the
# downloaded torch/diffusers stack needs (pickletools etc.).
PYEMBED_URL = (
    "https://www.python.org/ftp/python/3.10.11/python-3.10.11-embed-amd64.zip"
)
PYEMBED_EXE = "python.exe"

# (PyPI name, version) — era-matched to torch 2.0.1 / diffusers 0.21.4
SMALL_DEPS = [
    # v1.5.4: numpy/Pillow previously lived ONLY inside the exe. Since
    # v1.5.3 the worker runs under portable CPython, so they must be
    # downloaded too ("No module named numpy" otherwise). Also the
    # remaining non-extra closure found by wheel-metadata audit:
    # importlib-metadata (+zipp) for diffusers, click/joblib for
    # sacremoses. Versions era-matched, cp310-win wheels verified.
    ("numpy", "1.26.4"),
    ("Pillow", "10.4.0"),
    ("importlib-metadata", "4.13.0"),
    ("zipp", "3.15.0"),
    ("click", "8.1.7"),
    ("joblib", "1.3.2"),
    ("sympy", "1.12"),
    ("mpmath", "1.3.0"),
    ("networkx", "3.1"),
    ("jinja2", "3.1.2"),
    ("MarkupSafe", "2.1.3"),
    ("fsspec", "2023.6.0"),
    ("filelock", "3.12.2"),
    ("typing_extensions", "4.8.0"),
    ("diffusers", "0.21.4"),
    ("transformers", "4.32.1"),
    ("accelerate", "0.21.0"),
    ("safetensors", "0.3.3"),
    ("huggingface-hub", "0.16.4"),
    ("tokenizers", "0.13.3"),
    ("regex", "2023.8.8"),
    ("sacremoses", "0.1.1"),
    ("tqdm", "4.66.1"),
    ("colorama", "0.4.6"),
    ("PyYAML", "6.0.1"),
    ("packaging", "23.1"),
    ("psutil", "5.9.5"),
    ("requests", "2.31.0"),
    ("urllib3", "2.0.4"),
    ("certifi", "2023.7.22"),
    ("charset-normalizer", "3.2.0"),
    ("idna", "3.4"),
]

HF_BASE = "https://huggingface.co/monadical-labs/minecraft-skin-generator/resolve/main/"
MODEL_FILES = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "feature_extractor/preprocessor_config.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "unet/config.json",
    "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
]

MB = 1024 * 1024


def pylibs_dir(root: Path) -> Path:
    return Path(root) / "runtime" / "pylibs"


def model_dir(root: Path) -> Path:
    return Path(root) / "model"


def runtime_ready(root: Path) -> bool:
    """True only if a previous run COMPLETED extraction. The .ok marker
    is written last; a torch/ dir alone may be a half-extracted wheel
    from an interrupted run and must trigger a repair download."""
    p = pylibs_dir(root)
    return (
        (p / ".ok").exists()
        and (p / "torch" / "__init__.py").is_file()
        and (p / "diffusers").is_dir()
        and (p / "transformers").is_dir()
        and (p / "numpy").is_dir()
        and (p / "PIL").is_dir()
        and portable_python_exe(root).is_file()
    )


def model_ready(root: Path) -> bool:
    m = model_dir(root)
    return all((m / f).is_file() and (m / f).stat().st_size > 0 for f in MODEL_FILES)


def portable_python_exe(root: Path) -> Path:
    """Portable CPython 3.10 used to run the generation worker."""
    return Path(root) / "runtime" / "python-embed" / PYEMBED_EXE


def ensure_portable_python(root: Path, cb=None):
    """Download+unpack the embeddable CPython into <root>/runtime/
    python-embed (~30 MB, once). No-op when already installed, so
    upgrading users keep their existing downloaded runtime/model."""
    dest_dir = portable_python_exe(root).parent
    exe = dest_dir / PYEMBED_EXE
    if exe.is_file() and (dest_dir / "python310.dll").is_file():
        if cb:
            cb("Портативный Python уже установлен")
        return exe
    dest_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(root) / "runtime" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    zip_path = cache / "python-3.10.11-embed-amd64.zip"
    if cb:
        cb("Скачиваю портативный Python (нужен воркеру генерации)…")
    download_file(PYEMBED_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    try:
        zip_path.unlink()
    except OSError:
        pass
    # Embeddable distros keep site-packages behind a disabled _pth file.
    pth = dest_dir / "python310._pth"
    if pth.is_file():
        txt = pth.read_text(encoding="utf-8", errors="ignore")
        if "python310.zip" not in txt:
            pth.write_text("python310.zip\n.\n\nimport site\n", encoding="utf-8")
    if not exe.is_file():
        raise RuntimeError("Портативный Python не распаковался (нет python.exe)")
    if cb:
        cb("Портативный Python готов")
    return exe


def _head_length(url):
    try:
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=30) as resp:
            val = resp.headers.get("Content-Length")
            return int(val) if val else None
    except Exception:
        return None


def download_file(url, dest: Path, cb=None):
    """Download with resume. cb(downloaded_bytes, total_bytes_or_None).
    Returns True if a download happened, False if file was already complete."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = _head_length(url)
    if dest.exists() and total and dest.stat().st_size == total:
        if cb:
            cb(total, total)
        return False

    tmp = Path(str(dest) + ".part")
    start = tmp.stat().st_size if tmp.exists() else 0
    if total and start >= total:
        # .part already holds the whole file (previous run died right
        # before the rename) — just promote it.
        os.replace(tmp, dest)
        if cb:
            cb(total, total)
        return True
    headers = dict(UA)
    if start > 0 and total:
        headers["Range"] = "bytes=%d-" % start
    req = urllib.request.Request(url, headers=headers)
    downloaded = start
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and total and start >= total:
            os.replace(tmp, dest)
            if cb:
                cb(total, total)
            return True
        raise
    with resp:
        if start > 0 and resp.status != 206:
            start = 0
            downloaded = 0
        mode = "ab" if start > 0 else "wb"
        with open(tmp, mode) as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if cb:
                    cb(downloaded, total)
    if total and tmp.stat().st_size != total:
        raise IOError("Неполная загрузка %s: %d из %d байт. Запусти ещё раз — докачается." % (dest.name, tmp.stat().st_size, total))
    os.replace(tmp, dest)
    return True


def resolve_pypi_wheel(name, version):
    url = "https://pypi.org/pypi/%s/%s/json" % (name, version)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    best = None
    best_score = -1
    for f in data.get("urls", []):
        fn = f.get("filename", "")
        if not fn.endswith(".whl"):
            continue
        if "win_amd64" in fn and "cp310" in fn:
            score = 5
        elif "win_amd64" in fn and "abi3" in fn:
            score = 4
        elif "win_amd64" in fn:
            score = 3
        elif "cp310" in fn:
            score = 2
        elif fn.endswith("none-any.whl"):
            score = 1
        else:
            continue
        if score > best_score:
            best = f["url"]
            best_score = score
    if not best:
        raise RuntimeError("Не нашёл Windows-колесо для %s==%s" % (name, version))
    return best


def _extract_wheel(zip_path: Path, target: Path, progress_cb=None):
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        total_size = sum(i.file_size for i in infos) or 1
        done = 0
        for info in infos:
            zf.extract(info, target)
            done += info.file_size
            if progress_cb:
                progress_cb(done / total_size)


def _wipe_path(p: Path):
    """Remove a file/dir tree. Used before re-extracting a wheel so a
    half-extracted package from an interrupted run cannot poison the
    repaired install (mixed old/new files -> bizarre import errors)."""
    import shutil

    try:
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists() or p.is_symlink():
            p.unlink()
    except OSError:
        pass


# Top-level import name(s) each SMALL_DEPS dist provides. Used to
# detect half-extracted installs: a package dir existing is NOT proof
# its files are complete (interrupted extraction leaves the dir but
# drops files like PIL/_imaging*.pyd or numpy/core/_multiarray_umath).
_TOPLEVELS = {
    "sympy": ["sympy"], "mpmath": ["mpmath"], "networkx": ["networkx"],
    "jinja2": ["jinja2"], "MarkupSafe": ["markupsafe"],
    "fsspec": ["fsspec"], "filelock": ["filelock"],
    "typing_extensions": ["typing_extensions"],
    "diffusers": ["diffusers"], "transformers": ["transformers"],
    "accelerate": ["accelerate"], "safetensors": ["safetensors"],
    "huggingface-hub": ["huggingface_hub"], "tokenizers": ["tokenizers"],
    "regex": ["regex"], "sacremoses": ["sacremoses"], "tqdm": ["tqdm"],
    "colorama": ["colorama"], "PyYAML": ["yaml"], "packaging": ["packaging"],
    "psutil": ["psutil"], "requests": ["requests"], "urllib3": ["urllib3"],
    "certifi": ["certifi"], "charset-normalizer": ["charset_normalizer"],
    "idna": ["idna"], "numpy": ["numpy"], "Pillow": ["PIL"],
    "importlib-metadata": ["importlib_metadata"], "zipp": ["zipp"],
    "click": ["click"], "joblib": ["joblib"],
}


def _dep_installed(pylibs: Path, name: str) -> bool:
    """True only if EVERY top-level of the dist is present on disk."""
    for top in _TOPLEVELS.get(name, [name.replace("-", "_")]):
        cand = pylibs / top
        # Single-file modules (typing_extensions.py, regex.py-ish,
        # certifi as package, ...) and extension modules live as files.
        if cand.is_file() or (pylibs / (top + ".py")).is_file() \
                or (pylibs / (top + ".pyd")).is_file():
            continue
        if cand.is_dir():
            # A dir with no .py/.pyd anywhere is a hollow shell left by
            # an interrupted extraction.
            if not list(cand.glob("*.py")) and not list(cand.rglob("*.pyd")) \
                    and not list(cand.rglob("*.dll")):
                return False
            continue
        return False
    return True


def _repair_wheel(name: str, version: str, pylibs: Path, cache: Path, cb=None):
    """(Re)download and cleanly re-extract one dist, wiping any partial
    extraction first. This is the self-heal path for corrupt installs."""
    for top in _TOPLEVELS.get(name, [name.replace("-", "_")]):
        _wipe_path(pylibs / top)
    norm = name.replace("-", "_")
    for di in pylibs.glob(norm + "-*.dist-info"):
        _wipe_path(di)
    wheel_url = resolve_pypi_wheel(name, version)
    wheel_path = cache / wheel_url.rsplit("/", 1)[-1]
    download_file(wheel_url, wheel_path)
    _extract_wheel(wheel_path, pylibs)
    try:
        wheel_path.unlink()
    except OSError:
        pass
    if cb:
        cb("Библиотека %s восстановлена" % name)


def ensure_runtime(root: Path, cb):
    """cb(frac 0..0.62, message). Downloads+extracts PyTorch and deps."""
    root = Path(root)
    pylibs = pylibs_dir(root)
    cache = root / "runtime" / "cache"
    pylibs.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    torch_whl = cache / "torch-2.0.1+cu118-cp310-win_amd64.whl"

    def torch_progress(done, total):
        if total:
            cb(0.50 * done / total, "Скачивание PyTorch + CUDA: %d / %d МБ" % (done // MB, total // MB))
        else:
            cb(0.05, "Скачивание PyTorch + CUDA…")

    if (pylibs / "torch").is_dir() and (pylibs / "torch" / "__init__.py").exists():
        cb(0.53, "PyTorch уже установлен")
    else:
        download_file(TORCH_URL, torch_whl, torch_progress)
        cb(0.52, "Распаковка PyTorch (это займёт минуту)…")
        _extract_wheel(torch_whl, pylibs)
        try:
            torch_whl.unlink()
        except OSError:
            pass

    n = len(SMALL_DEPS)
    for idx, (name, version) in enumerate(SMALL_DEPS):
        base = 0.54 + 0.07 * idx / max(n, 1)
        cb(base, "Библиотеки ИИ: %s %s (%d/%d)" % (name, version, idx + 1, n))
        # v1.5.5: a package DIR existing is not proof of completeness —
        # interrupted extraction leaves hollow dirs whose missing .py/
        # .pyd files explode later at generation time. Only skip when
        # every top-level of the dist is really on disk; otherwise wipe
        # and cleanly re-extract (self-heal for corrupt installs).
        if _dep_installed(pylibs, name):
            continue
        _repair_wheel(name, version, pylibs, cache)

    # Verify before marking ready: never write .ok for a half-done job.
    missing = [n for n, _v in SMALL_DEPS if not _dep_installed(pylibs, n)]
    if not (pylibs / "torch" / "__init__.py").is_file():
        missing.insert(0, "torch")
    if missing:
        raise RuntimeError(
            "Библиотеки скачались не полностью (не хватает: %s). "
            "Запусти приложение ещё раз — недостающее докачается." % ", ".join(missing[:6]))
    (pylibs / ".ok").write_text("ok", encoding="utf-8")
    cb(0.62, "Библиотеки ИИ готовы")


def ensure_model(root: Path, cb):
    """cb(frac 0.62..1.0, message). Downloads the pre-trained skin model."""
    root = Path(root)
    mdir = model_dir(root)
    mdir.mkdir(parents=True, exist_ok=True)

    sizes = {}
    grand = 0
    for rel in MODEL_FILES:
        ln = _head_length(HF_BASE + rel) or 0
        sizes[rel] = ln
        grand += ln
    if grand == 0:
        grand = 1

    completed = 0
    for rel in MODEL_FILES:
        dest = mdir / rel
        fsize = sizes[rel]

        def make_cb(fname, fsize=fsize, already=completed):
            def _p(done, total):
                cur = already + min(done, fsize) if fsize else already + done
                frac = 0.62 + 0.38 * min(cur / grand, 1.0)
                cb(frac, "Скачивание обученной модели скинов: %s" % fname)
            return _p

        had = dest.exists() and fsize and dest.stat().st_size == fsize
        download_file(HF_BASE + rel, dest, make_cb(rel))
        completed += fsize
        cb(0.62 + 0.38 * min(completed / grand, 1.0),
           "Модель: %s — уже скачан" % rel if had else "Модель: %s — готово" % rel)
    cb(1.0, "Модель готова")
