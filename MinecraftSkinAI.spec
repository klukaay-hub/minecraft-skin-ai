# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec: one-file Windows exe.
# Torch/diffusers are NOT bundled (downloaded on first run into ./runtime),
# which keeps the exe ~300-400 MB instead of ~7 GB.
import os

APP_DIR = os.path.dirname(os.path.abspath(SPEC))
MAIN_PY = os.path.join(APP_DIR, "main.py")

datas = []
for mod in ("skinlib.py", "genworker.py", "downloader.py", "minecraft_api.py"):
    p = os.path.join(APP_DIR, mod)
    if os.path.exists(p):
        datas.append((p, "."))
# v1.5.3: bundle the portable CPython next to the exe (when CI fetched
# it) so the worker runs under a real interpreter with full stdlib.
# The downloader also fetches it into <data>/runtime/python-embed, so
# this is a bonus, not a requirement.
_embed = os.path.join(APP_DIR, "python-embed")
if os.path.isdir(_embed):
    for _f in os.listdir(_embed):
        _p = os.path.join(_embed, _f)
        if os.path.isfile(_p):
            datas.append((_p, "python-embed"))

a = Analysis(
    [MAIN_PY],
    pathex=[APP_DIR],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "skinlib",
        "genworker",
        "downloader",
        "minecraft_api",
        "PIL",
        "PIL.Image",
        "PIL.ImageTk",
        "numpy",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "diffusers", "transformers", "accelerate", "tkinter.test"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="MinecraftSkinAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,  # worker mode needs stdout; GUI runs fine with a console stub
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(APP_DIR, "icon.ico") if os.path.exists(os.path.join(APP_DIR, "icon.ico")) else None,
)
