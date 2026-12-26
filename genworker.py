"""Generation worker. Runs in a subprocess of the main exe (same binary,
invoked with --worker). Imports torch/diffusers from the downloaded runtime
folder (pylibs), so the exe itself stays small.

Stdout protocol (one message per line):
  CHECK_TORCH <ver> / CHECK_CUDA <True|False> / CHECK_DEVICE <name>
  STAGE <code> <free text...>   (human-readable generation phases for the UI log)
  READY
  VAR <i>
  STEP <i> <k> <n>
  VAR_DONE <i>
  DONE
  ERROR <message>
"""
import argparse
import os
import sys
import traceback


def _fix_stdout():
    # v1.5.7 CRITICAL: on Windows the portable Python inherits the
    # console/pipe encoding from the OS locale. With an English-locale
    # Windows that is cp437 ("charmap"), which CANNOT encode e.g. the
    # multiplication sign in "768×768…" — print() then raised
    # UnicodeEncodeError mid-generation and the whole run died with
    # "Ошибка генерации: charmap' codec can't encode character...".
    # Force UTF-8 with errors="replace": the GUI reads the pipe as
    # UTF-8 (see open_worker), and even if some char still fails it is
    # replaced instead of crashing generation. A log line must NEVER
    # be able to kill a generation.
    try:
        if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    try:
        if sys.stderr is not None and hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    try:
        if sys.stdout is None:
            sys.stdout = os.fdopen(1, "w", buffering=1, closefd=False,
                                   encoding="utf-8", errors="replace")
    except Exception:
        pass


def _log(*args):
    try:
        print(*args, flush=True)
    except Exception:
        # Last-resort guard: never let a logging failure kill the run.
        try:
            print(*[str(a).encode("ascii", "replace").decode("ascii")
                    for a in args], flush=True)
        except Exception:
            pass


def worker_main(argv):
    _fix_stdout()
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--pylibs", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--outdir", default="")
    parser.add_argument("--edit-skin", default="")
    parser.add_argument("--edit-mask", default="")
    parser.add_argument("--edit-strength", type=float, default=0.75)
    # Neural finish (v1.4): same SD1.5 model polishes a pixel-assembled skin.
    # --finish-mode overlay: model repaints clothing on --finish-parts faces,
    #   then the second layer is rebuilt from the polished base.
    # --finish-mode merge: model blends seams of donor parts only.
    # --finish-mode style: model redraws donor-marked pixels in the main
    #   skin's style; --finish-union is the classic 64x32 donor-pixel mask.
    parser.add_argument("--finish-mode", default="")
    parser.add_argument("--finish-parts", default="")
    parser.add_argument("--finish-union", default="")
    parser.add_argument("--finish-expand", type=int, default=1)
    parser.add_argument("--finish-shade", type=float, default=0.82)
    args = parser.parse_args(argv)

    # v1.5.3: a frozen-exe worker run means the portable Python was not
    # found next to the exe (old zip layout). Re-exec under the
    # downloaded portable Python when available instead of dying on
    # the first stdlib module the frozen build lacks (pickletools &c.).
    if getattr(sys, "frozen", False) and not os.environ.get("SKINAI_REEXEC"):
        import pathlib

        cands = []
        try:
            exe_dir = pathlib.Path(sys.executable).resolve().parent
            cands.append(exe_dir / "python-embed" / "python.exe")
            if args.pylibs:
                rt = pathlib.Path(args.pylibs).resolve().parent.parent
                cands.append(rt / "python-embed" / "python.exe")
        except Exception:
            pass
        for cand in cands:
            try:
                if cand.is_file():
                    _log("STAGE", "runtime", "Перезапускаюсь под портативным Python: %s" % cand)
                    os.environ["SKINAI_REEXEC"] = "1"
                    os.execv(str(cand), [str(cand), os.path.abspath(__file__)] + list(argv))
            except Exception:
                pass

    try:
        # v1.5.6 CRITICAL: skinlib.py sits NEXT to genworker.py (bundled
        # in the same PyInstaller _MEIPASS folder / app folder). A normal
        # interpreter adds the script's folder to sys.path, but the
        # embeddable portable Python does NOT (isolated mode) — so
        # "from skinlib import ..." died at generation time with
        # "No module named 'skinlib'" even though the file was right
        # next to this script. Always add this script's own folder.
        try:
            _script_dir = os.path.dirname(os.path.abspath(__file__))
            if _script_dir and _script_dir not in sys.path:
                sys.path.insert(0, _script_dir)
        except Exception:
            pass
        # Make the downloaded runtime importable. This must work inside
        # the PyInstaller-frozen exe too (PYTHONPATH is ignored there),
        # so insert --pylibs explicitly and never silently continue
        # without it when torch import fails.
        if args.pylibs:
            pylibs_abs = os.path.abspath(args.pylibs)
            if os.path.isdir(pylibs_abs) and pylibs_abs not in sys.path:
                sys.path.insert(0, pylibs_abs)
            _log("STAGE", "runtime", "Папка библиотек: %s (есть: %s)" % (pylibs_abs, os.path.isdir(pylibs_abs)))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

        import torch

        _log("CHECK_TORCH", torch.__version__)
        cuda_ok = bool(torch.cuda.is_available())
        _log("CHECK_CUDA", cuda_ok)
        if cuda_ok:
            _log("CHECK_DEVICE", torch.cuda.get_device_name(0))
        else:
            _log("CHECK_DEVICE", "CPU")

        _log("STAGE", "runtime", "Библиотеки ИИ загружены (PyTorch %s)" % torch.__version__)
        if args.check:
            # v1.5.4: the startup check must import the FULL generation
            # stack, not just torch. Missing numpy/Pillow/diffusers
            # used to slip through and explode later at generation
            # time ("Ошибка генерации: No module named numpy").
            import numpy as _np_check
            import numpy.core._multiarray_umath as _np_core  # noqa: F401
            from PIL import Image as _PIL_check
            from PIL import _imaging as _PIL_core  # noqa: F401
            from diffusers import (StableDiffusionImg2ImgPipeline,
                                   StableDiffusionPipeline)
            import diffusers.schedulers.scheduling_ddim as _sched  # noqa: F401
            import transformers.models.clip.modeling_clip as _clip  # noqa: F401
            import tokenizers as _tok  # noqa: F401
            import huggingface_hub as _hub  # noqa: F401
            import safetensors.torch as _st  # noqa: F401
            # v1.5.6: skinlib is our own module imported lazily at
            # generation time — check it HERE so a broken bundle is
            # caught at startup, not mid-generation.
            from skinlib import (assemble_neural_merge,  # noqa: F401
                                  assemble_neural_overlay,
                                  assemble_neural_style_merge, composite_edit,
                                  generated_to_skin, skin_to_atlas768)
            _log("CHECK_STACK", "numpy %s Pillow OK diffusers OK skinlib OK" % _np_check.__version__)
            _log("DONE")
            return 0

        from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
        from skinlib import (assemble_neural_merge, assemble_neural_overlay,
                             assemble_neural_style_merge, composite_edit,
                             generated_to_skin, skin_to_atlas768)

        _log("STAGE", "device", "Устройство: %s" % ("CUDA (GPU)" if cuda_ok else "CPU"))
        if cuda_ok:
            device = "cuda"
            dtype = torch.float16
        else:
            device = "cpu"
            dtype = torch.float32

        _log("STAGE", "model_load", "Загружаю обученную модель скинов на %s…" % ("видеокарту" if cuda_ok else "CPU"))
        pipe = StableDiffusionPipeline.from_pretrained(
            args.model,
            torch_dtype=dtype,
            local_files_only=True,
            use_safetensors=True,
            safety_checker=None,
            feature_extractor=None,
        )
        _log("STAGE", "model_to_device", "Переношу модель на %s…" % ("GPU" if cuda_ok else "CPU"))
        pipe.to(device)
        # NOTE: the downloaded UNet has in_channels=4 (a normal SD1.5 UNet),
        # while StableDiffusionInpaintPipeline expects a 9-channel inpainting
        # UNet. So editing reuses THIS pipeline as img2img: the existing skin
        # atlas is the init image, and pixels outside the mask are restored
        # from the original afterwards (see composite_edit). No extra weights.
        img2img_pipe = None
        if args.edit_skin or args.finish_mode:
            _log("STAGE", "model_to_device", "Готовлю режим редактирования готового скина (img2img, та же модель)…")
            img2img_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                args.model,
                torch_dtype=dtype,
                local_files_only=True,
                use_safetensors=True,
                safety_checker=None,
                feature_extractor=None,
            )
            img2img_pipe.to(device)
            try:
                img2img_pipe.enable_attention_slicing()
            except Exception:
                pass
            try:
                img2img_pipe.enable_vae_slicing()
            except Exception:
                pass
            try:
                img2img_pipe.set_progress_bar_config(disable=True)
            except Exception:
                pass
            # The plain txt2img pipe is not needed in edit mode; free its VRAM.
            del pipe
            pipe = None
            if cuda_ok:
                torch.cuda.empty_cache()
        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass
        try:
            pipe.enable_vae_slicing()
        except Exception:
            pass
        try:
            pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass

        os.makedirs(args.outdir, exist_ok=True)
        negative = "blurry, noisy, deformed, low quality, messy, gradient, smooth shading, blurry pixels"

        _log("STAGE", "model_ready", "Модель готова. Устройство: %s" % ("GPU" if cuda_ok else "CPU"))
        _log("READY")

        for i in range(args.count):
            _log("STAGE", "variant_start", "Вариант %d из %d — начинаю" % (i + 1, args.count))
            _log("VAR", i)
            seed_i = int(args.seed) + i
            gen = torch.Generator(device=device).manual_seed(seed_i)

            _log("STAGE", "encode_prompt", "Кодирую описание: %s" % args.prompt[:80])

            def _cb(*cb_args, _i=i):
                step = cb_args[0] if cb_args else 0
                try:
                    k = int(step) + 1
                except Exception:
                    k = 1
                if k > args.steps:
                    k = args.steps
                _log("STEP", _i, k, args.steps)

            if args.edit_skin or args.finish_mode:
                _log("STAGE", "diffusion_start", "Редактирую готовый скин по описанию: %d шагов (вариант %d)" % (args.steps, i + 1))
                from PIL import Image as _PILImage
                orig_skin = _PILImage.open(args.edit_skin).convert("RGBA")
                if orig_skin.size == (64, 32):
                    from skinlib import classic_to_modern as _c2m
                    orig_skin = _c2m(orig_skin)
                mask_img = _PILImage.open(args.edit_mask).convert("L") if args.edit_mask else None
                atlas = skin_to_atlas768(orig_skin)
                whole = mask_img is None or not any(mask_img.getdata())
                _log("STAGE", "encode_prompt", "Готовлю исходный скин%s…" % ("" if whole else " и маску области"))
                result = img2img_pipe(
                    prompt=args.prompt,
                    negative_prompt=negative,
                    image=atlas,
                    strength=float(args.edit_strength),
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance,
                    generator=gen,
                    callback=_cb,
                )
                _log("STAGE", "decode", "Декодирую отредактированную картинку 768×768…")
                raw = result.images[0].convert("RGB")
                _log("STAGE", "extract", "Собираю скин: меняю только выбранную область, остальное оставляю как было…")
                edited_modern = generated_to_skin(raw)
                if args.finish_mode == "overlay":
                    parts = tuple(p for p in args.finish_parts.split(",") if p)
                    _log("STAGE", "extract", "Нейросеть довела одежду, перестраиваю второй слой по обновлённой основе…")
                    skin = assemble_neural_overlay(orig_skin, edited_modern, parts,
                                                   expand=args.finish_expand, shade=args.finish_shade)
                elif args.finish_mode == "merge":
                    parts = tuple(p for p in args.finish_parts.split(",") if p)
                    _log("STAGE", "extract", "Нейросеть сгладила стыки частей, возвращаю доноров как есть вне швов…")
                    skin = assemble_neural_merge(orig_skin, edited_modern, parts)
                elif args.finish_mode == "style":
                    import numpy as _np
                    union_img = _PILImage.open(args.finish_union).convert("L") if args.finish_union else mask_img
                    union = _np.asarray(union_img) > 127
                    _log("STAGE", "extract", "Нейросеть подогнала донорские пиксели под основной стиль, собираю единый скин…")
                    skin = assemble_neural_style_merge(orig_skin, edited_modern, union,
                                                       expand=args.finish_expand, shade=args.finish_shade)
                elif whole:
                    skin = edited_modern
                else:
                    skin = composite_edit(orig_skin, edited_modern, mask_img)
            else:
                _log("STAGE", "diffusion_start", "Диффузия: %d шагов (вариант %d)" % (args.steps, i + 1))
                result = pipe(
                    prompt=args.prompt,
                    negative_prompt=negative,
                    height=768,
                    width=768,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance,
                    generator=gen,
                    callback=_cb,
                )
                _log("STAGE", "decode", "Декодирую картинку 768×768…")
                raw = result.images[0].convert("RGB")
                _log("STAGE", "extract", "Вырезаю скин 64×64 и конвертирую в современный формат…")
                skin = generated_to_skin(raw)

            raw_path = os.path.join(args.outdir, "gen_%d.png" % i)
            skin_path = os.path.join(args.outdir, "skin_%d.png" % i)
            _log("STAGE", "save", "Сохраняю вариант %d…" % (i + 1))
            raw.save(raw_path)
            skin.save(skin_path)
            _log("STAGE", "variant_done", "Вариант %d готов" % (i + 1))
            _log("VAR_DONE", i)
            if device == "cuda":
                torch.cuda.empty_cache()

        _log("STAGE", "all_done", "Все варианты готовы")
        _log("DONE")
        return 0
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        _log("ERROR", str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(worker_main(sys.argv[1:]))
