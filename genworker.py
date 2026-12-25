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
    try:
        if sys.stdout is None:
            sys.stdout = os.fdopen(1, "w", buffering=1, closefd=False)
    except Exception:
        pass


def _log(*args):
    print(*args, flush=True)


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
    args = parser.parse_args(argv)

    try:
        if args.pylibs and os.path.isdir(args.pylibs):
            sys.path.insert(0, args.pylibs)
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
            _log("DONE")
            return 0

        from diffusers import StableDiffusionPipeline
        from skinlib import generated_to_skin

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
