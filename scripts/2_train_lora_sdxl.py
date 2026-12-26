# -*- coding: utf-8 -*-
"""
2_train_lora_sdxl.py — Entrenamiento LoRA para SDXL (Base, Pony, Illustrious, NoobAI o un checkpoint propio)
LoRA training for SDXL (Base, Pony, Illustrious, NoobAI or your own checkpoint)

El modelo es el que eligió el Pre-Cache (cached_data_sdxl_<proyecto>/_model.json): los textos se
codificaron con sus text encoders, así que la UNet tiene que ser la del mismo checkpoint.

Lee configuración desde train_settings_sdxl.json si existe.
Reads configuration from train_settings_sdxl.json if present.
"""
import os
import gc
import math
import time
import random
import json
import signal
import sys
from collections import defaultdict

# Buckets de tamaños distintos: sin esto la caché de CUDA se fragmenta y reserva bastante más de lo que se usa.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from bitsandbytes.nn import Linear4bit, Params4bit
from diffusers import AutoencoderKL, DDPMScheduler, EulerDiscreteScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import save_file, load
import cache_names
from i18n import t
import settings_limits
from project_layout import resolve_cache_dir, resolve_model_dir, resolve_output_dir
import lora_options
import training_metrics
import preview_prompts
import xy_grid
import output_preservation
import subject_masks
import dataset_sampler
import preview_progress

# La GUI busca "<Paso> N/Total" en la consola para saber por qué paso va.
STEP_WORD = t("Step")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

MODELS_DIR = str(resolve_model_dir("SDXL-Models", "SDXL-Models"))

DEFAULTS = {
    "cache_dir": "./Cache_Data/cached_data_sdxl",
    "output_dir": "./Outputs/sdxl_lora_output",
    "total_steps": 1500,
    "batch_size": 1,
    "grad_accum_steps": 4,
    "lr": 1e-4,
    "min_lr_ratio": 0.1,
    "warmup_steps": 100,
    "lr_scheduler": "cosine",
    "lr_cycles": 3,
    "lora_rank": 16,
    "lora_alpha": 16,
    "use_rslora": False,
    "use_loraplus": False,
    "loraplus_ratio": 16.0,
    "use_lokr": False,
    "lokr_factor": 16,
    "use_dora": False,
    "dora_normfix": True,
    "compute_precision": "auto",
    "lora_targets": "blocks",
    "precision": "bf16",
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "min_snr_gamma": 5.0,
    "save_every": 100,
    "seed": 42,
    "preview_seed": -1,
    "preview_every": 0,
    "preview_steps": 28,
    "preview_cfg": 0,
    "preview_size": 0,
    "preview_width": 0,
    "preview_height": 0,
    "preview_caption_mode": "first",
    "preview_custom_prompt": "",
    "project_name": "",
    "trigger_word": "",
}

CONFIG_PATH = os.environ.get("LORALAB_TRAIN_CONFIG") or "settings/train_settings_sdxl.json"

if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
        cfg = settings_limits.check(cfg)
    print("[OK] " + t("Configuration loaded from {path}", path=CONFIG_PATH))
else:
    cfg = {}
    print("[!] " + t("{path} not found, using default values.", path=CONFIG_PATH))

TOTAL_STEPS       = cfg.get("total_steps",       DEFAULTS["total_steps"])
BATCH_SIZE        = cfg.get("batch_size",        DEFAULTS["batch_size"])
GRAD_ACCUM_STEPS  = cfg.get("grad_accum_steps",  DEFAULTS["grad_accum_steps"])
LR                = cfg.get("lr",                DEFAULTS["lr"])
MIN_LR_RATIO      = cfg.get("min_lr_ratio",      DEFAULTS["min_lr_ratio"])
WARMUP_STEPS      = cfg.get("warmup_steps",      DEFAULTS["warmup_steps"])
LR_SCHEDULER      = cfg.get("lr_scheduler",      DEFAULTS["lr_scheduler"])
LR_CYCLES         = cfg.get("lr_cycles",         DEFAULTS["lr_cycles"])
LORA_RANK         = cfg.get("lora_rank",         DEFAULTS["lora_rank"])
LORA_ALPHA        = cfg.get("lora_alpha",        DEFAULTS["lora_alpha"])
LORA_TARGETS      = "all" if cfg.get("lora_targets", DEFAULTS["lora_targets"]) == "all" else "blocks"
# NF4: las capas lineales de los bloques transformer en 4 bits al cargar (para GPUs de portátil de 4-6 GB).
PRECISION         = "nf4" if cfg.get("precision", DEFAULTS["precision"]) == "nf4" else "bf16"
# rsLoRA escala el LoRA por alpha/√rank en vez de alpha/rank; LoRA+ da a lora_B un LR ratio veces mayor.
# Las dos cambian cómo aprende, no el formato: el LoRA exportado es estándar (ver export_alpha).
# LoKr (LyCORIS) sustituye a LoRA: cada capa aprende w1 ⊗ (w2_a·w2_b); con él no se usan las otras dos.
USE_RSLORA        = bool(cfg.get("use_rslora",   DEFAULTS["use_rslora"]))
USE_LORAPLUS      = bool(cfg.get("use_loraplus", DEFAULTS["use_loraplus"]))
LORAPLUS_RATIO    = float(cfg.get("loraplus_ratio", DEFAULTS["loraplus_ratio"]))
USE_LOKR          = False  # LoKr no está disponible en este entrenador
LOKR_FACTOR       = DEFAULTS["lokr_factor"]
# DoRA (Liu et al., 2024): cada fila de salida aprende su magnitud aparte de la dirección (la de B·A).
# Es una variante de LoRA (PEFT, use_dora): convive con rsLoRA y LoRA+, no con LoKr. Cada paso descomprime
# el peso NF4 de cada capa para su norma, así que es más lento y pide algo más de VRAM.
USE_DORA          = bool(cfg.get("use_dora",     DEFAULTS["use_dora"]))
# DoRA NormFix: la exportación usa la norma por fila del peso original (en NF4 se toma al cuantizar,
# de los pesos originales) en vez de la del NF4, que es la que divide ComfyUI. Sin esto el LoRA pierde el parecido
# en ComfyUI aunque las previews salgan bien. Solo cambia la exportación.
DORA_NORMFIX      = bool(cfg.get("dora_normfix", DEFAULTS["dora_normfix"]))
# Precisión de cálculo (Compute: Auto / BF16 / FP16), aparte de "precision" (modelo en NF4 o BF16):
# ver lora_options.resolve_precision. FP16_OK: las activaciones caben en FP16 (medido).
FP16_OK           = True
COMPUTE_CFG       = str(cfg.get("compute_precision", DEFAULTS["compute_precision"]) or "auto").lower()
COMPUTE_PRECISION = lora_options.resolve_precision(COMPUTE_CFG, FP16_OK)
COMPUTE_DTYPE, ADAPTER_DTYPE = lora_options.precision_dtypes(COMPUTE_PRECISION)
if USE_LOKR:
    USE_RSLORA = USE_LORAPLUS = USE_DORA = False
WEIGHT_DECAY      = cfg.get("weight_decay",      DEFAULTS["weight_decay"])
# Optimizador (AdamW, AdamW 8-bit, Prodigy, Adafactor). Con Prodigy el LR base es 1.0.
OPTIMIZER         = lora_options.optimizer_kind(cfg.get("optimizer"), "adamw")
LR                = lora_options.optimizer_lr(OPTIMIZER, LR)
MAX_GRAD_NORM     = cfg.get("max_grad_norm",     DEFAULTS["max_grad_norm"])
MIN_SNR_GAMMA     = cfg.get("min_snr_gamma",     DEFAULTS["min_snr_gamma"])
SAVE_EVERY        = cfg.get("save_every",        DEFAULTS["save_every"])
SEED              = cfg.get("seed",              DEFAULTS["seed"])
PREVIEW_SEED      = int(cfg.get("preview_seed") if cfg.get("preview_seed") is not None else DEFAULTS["preview_seed"])
PREVIEW_EVERY     = int(cfg.get("preview_every", DEFAULTS["preview_every"]) or 0)   # null (campo vacío) = 0, sin previews
PREVIEW_STEPS     = cfg.get("preview_steps",     DEFAULTS["preview_steps"])
# 0 = el CFG recomendado para el modelo del preset.
PREVIEW_CFG       = cfg.get("preview_cfg",       DEFAULTS["preview_cfg"])
# Lado de la preview en píxeles (área size², proporción de la muestra); 0 = tamaño de entrenamiento.
PREVIEW_SIZE      = cfg.get("preview_size",      DEFAULTS["preview_size"])
PREVIEW_WIDTH     = int(cfg.get("preview_width",  DEFAULTS["preview_width"]))
PREVIEW_HEIGHT    = int(cfg.get("preview_height", DEFAULTS["preview_height"]))
PREVIEW_CAPTION_MODE  = cfg.get("preview_caption_mode",  DEFAULTS["preview_caption_mode"])
PREVIEW_CUSTOM_PROMPT = cfg.get("preview_custom_prompt", DEFAULTS["preview_custom_prompt"]).strip()
PREVIEW_PROMPTS = preview_prompts.settings(cfg)   # Custom Prompts (hasta 4), cambian en caliente
PREVIEW_NOW = {"index": 0, "prompt": ""}          # preview en curso: nº dentro de la ronda y su prompt

TRIGGER_WORD      = cfg.get("trigger_word", "")
PROJECT_NAME      = cfg.get("project_name", "").strip()

CACHE_DIR = str(resolve_cache_dir(f"./cached_data_sdxl_{PROJECT_NAME}" if PROJECT_NAME else cfg.get("cache_dir"), DEFAULTS["cache_dir"]))
OUTPUT_DIR = str(resolve_output_dir(f"./sdxl_lora_output_{PROJECT_NAME}" if PROJECT_NAME else cfg.get("output_dir"), DEFAULTS["output_dir"]))

MODEL_FILE = os.path.join(CACHE_DIR, "_model.json")
MODEL = json.load(open(MODEL_FILE, encoding="utf-8")) if os.path.exists(MODEL_FILE) else None

print(f"  {t('Model'):<22}: {MODEL['name'] if MODEL else t('(run Pre-Cache first)')}")
print(f"  {t('Project Name'):<22}: {PROJECT_NAME if PROJECT_NAME else t('(Default)')}")
print(f"  {t('Trigger Word'):<22}: {TRIGGER_WORD}")
print(f"  {t('Cache Dir'):<22}: {CACHE_DIR}")
print(f"  {t('Output Dir'):<22}: {OUTPUT_DIR}")
print(f"  {t('Total Steps'):<22}: {TOTAL_STEPS}")
print(f"  {t('Learning Rate'):<22}: {LR}")
print(f"  {t('LR Scheduler'):<22}: {lora_options.lr_scheduler_label(LR_SCHEDULER, WARMUP_STEPS, LR_CYCLES)}")
print(f"  {'LoRA Rank/Alpha':<22}: {LORA_RANK}/{LORA_ALPHA}")
print(f"  {'rsLoRA / LoRA+':<22}: {'on' if USE_RSLORA else 'off'} / {f'x{LORAPLUS_RATIO:g}' if USE_LORAPLUS else 'off'}")
print(f"  {'DoRA':<22}: {('on, NormFix' if DORA_NORMFIX else 'on') if USE_DORA else 'off'}")
print(f"  {'Compute':<22}: {COMPUTE_PRECISION.upper()}{' (auto)' if COMPUTE_CFG not in ('bf16', 'fp16') else ''}")
print(f"  {'LoKr':<22}: {f'factor {LOKR_FACTOR}' if USE_LOKR else 'off'}")
print(f"  {t('LoRA Targets'):<22}: {LORA_TARGETS}")
print(f"  {t('Precision'):<22}: {PRECISION.upper()}")
print(f"  {'Batch / Grad Accum':<22}: {BATCH_SIZE}/{GRAD_ACCUM_STEPS}")
print(f"  {'Min-SNR gamma':<22}: {MIN_SNR_GAMMA}")
print(f"  {t('Preview'):<22}: {t('Mode')}={PREVIEW_CAPTION_MODE} | Prompt='{PREVIEW_CUSTOM_PROMPT}'")
print(f"  {t('Preview Every'):<22}: {PREVIEW_EVERY} | {t('Preview Steps')} {PREVIEW_STEPS} | CFG {PREVIEW_CFG or t('model')} | {t('Preview Size')} {PREVIEW_SIZE or t('Training')}")
print(f"  {t('Seed'):<22}: {SEED} ({t('random') if SEED <= 0 else t('fixed')})")
print(f"  {t('Preview Seed'):<22}: {PREVIEW_SEED if PREVIEW_SEED > 0 else t('(uses seed)')}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
RESUME_DIR = os.path.join(OUTPUT_DIR, "resume_checkpoint")
OPT_FILE   = os.path.join(OUTPUT_DIR, "optimizer.pt")
STEP_FILE  = os.path.join(OUTPUT_DIR, "current_step.txt")

if SEED > 0:
    torch.manual_seed(SEED)
    random.seed(SEED)

# El ruido de SDXL: DDPM de 1000 pasos con betas "scaled_linear"; la UNet predice el ruido.
SCHEDULER_CONFIG = dict(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000)


# Tiempo medio de una ronda de previews, para que el ETA las cuente (issue 107).
PREVIEW_TIMER = preview_progress.Timer()


def free_vram():
    gc.collect()
    torch.cuda.empty_cache()


def time_ids(orig, crop, target, device):
    # Condiciones de tamaño de SDXL: (alto, ancho) original, esquina del recorte, (alto, ancho) final.
    return torch.tensor([list(orig) + list(crop) + list(target)], device=device, dtype=COMPUTE_DTYPE)


def pad_text(embs, pad_emb):
    """Los textos de un batch se igualan en longitud con bloques vacíos ("" codificado)."""
    n = max(e.shape[0] for e in embs)
    out = []
    for e in embs:
        while e.shape[0] < n:
            e = torch.cat([e, pad_emb[:min(77, n - e.shape[0])]])
        out.append(e)
    return torch.stack(out)


def build_lora_metadata(step):
    """
    Cabecera del .safetensors: no cambia ningún peso. Claves legibles más la convención
    ss_* de kohya-ss, que es lo que leen CivitAI y los gestores de LoRAs para rellenar la
    ficha. CivitAI saca las palabras de activación de ss_tag_frequency ({carpeta: {tag: veces}}).
    """
    meta = {
        "format": "pt",
        "trained_with": "AcademiaSD LoRAlab SDXL",
        "ss_sd_model_name": MODEL["name"],
        "ss_base_model_version": "sdxl_base_v1-0",
        "ss_network_module": "lycoris.kohya" if USE_LOKR else "networks.lora",
        "ss_network_dim": LORA_RANK,
        "ss_network_alpha": export_alpha(),
        "lora_targets": LORA_TARGETS,
        "ss_learning_rate": LR,
        "ss_lr_scheduler": LR_SCHEDULER,
        "ss_lr_warmup_steps": WARMUP_STEPS,
        "ss_max_train_steps": TOTAL_STEPS,
        "ss_steps": step,
        "ss_batch_size_per_device": BATCH_SIZE,
        "ss_gradient_accumulation_steps": GRAD_ACCUM_STEPS,
        "ss_min_snr_gamma": MIN_SNR_GAMMA,
        "ss_seed": SEED,
        "ss_mixed_precision": COMPUTE_PRECISION,
        "precision": PRECISION,
    }

    # La GUI lee estas claves al exportar o descargar para poner el sufijo _rs / _plus / _lokr al nombre.
    if USE_RSLORA:
        meta["rslora"] = "true"
        meta["rslora_train_alpha"] = LORA_ALPHA
    if USE_LORAPLUS:
        meta["loraplus_ratio"] = LORAPLUS_RATIO
    if USE_DORA:
        meta["dora"] = "true"
    if USE_RSLORA or USE_LORAPLUS or USE_DORA:
        args = {"rslora": USE_RSLORA, "loraplus_lr_ratio": LORAPLUS_RATIO if USE_LORAPLUS else None}
        if USE_DORA:
            args["dora_wd"] = True          # convención de kohya / LyCORIS
        meta["ss_network_args"] = json.dumps(args)
    if USE_LOKR:
        meta["lokr_factor"] = LOKR_FACTOR
        meta["ss_network_args"] = json.dumps({"algo": "lokr", "factor": LOKR_FACTOR})

    trigger = TRIGGER_WORD.strip()
    if trigger:
        meta["trigger_word"] = trigger
        meta["ss_tag_frequency"] = json.dumps({"dataset": {trigger: 1}})
    if PROJECT_NAME:
        meta["project_name"] = PROJECT_NAME
    meta["ss_output_name"] = PROJECT_NAME or trigger or "sdxl_lora"

    pc_json = os.path.join(CACHE_DIR, f"pre_cache_settings_{PROJECT_NAME}.json")
    if os.path.exists(pc_json):
        with open(pc_json, "r", encoding="utf-8") as f:
            area = json.load(f).get("target_area")
        if area:
            side = int(round(float(area) ** 0.5))
            meta["ss_resolution"] = f"({side},{side})"

    return {k: str(v) for k, v in meta.items()}


def export_alpha():
    return lora_options.export_alpha(LORA_ALPHA, LORA_RANK, USE_RSLORA)


def _export_lora(model, path, step):
    """
    Formato kohya (lora_unet_<capa>.lora_down / lora_up / alpha), el estándar de SDXL: lo cargan
    ComfyUI, Forge, A1111 y CivitAI. Las capas van con sus nombres de diffusers con "_".
    """
    clean = {}
    for k, v in get_peft_model_state_dict(model).items():
        if "lora_magnitude_vector" in k:
            continue                        # DoRA: va como dora_scale, abajo
        name, part = k.replace("base_model.model.", "").rsplit(".lora_", 1)
        key = "lora_unet_" + name.replace(".", "_")
        clean[f"{key}.lora_{'down' if part.startswith('A') else 'up'}.weight"] = v.to(torch.bfloat16).cpu().contiguous()
        clean[f"{key}.alpha"] = torch.tensor(float(export_alpha()))
    # DoRA: lora_unet_<capa>.dora_scale, con la norma del peso original de las capas NF4.
    clean.update(lora_options.dora_export(model, lambda name: "lora_unet_" + name.replace(".", "_"),
                                          base_norms=DORA_BASE_NORMS if DORA_NORMFIX else None))
    save_file(clean, path, metadata=build_lora_metadata(step))


class VaeHolder:
    vae = None
    @classmethod
    def get(cls):
        if cls.vae is None:
            cls.vae = AutoencoderKL.from_single_file(MODEL["checkpoint"], torch_dtype=(torch.bfloat16 if COMPUTE_PRECISION == "bf16" else torch.float32))
        return cls.vae


def run_preview(model, sample, neg, pad_emb, size, step):
    """Euler (el sampler de serie de SDXL) con CFG y el negativo del preset."""
    H, W = size
    was_training = model.training
    model.eval()

    actual_seed = PREVIEW_SEED if PREVIEW_SEED > 0 else (SEED if SEED > 0 else random.randint(1, 2147483647))
    cfg_scale = PREVIEW_CFG or MODEL["cfg"]
    print("  ↳ " + t("Preview seed used: {seed}", seed=actual_seed) + f" | CFG {cfg_scale}")

    try:
        with torch.no_grad():
            sched = EulerDiscreteScheduler(**SCHEDULER_CONFIG, timestep_spacing="leading", steps_offset=1)
            sched.set_timesteps(PREVIEW_STEPS, device="cuda")
            g = torch.Generator(device="cuda").manual_seed(actual_seed)
            latents = torch.randn((1, 4, H, W), generator=g, device="cuda") * sched.init_noise_sigma
            emb = pad_text([neg["emb"], sample["emb"]], pad_emb).to("cuda", COMPUTE_DTYPE)
            pooled = torch.stack([neg["pooled"], sample["pooled"]]).to("cuda", COMPUTE_DTYPE)
            ids = time_ids((H * 8, W * 8), (0, 0), (H * 8, W * 8), "cuda").repeat(2, 1)
            for ts in preview_progress.track(sched.timesteps):
                x = sched.scale_model_input(torch.cat([latents] * 2), ts).to(COMPUTE_DTYPE)
                out = model(x, ts, encoder_hidden_states=emb, added_cond_kwargs={"text_embeds": pooled, "time_ids": ids},
                            return_dict=False)[0].float()
                uncond, cond = out.chunk(2)
                latents = sched.step(uncond + cfg_scale * (cond - uncond), ts, latents, return_dict=False)[0]

            vae = VaeHolder.get().to("cuda")
            z = (latents / vae.config.scaling_factor).to(vae.dtype)
            try:
                img = vae.decode(z, return_dict=False)[0]
            except torch.OutOfMemoryError:
                print("  ↳ " + t("Low VRAM: tiled VAE decode for previews"))
                torch.cuda.empty_cache()
                vae.enable_tiling()
                img = vae.decode(z, return_dict=False)[0]
            img = ((img.float() / 2 + 0.5).clamp(0, 1)[0].cpu().permute(1, 2, 0).numpy() * 255).astype("uint8")
            vae.to("cpu")

        from PIL import Image
        out = os.path.join(OUTPUT_DIR, preview_prompts.preview_name(step, PREVIEW_NOW["index"]))
        preview_prompts.save_png(img, out, PREVIEW_NOW["prompt"])
        print("  ↳ " + t("Preview saved to: {path}", path=out))
    finally:
        if was_training:
            model.train()
        free_vram()


def check_custom_prompt(custom):
    """
    El trainer no tiene text encoder (es la razón de ser del pre-cache): los prompts propios los
    codifica el Pre-Cache, o el servidor en CPU al guardarlos con el entrenamiento en marcha.
    Aquí solo se dice cuáles hay y si alguno aún no está codificado.
    """
    if not preview_prompts.prompts(PREVIEW_PROMPTS):
        return
    print("\n[PREVIEW] " + t("Custom prompts:"))
    for line in preview_prompts.describe(PREVIEW_PROMPTS, CACHE_DIR, TRIGGER_WORD):
        print(line)
    if custom.missing(PREVIEW_PROMPTS):
        print("[PREVIEW] " + t("Prompts marked ... are not encoded yet: they are encoded on CPU when you Save JSON "
                              "(or by Pre-Cache). Until then previews use the ones that are ready, or the dataset captions."))


_live_mtime = None


def reload_live_settings():
    """
    Ajustes en caliente: si train_settings_sdxl.json ha cambiado (la GUI lo reescribe con Save JSON
    aunque el entrenamiento esté en marcha), aplica la lista de abajo en el paso siguiente. Rank,
    alpha, batch, resolución y carpetas se fijan al arrancar y siguen necesitando Stop -> Resume.
    """
    global _live_mtime, TOTAL_STEPS, SAVE_EVERY, LR, MAX_GRAD_NORM
    global PREVIEW_EVERY, PREVIEW_STEPS, PREVIEW_CFG, PREVIEW_SIZE, PREVIEW_WIDTH, PREVIEW_HEIGHT, PREVIEW_CAPTION_MODE, PREVIEW_CUSTOM_PROMPT, PREVIEW_SEED

    try:
        mtime = os.path.getmtime(CONFIG_PATH)
    except OSError:
        return []
    if _live_mtime is None or mtime == _live_mtime:
        _live_mtime = _live_mtime or mtime
        return []

    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return []
    _live_mtime = mtime

    changes = []

    def fresh(key, cast, current):
        if key not in raw:
            return current
        try:
            value = cast(raw[key])
        except (TypeError, ValueError):
            return current
        if value != current:
            changes.append(f"{key}: {current} -> {value}")
        return value

    TOTAL_STEPS           = fresh("total_steps",           int,   TOTAL_STEPS)
    SAVE_EVERY            = fresh("save_every",            int,   SAVE_EVERY)
    LR                    = fresh("lr",                    lambda v: lora_options.optimizer_lr(OPTIMIZER, float(v)), LR)
    MAX_GRAD_NORM         = fresh("max_grad_norm",         float, MAX_GRAD_NORM)
    PREVIEW_EVERY         = fresh("preview_every",         int,   PREVIEW_EVERY)
    PREVIEW_STEPS         = fresh("preview_steps",         int,   PREVIEW_STEPS)
    PREVIEW_CFG           = fresh("preview_cfg",           float, PREVIEW_CFG)
    PREVIEW_SIZE          = fresh("preview_size",          int,   PREVIEW_SIZE)
    PREVIEW_WIDTH         = fresh("preview_width",         int,   PREVIEW_WIDTH)
    PREVIEW_HEIGHT        = fresh("preview_height",        int,   PREVIEW_HEIGHT)
    PREVIEW_CAPTION_MODE  = fresh("preview_caption_mode",  str,   PREVIEW_CAPTION_MODE)
    PREVIEW_CUSTOM_PROMPT = fresh("preview_custom_prompt", lambda v: str(v).strip(), PREVIEW_CUSTOM_PROMPT)
    PREVIEW_SEED          = fresh("preview_seed",          int,   PREVIEW_SEED)
    preview_prompts.live_update(PREVIEW_PROMPTS, raw, changes)
    return changes


def load_unet():
    """
    UNet del checkpoint en BF16. Con NF4, las capas lineales de los bloques transformer (atención, MLP y
    proyecciones, ~70 % de los pesos) pasan a 4 bits antes de ir a la GPU, así nunca ocupa los 5 GB en
    BF16. Las convoluciones no tienen versión NF4 y se quedan en BF16.

    Leer el checkpoint de un solo archivo carga en RAM el archivo entero y la UNet convertida (~10 GB).
    La primera vez se guarda la UNet ya convertida en Models/SDXL-Models/unet_cache/ (~5 GB en disco); desde
    entonces se carga por mmap y apenas ocupa RAM.
    """
    ckpt = MODEL["checkpoint"]
    stem = os.path.splitext(os.path.basename(ckpt))[0]
    cached = os.path.join(MODELS_DIR, "unet_cache", f"{stem}_{os.path.getsize(ckpt)}")
    if not os.path.isfile(os.path.join(cached, "config.json")):
        print("  " + t("Converting the UNet once (Models/SDXL-Models/unet_cache)..."))
        unet = UNet2DConditionModel.from_single_file(ckpt, torch_dtype=torch.bfloat16)
        unet.save_pretrained(cached)
        del unet
        gc.collect()
    unet = UNet2DConditionModel.from_pretrained(cached, torch_dtype=torch.bfloat16)
    unet.requires_grad_(False)
    if PRECISION == "nf4":
        quantized = 0
        for name, module in list(unet.named_modules()):
            if isinstance(module, torch.nn.Linear) and ".attentions." in name:
                # Siempre: un checkpoint reanudado puede activar DoRA después de cargar el UNet.
                DORA_BASE_NORMS[name] = module.weight.data.float().norm(dim=1).cpu()
                layer = Linear4bit(module.in_features, module.out_features, bias=module.bias is not None,
                                   quant_type="nf4", compute_dtype=COMPUTE_DTYPE)
                # bitsandbytes cuantiza al mover a la GPU.
                layer.weight = Params4bit(module.weight.data,requires_grad=False, quant_type="nf4")
                if module.bias is not None:
                    layer.bias = torch.nn.Parameter(module.bias.data, requires_grad=False)
                parent, _, child = name.rpartition(".")
                setattr(unet.get_submodule(parent), child, layer)
                quantized += 1
        print("[OK] " + t("NF4 layers: {n} (transformer blocks)", n=quantized))
    return lora_options.to_compute_dtype(unet, COMPUTE_DTYPE).to("cuda")


# DoRA: norma por fila de los pesos originales de las capas que se pasan a NF4 (ver lora_options.dora_scales).
DORA_BASE_NORMS = {}


def lora_target_names(unet):
    """
    "blocks": atención, MLP y proyecciones de los bloques transformer (lo que entrena kohya por
    defecto). "all": además las convoluciones de los bloques resnet (LoCon), para estilos.
    """
    linear = ("to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2", "proj_in", "proj_out")
    names = []
    for name, m in unet.named_modules():
        if ".attentions." in name and name.endswith(linear) and isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)):
            names.append(name)
        elif LORA_TARGETS == "all" and ".resnets." in name and name.endswith(("conv1", "conv2")) and isinstance(m, torch.nn.Conv2d):
            names.append(name)
    return names


def train_sdxl():
    global LORA_RANK, LORA_ALPHA, USE_RSLORA, USE_LORAPLUS, LORAPLUS_RATIO, USE_LOKR, LOKR_FACTOR, USE_DORA
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    if MODEL is None or not any(f.endswith("_latent.pt") for f in os.listdir(CACHE_DIR)):
        print("\n[!] ERROR: " + t("Cache directory '{path}' is empty or does not exist.", path=CACHE_DIR))
        print("[!] " + t("Please run Pre-Cache first!"))
        sys.exit(2)
    if not os.path.isfile(MODEL["checkpoint"]):
        print("[!] " + t("Checkpoint not found: {path}. Run Pre-Cache.", path=MODEL['checkpoint']))
        sys.exit(2)

    # Masked loss: máscara del sujeto de cada imagen (BiRefNet), también antes de cargar el modelo.
    subject = subject_masks.Subject(cfg, CACHE_DIR, OUTPUT_DIR, latent_hw=lambda n: tuple(
        torch.load(f"{CACHE_DIR}/{n}_latent.pt", weights_only=True)["lat"].shape[-2:]))
    # Output preservation: los prompts de clase se codifican antes de cargar la UNet (VRAM libre).
    pres = output_preservation.Preservation(cfg, CACHE_DIR, OUTPUT_DIR, TRIGGER_WORD, os.path.join(os.path.dirname(os.path.abspath(__file__)), "1_pre_cache_sdxl.py"))

    print(t("Loading {name}...", name=f"SDXL UNet ({PRECISION.upper()}): {MODEL['name']}"))
    t0 = time.time()
    unet = load_unet()
    free_vram()
    print(t("UNet loaded in {s:.1f}s.", s=time.time() - t0) + f" VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    unet.enable_gradient_checkpointing()
    noise_scheduler = DDPMScheduler(**SCHEDULER_CONFIG)
    alphas_cumprod = noise_scheduler.alphas_cumprod.to("cuda")

    target_modules = lora_target_names(unet)
    print(t("Target LoRA layers: {n} ({kind})", n=len(target_modules), kind=LORA_TARGETS))

    # El checkpoint dice además si era LoRA o LoKr: se sigue con el mismo método.
    lora_weights = os.path.join(RESUME_DIR, "adapter_model.safetensors")
    lokr_weights = os.path.join(RESUME_DIR, lora_options.LOKR_WEIGHTS)
    if os.path.exists(STEP_FILE) and (os.path.exists(lora_weights) or os.path.exists(lokr_weights)):
        saved_lokr = not os.path.exists(lora_weights)
        if saved_lokr != USE_LOKR:
            print("\n[!] " + t("Resuming with the checkpoint's method: {m} (settings ask for {m2}; it applies to new trainings).",
                              m="LoKr" if saved_lokr else "LoRA", m2="LoKr" if USE_LOKR else "LoRA"))
        USE_LOKR = saved_lokr
    resume_weights = lokr_weights if USE_LOKR else lora_weights
    if os.path.exists(STEP_FILE) and os.path.exists(resume_weights) and USE_LOKR:
        with safe_open(resume_weights, framework="pt", device="cpu") as f:
            saved_targets = sorted({k.rsplit(".", 1)[0] for k in f.keys()})
        with open(os.path.join(RESUME_DIR, lora_options.LOKR_CONFIG), "r", encoding="utf-8") as f:
            saved_cfg = json.load(f)
        saved = (len(saved_targets), saved_cfg["r"], saved_cfg["lora_alpha"])
        if saved != (len(target_modules), LORA_RANK, LORA_ALPHA) or saved_cfg["lokr_factor"] != LOKR_FACTOR:
            print("\n[!] " + t("Resuming with the checkpoint's LoKr: {n} layers, rank {r}, alpha {a}, factor {f} "
                              "(settings ask for {n2} layers, rank {r2}, alpha {a2}, factor {f2}; they apply to new trainings).",
                              n=saved[0], r=saved[1], a=saved[2], f=saved_cfg["lokr_factor"],
                              n2=len(target_modules), r2=LORA_RANK, a2=LORA_ALPHA, f2=LOKR_FACTOR))
        target_modules, LORA_RANK, LORA_ALPHA = saved_targets, saved[1], saved[2]
        LOKR_FACTOR = saved_cfg["lokr_factor"]
    elif os.path.exists(STEP_FILE) and os.path.exists(resume_weights):
        with safe_open(resume_weights, framework="pt", device="cpu") as f:
            saved_targets = sorted({k.split(".lora_")[0].replace("base_model.model.", "", 1) for k in f.keys()})
        with open(os.path.join(RESUME_DIR, "adapter_config.json"), "r", encoding="utf-8") as f:
            saved_cfg = json.load(f)
        saved = (len(saved_targets), saved_cfg["r"], saved_cfg["lora_alpha"])
        if saved != (len(target_modules), LORA_RANK, LORA_ALPHA):
            print("\n[!] " + t("Resuming with the checkpoint's LoRA: {n} layers, rank {r}, alpha {a} "
                              "(settings ask for {n2} layers, rank {r2}, alpha {a2}; they apply to new trainings).",
                              n=saved[0], r=saved[1], a=saved[2], n2=len(target_modules), r2=LORA_RANK, a2=LORA_ALPHA))
        target_modules, LORA_RANK, LORA_ALPHA = saved_targets, saved[1], saved[2]
        # rsLoRA lo guarda PEFT en adapter_config.json; LoRA+ va en lora_options.json. Un checkpoint
        # anterior a estas opciones no tiene ninguno de los dos: se entrenó sin ellas.
        opts_file = os.path.join(RESUME_DIR, "lora_options.json")
        opts = {}
        if os.path.exists(opts_file):
            with open(opts_file, "r", encoding="utf-8") as f:
                opts = json.load(f)
        saved_opts = (bool(saved_cfg.get("use_rslora", False)), bool(opts.get("use_loraplus", False)),
                      float(opts.get("loraplus_ratio", LORAPLUS_RATIO)))
        if saved_opts[:2] != (USE_RSLORA, USE_LORAPLUS):
            print("\n[!] " + t("Resuming with the checkpoint's options: rsLoRA {a}, LoRA+ {b} "
                              "(settings ask for rsLoRA {a2}, LoRA+ {b2}; they apply to new trainings).",
                              a=saved_opts[0], b=saved_opts[1], a2=USE_RSLORA, b2=USE_LORAPLUS))
        USE_RSLORA, USE_LORAPLUS, LORAPLUS_RATIO = saved_opts
        # DoRA también lo guarda PEFT en adapter_config.json; el checkpoint manda, como con rsLoRA.
        saved_dora = bool(saved_cfg.get("use_dora", False))
        if saved_dora != USE_DORA:
            print("\n[!] " + t("Resuming with the checkpoint's DoRA: {a} (settings ask for {b}; it applies to new trainings).",
                              a=saved_dora, b=USE_DORA))
        USE_DORA = saved_dora

    if USE_LOKR:
        USE_RSLORA = USE_LORAPLUS = USE_DORA = False
        model = lora_options.LoKrModel(unet, target_modules, LORA_RANK, LORA_ALPHA, LOKR_FACTOR)
    else:
        lora_config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                                 target_modules=target_modules, init_lora_weights=True, use_rslora=USE_RSLORA,
                                 use_dora=USE_DORA)
        model = get_peft_model(unet, lora_config)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    trainable = [p for p in model.parameters() if p.requires_grad]
    # LoRA+: lora_B en su propio grupo, con el LR multiplicado (lr_mult se aplica en cada paso).
    if USE_LORAPLUS:
        lora_b = [p for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n]
        lora_a = [p for n, p in model.named_parameters() if p.requires_grad and "lora_B" not in n]
        optimizer = lora_options.make_optimizer([{"params": lora_a, "lr_mult": 1.0},
                                       {"params": lora_b, "lr_mult": LORAPLUS_RATIO}],
                                      lr=LR, weight_decay=WEIGHT_DECAY, kind=OPTIMIZER, warmup=WARMUP_STEPS, default="adamw")
    else:
        optimizer = lora_options.make_optimizer(trainable, lr=LR, weight_decay=WEIGHT_DECAY, kind=OPTIMIZER, warmup=WARMUP_STEPS, default="adamw")
    scaler = lora_options.grad_scaler(COMPUTE_PRECISION)   # FP16: loss escalada; BF16: no hace nada

    # New LR curve on resume (issue 88): al reanudar, la curva puede empezar de nuevo en ese paso.
    LR_CURVE = lora_options.LrCurve(OUTPUT_DIR, cfg.get("lr_new_curve", False))
    def lr_at(step):
        return LR * LR_CURVE.factor(LR_SCHEDULER, step, TOTAL_STEPS, WARMUP_STEPS, MIN_LR_RATIO, LR_CYCLES, LR)

    start_step = 0
    if os.path.exists(STEP_FILE) and os.path.exists(OPT_FILE) and os.path.exists(resume_weights):
        print("=" * 65)
        print(t("Checkpoint detected! Restoring state..."))
        try:
            with open(STEP_FILE, "r", encoding="utf-8") as f:
                start_step = int(f.read().strip())
            with open(resume_weights, "rb") as f:
                saved_sd = load(f.read())
            if USE_LOKR:
                model.load_lokr_state_dict(saved_sd)
            else:
                set_peft_model_state_dict(model, {k: v.float() for k, v in saved_sd.items()})
            optimizer.load_state_dict(torch.load(OPT_FILE, weights_only=False))
            print(t("Resuming training from step {n}...", n=start_step))
        except Exception as e:
            print("[!] " + t("Warning reading checkpoint: {error}", error=e))
            start_step = 0
        print("=" * 65)

    last_step_executed = start_step

    # Rejilla XY final: instantáneas del LoRA en los pasos de sus filas (xy_grid.py).
    grid = xy_grid.XYGrid(OUTPUT_DIR, CONFIG_PATH, cfg)
    grid.begin(start_step)

    stop_state = {"requested": False, "saving": False, "sig": None, "last_saved": None}

    def save_checkpoint_now(current_s):
        if current_s <= 0:
            return
        stop_state["saving"] = True
        try:
            print("\n" + t("Saving checkpoint state at step {n}...", n=current_s), flush=True)
            os.makedirs(RESUME_DIR, exist_ok=True)
            model.save_pretrained(RESUME_DIR)
            # Solo puede quedar uno: los pesos del otro método serían de un entrenamiento anterior.
            stale = os.path.join(RESUME_DIR, "adapter_model.safetensors" if USE_LOKR else lora_options.LOKR_WEIGHTS)
            if os.path.exists(stale):
                os.remove(stale)
            with open(os.path.join(RESUME_DIR, "lora_options.json"), "w", encoding="utf-8") as f:
                json.dump({"use_loraplus": USE_LORAPLUS, "loraplus_ratio": LORAPLUS_RATIO}, f)
            torch.save(optimizer.state_dict(), OPT_FILE)
            with open(STEP_FILE, "w", encoding="utf-8") as f:
                f.write(str(current_s))
            ckpt = os.path.join(OUTPUT_DIR, f"SDXL_LoRA_step_{current_s}.safetensors")
            _export_lora(model, ckpt, current_s)
            print("✓ " + t("Checkpoint saved at step {n}: {path}", n=current_s, path=ckpt), flush=True)
            stop_state["last_saved"] = current_s
        finally:
            stop_state["saving"] = False

    def handle_signal(sig, frame):
        if stop_state["requested"]:
            return
        stop_state["requested"] = True
        stop_state["sig"] = sig
        if not stop_state["saving"]:
            raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, handle_signal)
    except Exception:
        pass

    model.train()
    optimizer.zero_grad(set_to_none=True)

    pin = torch.cuda.is_available()
    cache_data, buckets = {}, defaultdict(list)

    def load_embed(path):
        d = torch.load(path, weights_only=True)
        return {k: (v.pin_memory() if pin else v) for k, v in d.items()}

    for f in os.listdir(CACHE_DIR):
        if not f.endswith("_latent.pt"):
            continue
        nombre = f.replace("_latent.pt", "")
        lat = torch.load(f"{CACHE_DIR}/{f}", weights_only=True)
        cache_data[nombre] = {**load_embed(f"{CACHE_DIR}/{nombre}_embed.pt"), "lat": lat["lat"], "orig": lat["orig"], "crop": lat["crop"]}
        buckets[tuple(lat["lat"].shape[-2:])].append(nombre)
        if pres.active:
            cache_data[nombre]["dop"] = load_embed(f"{CACHE_DIR}/{pres.name(nombre)}_embed.pt")
    pres.begin(start_step)

    neg = torch.load(f"{CACHE_DIR}/_neg_embed.pt", weights_only=True)
    pad_emb = torch.load(f"{CACHE_DIR}/_pad_embed.pt", weights_only=True)["emb"]

    # Custom Prompts: los embeddings se releen cuando el servidor los recodifica en CPU.
    custom = preview_prompts.Embeds(CACHE_DIR, lambda slot: load_embed(custom.path(slot)))
    custom.refresh(PREVIEW_PROMPTS)
    check_custom_prompt(custom)

    all_preview_names = sorted(k for k in cache_data.keys() if not cache_names.is_reserved(k))

    def get_preview_sample(step):
        if PREVIEW_CAPTION_MODE == "random":
            return random.choice(all_preview_names)
        elif PREVIEW_CAPTION_MODE == "rotate4":
            idx = (step // max(1, PREVIEW_EVERY)) % min(4, len(all_preview_names))
            return all_preview_names[idx]
        else:
            return all_preview_names[0]

    running_loss, t_step_avg, grad_norm = 0.0, 0.0, 0.0
    print("\n" + t("STARTING TRAINING! {n} {kind} in {b} buckets.", n=len(all_preview_names), kind=t("images"), b=len(buckets)))

    reload_live_settings()
    metrics = training_metrics.MetricsLog(OUTPUT_DIR, start_step)

    def make_preview(step, preview_index, preview_slot):
        # Una preview (la de un Custom Prompt o, con slot None, la de Caption Mode). La usan las
        # previews del entrenamiento y la rejilla XY final.
        if preview_slot is None:
            p_name = get_preview_sample(step)
            preview_text = preview_prompts.dataset_caption(cfg, p_name, TRIGGER_WORD)
        else:
            cache_data["_custom"] = custom.items[preview_slot]
            p_name = "_custom"
            preview_text = preview_prompts.custom_text(CACHE_DIR, preview_slot)
        PREVIEW_NOW.update(index=preview_index, prompt=preview_text)
        ref = cache_data[p_name if p_name != "_custom" else all_preview_names[0]]["lat"]
        print(f"\n  [Preview] {t('Mode')}: {PREVIEW_CAPTION_MODE} | {t('Sample')}: {p_name}")
        H, W = ref.shape[-2], ref.shape[-1]
        if PREVIEW_WIDTH > 0 and PREVIEW_HEIGHT > 0:
            # Lados explícitos en píxeles: latente 8x, múltiplos de 8 en el latente (64 px).
            H = max(8, round(PREVIEW_HEIGHT / 8 / 8) * 8)
            W = max(8, round(PREVIEW_WIDTH / 8 / 8) * 8)
        elif PREVIEW_SIZE > 0:
            # Latente 8x; lados múltiplos de 8 en el latente (64 px).
            s = PREVIEW_SIZE / 8 / math.sqrt(H * W)
            H, W = max(8, round(H * s / 8) * 8), max(8, round(W * s / 8) * 8)
        run_preview(model, cache_data[p_name], neg, pad_emb, (H, W), step)

    sampler = dataset_sampler.BucketEpochSampler(buckets, BATCH_SIZE, seed=SEED)
    step = start_step
    try:
        while step < TOTAL_STEPS:
            step += 1

            changes = reload_live_settings()
            if changes:
                print("\n[LIVE] " + t("Settings reloaded without stopping:"))
                for c in changes:
                    print(f"[LIVE]   {c}")
                if any(c.startswith(("preview_custom", "preview_caption_mode")) for c in changes):
                    custom.refresh(PREVIEW_PROMPTS)
                    check_custom_prompt(custom)
                if step > TOTAL_STEPS:
                    break

            t0 = time.time()

            size, names = sampler.next_batch(step=step - 1)
            latents = torch.stack([cache_data[n]["lat"] for n in names]).to("cuda", torch.float32)
            emb = pad_text([cache_data[n]["emb"] for n in names], pad_emb).to("cuda", COMPUTE_DTYPE)
            pooled = torch.stack([cache_data[n]["pooled"] for n in names]).to("cuda", COMPUTE_DTYPE)
            H, W = size
            ids = torch.cat([time_ids(cache_data[n]["orig"], cache_data[n]["crop"], (H * 8, W * 8), "cuda") for n in names])

            noise = torch.randn_like(latents)
            ts = torch.randint(0, noise_scheduler.config.num_train_timesteps, (len(names),), device="cuda")
            noisy = noise_scheduler.add_noise(latents, noise, ts).to(COMPUTE_DTYPE)

            pred = model(noisy, ts, encoder_hidden_states=emb,
                         added_cond_kwargs={"text_embeds": pooled, "time_ids": ids}, return_dict=False)[0]

            loss = subject_masks.loss(pred.float(), noise, subject.weight(names), per_sample=True)
            if MIN_SNR_GAMMA > 0:
                # Min-SNR: los pasos casi sin ruido dejan de dominar el aprendizaje.
                snr = alphas_cumprod[ts] / (1 - alphas_cumprod[ts])
                loss = loss * torch.clamp(snr, max=MIN_SNR_GAMMA) / snr
            loss = loss.mean() / GRAD_ACCUM_STEPS
            scaler.scale(loss).backward()
            step_loss = loss.item() * GRAD_ACCUM_STEPS
            running_loss += step_loss

            # Output preservation: mismo latente con ruido y el prompt de clase; la salida con LoRA debe seguir
            # siendo la del modelo sin LoRA. Backward aparte: el grafo de la loss normal ya se ha liberado.
            if pres.due(step):
                c_emb = pad_text([cache_data[n]["dop"]["emb"] for n in names], pad_emb).to("cuda", COMPUTE_DTYPE)
                c_pooled = torch.stack([cache_data[n]["dop"]["pooled"] for n in names]).to("cuda", COMPUTE_DTYPE)
                pres.step(model, lambda: model(noisy, ts, encoder_hidden_states=c_emb,
                                               added_cond_kwargs={"text_embeds": c_pooled, "time_ids": ids},
                                               return_dict=False)[0], names, scaler, GRAD_ACCUM_STEPS)
            pres.report(step)

            if step % GRAD_ACCUM_STEPS == 0:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM).item()
                for gparam in optimizer.param_groups:
                    gparam["lr"] = lr_at(step) * gparam.get("lr_mult", 1.0)
                scaler.step(optimizer)      # en FP16 se salta si hubo inf
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            t_step     = time.time() - t0
            t_step_avg = t_step if t_step_avg == 0 else 0.1 * t_step + 0.9 * t_step_avg
            eta_s      = (TOTAL_STEPS - step) * t_step_avg
            eta        = PREVIEW_TIMER.eta(eta_s, t_step, step, TOTAL_STEPS, PREVIEW_EVERY)   # con las previews que faltan
            pct        = step / TOTAL_STEPS
            barra      = "█" * int(pct * 20) + "░" * (20 - int(pct * 20))

            avg_loss = running_loss / max(1, step - start_step)
            progress_line = (
                f"{STEP_WORD} {step:4d}/{TOTAL_STEPS} [{barra}] {pct*100:5.1f}% | "
                f"Loss {avg_loss:.4f} | gnorm {grad_norm:.3f} | "
                f"lr {lora_options.shown_lr(optimizer, lr_at(step)):.2e} | {t_step_avg:.2f}s/it | ETA {eta}"
            )
            print(f"\r{progress_line}", end="", flush=True)
            metrics.log(step, step_loss, lora_options.shown_lr(optimizer, lr_at(step)), grad_norm, t_step, TOTAL_STEPS)
            grid.maybe_snapshot(model, step, TOTAL_STEPS)
            last_step_executed = step

            if SAVE_EVERY > 0 and step % SAVE_EVERY == 0:
                print()
                save_checkpoint_now(step)
            if stop_state["requested"]:
                raise KeyboardInterrupt

            if PREVIEW_EVERY > 0 and step % PREVIEW_EVERY == 0:
                # El servidor codifica en CPU los prompts nuevos: aquí solo se releen los embeddings que cambiaron.
                if custom.refresh(PREVIEW_PROMPTS):
                    check_custom_prompt(custom)
                # Una preview por prompt propio (o una con uno al azar); sin prompts, la de Caption Mode.
                slots = custom.round(PREVIEW_PROMPTS)
                for preview_index, preview_slot in enumerate(slots or [None]):
                    preview_progress.label(preview_index, len(slots or [None]))
                    make_preview(step, preview_index, preview_slot)

    except (KeyboardInterrupt, SystemExit) as exc:
        if isinstance(exc, SystemExit) and exc.code not in (None, 0):
            raise
        print("\n[!] " + t("Stop signal received ({sig}).", sig=stop_state["sig"] if stop_state["sig"] is not None else "SIGINT"), flush=True)
        if stop_state["last_saved"] != last_step_executed:
            save_checkpoint_now(last_step_executed)
        metrics.close()
        sys.stdout.flush()
        sys.stderr.flush()
        if __name__ == "__main__":
            os._exit(0)
        return

    print("\n\n" + t("Training completed!"))
    final = os.path.join(OUTPUT_DIR, "SDXL_FINAL_LoRA.safetensors")
    stop_state["saving"] = True
    try:
        _export_lora(model, final, min(last_step_executed, TOTAL_STEPS))
    finally:
        stop_state["saving"] = False
    print("✓ " + t("Final LoRA saved to: {path}", path=final), flush=True)
    if stop_state["requested"]:
        metrics.close()
        sys.stdout.flush()
        sys.stderr.flush()
        if __name__ == "__main__":
            os._exit(0)
        return

    # Rejilla XY final: la misma preview que durante el entrenamiento (make_preview), con los Custom
    # Prompts listos o, sin ellos, la primera muestra del dataset.
    globals()["PREVIEW_CAPTION_MODE"] = "first"
    ready = [slot for slot, _ in preview_prompts.prompts(PREVIEW_PROMPTS) if slot in custom.items]
    if ready:
        xy_items = [(preview_prompts.custom_text(CACHE_DIR, s), s) for s in ready]
    else:
        p0 = get_preview_sample(0)
        xy_items = [(preview_prompts.custom_text(CACHE_DIR, 0) if p0 == "_custom"
                     else preview_prompts.dataset_caption(cfg, p0, TRIGGER_WORD), None)]
    grid.run(model, min(last_step_executed, TOTAL_STEPS), [(text, slot, None) for text, slot in xy_items],
             xy_grid.preview_renderer(lambda slot, _size: make_preview(0, 0, slot), globals(), seed_key="PREVIEW_SEED"),
             PREVIEW_SEED if PREVIEW_SEED > 0 else (SEED if SEED > 0 else random.randint(1, 2147483647)))
    metrics.close()


if __name__ == "__main__":
    try:
        train_sdxl()
    except KeyboardInterrupt:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
