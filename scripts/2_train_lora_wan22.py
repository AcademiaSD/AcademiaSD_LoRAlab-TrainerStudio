# -*- coding: utf-8 -*-
"""
2_train_lora_wan22.py — Entrenamiento LoRA para Wan 2.2 T2V-A14B (Transformers NF4)
LoRA training for Wan 2.2 T2V-A14B (NF4 Transformers)

Wan 2.2 A14B reparte los pasos entre dos expertos de 14B: el de ruido alto (sigma >= 0.875:
composición y movimiento) y el de ruido bajo (el resto: detalle, caras, estilo). Train Expert
elige cuál se entrena:

    low   solo el de ruido bajo. Basta para personajes, objetos y estilos (recomendado).
    high  solo el de ruido alto: para movimientos, coreografías o encuadres nuevos.
    both  los dos en el mismo entrenamiento, cada uno con su LoRA. Cada grupo de Grad Accum
          sale de un experto según la parte de los niveles de ruido que le toca; el otro
          espera en la RAM (~7.6 GB) y se intercambian en la GPU (~4 s).

Cada experto exporta su propio LoRA (_HIGH / _LOW). En ComfyUI se carga cada uno en su modelo.

Lee configuración desde train_settings_wan22.json si existe.
Reads configuration from train_settings_wan22.json if present.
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

# Antes de importar torch. Imágenes y clips de tamaños distintos fragmentan la VRAM: con 33 fotogramas
# a 480p quedaban reservados 16.3 GB para un pico real de 14.3 GB. Los segmentos ampliables lo evitan
# (también en Windows).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler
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
import block_swap
import dataset_sampler
import preview_progress
import wan22_model as wan

# La GUI busca "<Paso> N/Total" en la consola para saber por qué paso va.
STEP_WORD = t("Step")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DEFAULTS = {
    "model_id": wan.MODEL_DEFAULT,
    "cache_dir": "./Cache_Data/cached_data_wan22",
    "output_dir": "./Outputs/wan22_lora_output",
    "train_expert": "both",
    "total_steps": 1000,
    "batch_size": 1,
    "grad_accum_steps": 1,
    "lr": 1e-4,
    "min_lr_ratio": 0.1,
    "warmup_steps": 50,
    "lr_scheduler": "cosine",
    "lr_cycles": 3,
    "lora_rank": 8,
    "lora_alpha": 8,
    "use_rslora": False,
    "use_loraplus": False,
    "loraplus_ratio": 16.0,
    "use_lokr": False,
    "lokr_factor": 16,
    "use_dora": False,
    "dora_normfix": True,
    "precision": "auto",
    "lora_targets": "blocks",
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "save_every": 100,
    "seed": 42,
    "preview_seed": -1,
    "timestep_sampling": "shift",
    "train_shift": 3.0,
    # Guarda las entradas de cada bloque (las que guarda el gradient checkpointing) en la RAM en
    # vez de en la VRAM. Con vídeo es la diferencia entre caber o no en 16 GB: 33 fotogramas a
    # 480p son ~5.8 GB de activaciones. Con imágenes apenas importa.
    "activation_offload": True,
    "preview_every": 0,
    "preview_steps": 12,
    "preview_cfg": 1.0,
    "preview_cfg_high": 1.0,
    "preview_frames": 17,
    "preview_turbo": True,
    "turbo_lora_strength": 0.7,
    "preview_size": 0,
    "preview_width": 0,
    "preview_height": 0,
    "preview_caption_mode": "first",
    "preview_custom_prompt": "",
    "project_name": "",
    "trigger_word": "",
}

CONFIG_PATH = os.environ.get("LORALAB_TRAIN_CONFIG") or "settings/train_settings_wan22.json"

if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
        cfg = settings_limits.check(cfg)
    print("[OK] " + t("Configuration loaded from {path}", path=CONFIG_PATH))
else:
    cfg = {}
    print("[!] " + t("{path} not found, using default values.", path=CONFIG_PATH))

MODEL_ID          = str(resolve_model_dir(cfg.get("model_id"), DEFAULTS["model_id"]))
TRAIN_EXPERT      = cfg.get("train_expert", DEFAULTS["train_expert"])
if TRAIN_EXPERT not in ("low", "high", "both"):
    TRAIN_EXPERT = DEFAULTS["train_expert"]
TOTAL_STEPS       = cfg.get("total_steps",       DEFAULTS["total_steps"])
BATCH_SIZE        = cfg.get("batch_size",        DEFAULTS["batch_size"])
GRAD_ACCUM_STEPS  = max(1, int(cfg.get("grad_accum_steps", DEFAULTS["grad_accum_steps"])))
LR                = cfg.get("lr",                DEFAULTS["lr"])
MIN_LR_RATIO      = cfg.get("min_lr_ratio",      DEFAULTS["min_lr_ratio"])
WARMUP_STEPS      = cfg.get("warmup_steps",      DEFAULTS["warmup_steps"])
LR_SCHEDULER      = cfg.get("lr_scheduler",      DEFAULTS["lr_scheduler"])
LR_CYCLES         = cfg.get("lr_cycles",         DEFAULTS["lr_cycles"])
LORA_RANK         = cfg.get("lora_rank",         DEFAULTS["lora_rank"])
LORA_ALPHA        = cfg.get("lora_alpha",        DEFAULTS["lora_alpha"])
LORA_TARGETS      = "all" if cfg.get("lora_targets", DEFAULTS["lora_targets"]) == "all" else "blocks"
# rsLoRA escala el LoRA por alpha/√rank en vez de alpha/rank; LoRA+ da a lora_B un LR ratio veces mayor.
# Las dos cambian cómo aprende, no el formato: el LoRA exportado es estándar (ver export_alpha).
# LoKr (LyCORIS) sustituye a LoRA: cada capa aprende w1 ⊗ (w2_a·w2_b); con él no se usan las otras dos.
USE_RSLORA        = bool(cfg.get("use_rslora",   DEFAULTS["use_rslora"]))
USE_LORAPLUS      = bool(cfg.get("use_loraplus", DEFAULTS["use_loraplus"]))
LORAPLUS_RATIO    = float(cfg.get("loraplus_ratio", DEFAULTS["loraplus_ratio"]))
USE_LOKR          = bool(cfg.get("use_lokr",     DEFAULTS["use_lokr"]))
LOKR_FACTOR       = max(1, int(cfg.get("lokr_factor", DEFAULTS["lokr_factor"])))
# DoRA (Liu et al., 2024): cada fila de salida aprende su magnitud aparte de la dirección (la de B·A).
# Es una variante de LoRA (PEFT, use_dora): convive con rsLoRA y LoRA+, no con LoKr. Cada paso descomprime
# el peso NF4 de cada capa para su norma, así que es más lento y pide algo más de VRAM.
USE_DORA          = bool(cfg.get("use_dora",     DEFAULTS["use_dora"]))
# DoRA NormFix: la exportación usa la norma por fila del peso original (dora_norms.safetensors junto al
# transformer NF4) en vez de la del NF4, que es la que divide ComfyUI. Sin esto el LoRA pierde el parecido
# en ComfyUI aunque las previews salgan bien. Solo cambia la exportación.
DORA_NORMFIX      = bool(cfg.get("dora_normfix", DEFAULTS["dora_normfix"]))
# Precisión de cálculo (Auto / BF16 / FP16): ver lora_options.resolve_precision. FP16_OK: las activaciones
# del modelo caben en FP16 (medido), si no Auto se queda en BF16.
FP16_OK           = True
PRECISION_CFG     = str(cfg.get("precision", DEFAULTS["precision"]) or "auto").lower()
PRECISION         = lora_options.resolve_precision(PRECISION_CFG, FP16_OK)
COMPUTE_DTYPE, ADAPTER_DTYPE = lora_options.precision_dtypes(PRECISION)
if USE_LOKR:
    USE_RSLORA = USE_LORAPLUS = USE_DORA = False
WEIGHT_DECAY      = cfg.get("weight_decay",      DEFAULTS["weight_decay"])
# Optimizador (AdamW, AdamW 8-bit, Prodigy, Adafactor). Con Prodigy el LR base es 1.0.
OPTIMIZER         = lora_options.optimizer_kind(cfg.get("optimizer"), "adamw")
LR                = lora_options.optimizer_lr(OPTIMIZER, LR)
MAX_GRAD_NORM     = cfg.get("max_grad_norm",     DEFAULTS["max_grad_norm"])
SAVE_EVERY        = cfg.get("save_every",        DEFAULTS["save_every"])
SEED              = cfg.get("seed",              DEFAULTS["seed"])
PREVIEW_SEED      = int(cfg.get("preview_seed") if cfg.get("preview_seed") is not None else DEFAULTS["preview_seed"])
TIMESTEP_SAMPLING = cfg.get("timestep_sampling", DEFAULTS["timestep_sampling"])
TRAIN_SHIFT       = float(cfg.get("train_shift", DEFAULTS["train_shift"]))
ACTIVATION_OFFLOAD = bool(cfg.get("activation_offload", DEFAULTS["activation_offload"]))
PREVIEW_EVERY     = int(cfg.get("preview_every", DEFAULTS["preview_every"]) or 0)   # null (campo vacío) = 0, sin previews
PREVIEW_STEPS     = cfg.get("preview_steps",     DEFAULTS["preview_steps"])
# Previews de vídeo: menos pasos dejan bloques en los fotogramas de los extremos (ver denoise).
MIN_VIDEO_PREVIEW_STEPS = 40
# Y como mucho 0,5 MP: Wan A14B trabaja a 480p (0,4 MP) y más tamaño solo alarga la preview.
MAX_VIDEO_PREVIEW_PIXELS = 500_000
PREVIEW_CFG       = cfg.get("preview_cfg",       DEFAULTS["preview_cfg"])
PREVIEW_CFG_HIGH  = cfg.get("preview_cfg_high",  DEFAULTS["preview_cfg_high"])
PREVIEW_FRAMES    = wan.valid_frames(cfg.get("preview_frames", DEFAULTS["preview_frames"]))
# Previews con lightx2v: con él la página pone 12 pasos y CFG 1 (sin él, 30 y 4/3).
PREVIEW_TURBO     = bool(cfg.get("preview_turbo", DEFAULTS["preview_turbo"]))
TURBO_STRENGTH    = float(cfg.get("turbo_lora_strength", DEFAULTS["turbo_lora_strength"]))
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

CACHE_DIR = str(resolve_cache_dir(f"./cached_data_wan22_{PROJECT_NAME}" if PROJECT_NAME else cfg.get("cache_dir"), DEFAULTS["cache_dir"]))
OUTPUT_DIR = str(resolve_output_dir(f"./wan22_lora_output_{PROJECT_NAME}" if PROJECT_NAME else cfg.get("output_dir"), DEFAULTS["output_dir"]))

EXPERT_LABEL = {"high": "HIGH", "low": "LOW"}

print(f"  {t('Model ID'):<22}: {MODEL_ID}")
print(f"  {t('Project Name'):<22}: {PROJECT_NAME if PROJECT_NAME else t('(Default)')}")
print(f"  {t('Trigger Word'):<22}: {TRIGGER_WORD}")
print(f"  {t('Cache Dir'):<22}: {CACHE_DIR}")
print(f"  {t('Output Dir'):<22}: {OUTPUT_DIR}")
print(f"  {t('Train Expert'):<22}: {TRAIN_EXPERT}")
print(f"  {t('Total Steps'):<22}: {TOTAL_STEPS}")
print(f"  {t('Learning Rate'):<22}: {LR}")
print(f"  {t('LR Scheduler'):<22}: {lora_options.lr_scheduler_label(LR_SCHEDULER, WARMUP_STEPS, LR_CYCLES)}")
print(f"  {'LoRA Rank/Alpha':<22}: {LORA_RANK}/{LORA_ALPHA}")
print(f"  {'rsLoRA / LoRA+':<22}: {'on' if USE_RSLORA else 'off'} / {f'x{LORAPLUS_RATIO:g}' if USE_LORAPLUS else 'off'}")
print(f"  {'LoKr':<22}: {f'factor {LOKR_FACTOR}' if USE_LOKR else 'off'}")
print(f"  {'DoRA':<22}: {('on, NormFix' if DORA_NORMFIX else 'on') if USE_DORA else 'off'}")
print(f"  {'Precision':<22}: {PRECISION.upper()}{' (auto)' if PRECISION_CFG not in ('bf16', 'fp16') else ''}")
print(f"  {t('LoRA Targets'):<22}: {LORA_TARGETS}")
print(f"  {'Batch / Grad Accum':<22}: {BATCH_SIZE}/{GRAD_ACCUM_STEPS}")
print(f"  {'Timesteps / Shift':<22}: {TIMESTEP_SAMPLING} / {TRAIN_SHIFT}")
print(f"  {t('Activation Offload'):<22}: {t('ON') if ACTIVATION_OFFLOAD else t('OFF')}")
# Memoria (como FLUX.2 Klein 9B): VRAM Profile, Resident Blocks, Block Swap Storage y RAM Limit.
SWAP_CFG = block_swap.settings(cfg)
print(f"  {'VRAM Profile':<22}: {block_swap.describe(SWAP_CFG)}")
print(f"  {t('Preview'):<22}: {t('Mode')}={PREVIEW_CAPTION_MODE} | Prompt='{PREVIEW_CUSTOM_PROMPT}'")
print(f"  {t('Preview Every'):<22}: {PREVIEW_EVERY} | {t('Preview Steps')} {PREVIEW_STEPS} | CFG {PREVIEW_CFG_HIGH}/{PREVIEW_CFG} | "
      f"{t('Frames')} {PREVIEW_FRAMES} | {t('Preview Size')} {PREVIEW_SIZE or t('Training')}"
      f" | Turbo {t('ON') if PREVIEW_TURBO else t('OFF')}")
print(f"  {t('Seed'):<22}: {SEED} ({t('random') if SEED <= 0 else t('fixed')})")
print(f"  {t('Preview Seed'):<22}: {PREVIEW_SEED if PREVIEW_SEED > 0 else t('(uses seed)')}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
RESUME_DIR = os.path.join(OUTPUT_DIR, "resume_checkpoint")
OPT_FILE   = os.path.join(OUTPUT_DIR, "optimizer.pt")
STEP_FILE  = os.path.join(OUTPUT_DIR, "current_step.txt")
EXPERTS_FILE = os.path.join(RESUME_DIR, "experts.json")

if SEED > 0:
    torch.manual_seed(SEED)
    random.seed(SEED)


# Tiempo medio de una ronda de previews, para que el ETA las cuente (issue 107).
PREVIEW_TIMER = preview_progress.Timer()


def free_vram():
    gc.collect()
    torch.cuda.empty_cache()


def sigma_range(expert):
    return (wan.BOUNDARY, 1.0) if expert == "high" else (0.0, wan.BOUNDARY)


def shifted(u):
    return TRAIN_SHIFT * u / (1 + (TRAIN_SHIFT - 1) * u)


def high_share():
    """Parte de los niveles de ruido que toca al experto de ruido alto con la distribución de entrenamiento."""
    if TIMESTEP_SAMPLING == "logit_normal":
        u = torch.sigmoid(torch.randn(20000, generator=torch.Generator().manual_seed(0)))
        return float((shifted(u) >= wan.BOUNDARY).float().mean())
    # shift(u) >= b  <=>  u >= b / (shift - (shift - 1) b)
    return 1.0 - wan.BOUNDARY / (TRAIN_SHIFT - (TRAIN_SHIFT - 1) * wan.BOUNDARY)


def sample_sigma(batch_size, expert, device):
    # La misma distribución desplazada que en las demás trainers, recortada al tramo del experto:
    # se sortea hasta que cae dentro (el de ruido alto se queda con ~30% de los sorteos con shift 3).
    lo, hi = sigma_range(expert)
    out = torch.empty(0)
    while out.numel() < batch_size:
        if TIMESTEP_SAMPLING == "logit_normal":
            u = torch.sigmoid(torch.randn(batch_size * 8))
        else:
            u = torch.rand(batch_size * 8)
        s = shifted(u)
        out = torch.cat([out, s[(s >= lo) & (s < hi)]])
    return out[:batch_size].clamp(1e-4, 1.0 - 1e-4).to(device)


def pad_text(emb):
    """[L, 4096] -> [512, 4096] con ceros detrás, como hace WanPipeline."""
    return F.pad(emb, (0, 0, 0, wan.TEXT_LEN - emb.shape[0]))


# Activaciones del paso (GiB) en función de los tokens del vídeo o la imagen, con el checkpoint en dos mitades.
ACT_GB_BASE = 0.5
ACT_GB_PER_TOKEN = 0.0004   # medido: ~3,5 GB con 7.950 tokens (17 fotogramas a 480p)
DORA_EXTRA_GB = 1.6   # medido: el pico sube ~1,5 GB con DoRA


def predict(model, latents, sigma, embeds):
    """
    Velocidad (ruido - x0) para latentes [B, 16, F, H, W]; el tiempo va en 0..1000 como sigma * 1000.
    En autocast BF16 PEFT no copia la entrada de cada capa a FP32 para el LoRA (los pesos del LoRA y
    del optimizador siguen en FP32): con vídeo son varios GB menos en cada bloque que se recalcula.
    """
    with torch.autocast("cuda", dtype=COMPUTE_DTYPE):
        return model(hidden_states=latents, timestep=sigma * 1000, encoder_hidden_states=embeds, return_dict=False)[0]


def build_lora_metadata(step, expert):
    """
    Cabecera del .safetensors: no cambia ningún peso. Claves legibles más la convención
    ss_* de kohya-ss, que es lo que leen CivitAI y los gestores de LoRAs para rellenar la
    ficha. CivitAI saca las palabras de activación de ss_tag_frequency ({carpeta: {tag: veces}}).
    """
    meta = {
        "format": "pt",
        "trained_with": "AcademiaSD LoRAlab Wan 2.2",
        "ss_sd_model_name": f"Wan2.2-T2V-A14B ({'high noise' if expert == 'high' else 'low noise'})",
        "ss_base_model_version": "wan_2.2_t2v_a14b",
        "wan_expert": "high_noise" if expert == "high" else "low_noise",
        "ss_network_module": "lycoris.kohya" if USE_LOKR else "peft.LoraModel",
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
        "ss_seed": SEED,
        "ss_mixed_precision": PRECISION,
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
    meta["ss_output_name"] = PROJECT_NAME or trigger or "wan22_lora"

    # La resolución la fija el pre-caché del proyecto.
    pc_json = os.path.join(CACHE_DIR, f"pre_cache_settings_{PROJECT_NAME}.json")
    if os.path.exists(pc_json):
        with open(pc_json, "r", encoding="utf-8") as f:
            pc = json.load(f)
        if pc.get("target_area"):
            side = int(round(float(pc["target_area"]) ** 0.5))
            meta["ss_resolution"] = f"({side},{side})"
        if pc.get("num_frames"):
            meta["max_frames"] = pc["num_frames"]

    # safetensors exige que todos los valores sean str.
    return {k: str(v) for k, v in meta.items()}


def export_alpha():
    return lora_options.export_alpha(LORA_ALPHA, LORA_RANK, USE_RSLORA)


def _export_lora(model, path, step, expert):
    # Nombres del repo original de Wan con el prefijo diffusion_model. (ComfyUI, Wan2GP y diffusers
    # los cargan). Se incluye alpha por capa: sin él, ComfyUI aplicaría el LoRA con escala 1.
    if USE_LOKR:
        save_file(lora_options.lokr_export(model, wan.comfy_key, export_alpha()),
                  path, metadata=build_lora_metadata(step, expert))
        return
    clean = {}
    for k, v in get_peft_model_state_dict(model).items():
        if "lora_magnitude_vector" in k:
            continue                        # DoRA: va como dora_scale, abajo
        module, _, rest = k.replace("base_model.model.", "").partition(".lora_")
        key = wan.comfy_key(module)
        clean[f"{key}.lora_{rest}"] = v.to(torch.bfloat16).cpu().contiguous()
        if rest == "A.weight":
            clean[key + ".alpha"] = torch.tensor(float(export_alpha()))
    # DoRA: <capa>.dora_scale, la clave que leen ComfyUI y Forge (ver lora_options.dora_scales).
    clean.update(lora_options.dora_export(model, wan.comfy_key))
    save_file(clean, path, metadata=build_lora_metadata(step, expert))


class VaeHolder:
    vae = None
    @classmethod
    def get(cls):
        if cls.vae is None:
            cls.vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", dtype=(torch.bfloat16 if PRECISION == "bf16" else torch.float32))
        return cls.vae


class Experts:
    """
    Los Transformers cargados, por experto ("high" / "low"). Solo uno está en la GPU a la vez:
    use() mueve el que hace falta y devuelve el otro a la RAM. Los pesos NF4 y los del LoRA se
    mueven en su sitio (los mismos Parameter), así que el optimizador no se entera.
    """

    def __init__(self):
        self.models = {}
        self.swaps = {}
        self.on_gpu = None

    def use(self, expert):
        if self.swaps:
            # Block swap: lo que no son bloques (y el LoRA) de los dos expertos vive en la GPU; de los bloques,
            # los residentes del experto en uso. Los del otro esperan en la RAM o mapeados a su fichero.
            if self.on_gpu != expert:
                if self.on_gpu is not None:
                    self.swaps[self.on_gpu].suspend()
                self.swaps[expert].resume(keep=True)
                block_swap.ACTIVE_SWAP = self.swaps[expert]
                self.on_gpu = expert
            return self.models[expert]
        if self.on_gpu != expert:
            if self.on_gpu is not None:
                self.models[self.on_gpu].to("cpu")
                free_vram()
            self.models[expert].to("cuda")
            self.on_gpu = expert
        return self.models[expert]

    def release(self):
        """Deja la GPU sin experto (para el VAE de las previews de vídeo)."""
        if self.swaps:
            if self.on_gpu is not None:
                self.swaps[self.on_gpu].suspend()
                self.on_gpu = None
                free_vram()
            return
        if self.on_gpu is not None:
            self.models[self.on_gpu].to("cpu")
            self.on_gpu = None
            free_vram()


def denoise(experts, scheduler, embed, neg, shape, generator):
    """
    Muestreo de WanPipeline (UniPC, flow_shift del scheduler): con t >= 875 el experto de ruido alto
    (CFG high), el resto el de ruido bajo. Sin el otro experto convertido, el entrenado hace todos
    los pasos. Cond y negativo van en la misma pasada.
    """
    device = "cuda"
    latents = torch.randn((1, wan.LATENT_CHANNELS, *shape), generator=generator, device=device, dtype=torch.float32)
    steps = PREVIEW_STEPS
    if shape[0] > 1 and steps < MIN_VIDEO_PREVIEW_STEPS:
        # Con los expertos en NF4 y menos de 40 pasos, los fotogramas de los extremos del clip salen con
        # bloques de 16 px (también con WanPipeline y sin LoRA). Las imágenes salen limpias con menos.
        steps = MIN_VIDEO_PREVIEW_STEPS
        print("  ↳ " + t("Video preview: {n} sampling steps (fewer leave blocks in the first and last frames).",
                         n=steps), flush=True)
    scheduler.set_timesteps(steps, device=device)
    boundary = wan.BOUNDARY * scheduler.config.num_train_timesteps
    texts = torch.stack([pad_text(embed), pad_text(neg)]).to(device)

    # Una preview de vídeo tarda minutos: una línea de progreso (con \r, como la del entrenamiento) para
    # que no parezca colgado. Sin la palabra "Step", que la página toma por el paso del entrenamiento.
    n_steps, t0 = len(scheduler.timesteps), time.time()

    for i, t_ in enumerate(scheduler.timesteps, 1):
        expert = "high" if t_ >= boundary else "low"
        if expert not in experts.models:
            expert = next(iter(experts.models))
        model = experts.use(expert)
        cfg_scale = PREVIEW_CFG_HIGH if t_ >= boundary else PREVIEW_CFG
        use_cfg = cfg_scale > 1.0
        x = latents.to(COMPUTE_DTYPE)
        if use_cfg and shape[0] > 1:
            # Vídeo: cond y negativo por separado. Mismo cálculo con la mitad de activaciones; juntos,
            # 17 fotogramas a 768 px no caben al lado del experto en 16 GB.
            out = torch.cat([predict(model, x, t_.expand(1) / 1000, texts[i:i + 1]).float() for i in (0, 1)])
        else:
            n = 2 if use_cfg else 1
            out = predict(model, x.expand(n, -1, -1, -1, -1), t_.expand(n) / 1000, texts[:n]).float()
        pred = out[1:] + cfg_scale * (out[:1] - out[1:]) if use_cfg else out
        latents = scheduler.step(pred, t_, latents, return_dict=False)[0]

        elapsed = time.time() - t0
        print(f"\r  ↳ {t('Preview sampling')} {i}/{n_steps} ({i * 100 // n_steps}%) | {expert} | "
              f"{mmss(elapsed)} | ETA {mmss(elapsed / i * (n_steps - i))}", end="", flush=True)
    print(flush=True)
    return latents


def mmss(s):
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


# Previews turbo: lo mismo que el workflow de ComfyUI con lightx2v (euler, scheduler beta). Pasos y CFG son los
# de la página (12 y 1 al marcar el turbo); el primer tercio de los pasos va al experto de ruido alto (4 de 12).
# lightx2v a Strength en los dos y el LoRA entrenado a 0.6 en el de ruido alto y a 1.0 en el de ruido bajo.
TURBO_LORA_SCALE = {"high": 0.6, "low": 1.0}


class Turbo:
    lora = None

    @classmethod
    def attach(cls, experts):
        """lightx2v en cada experto y el LoRA entrenado a su fuerza de preview. Devuelve con qué deshacerlo."""
        if cls.lora is None:
            cls.lora = wan.TurboLoRA(wan.ensure_turbo(MODEL_ID))
        states, scales = [], []
        for e, m in experts.models.items():
            states.append(cls.lora.apply(m, TURBO_STRENGTH))
            factor = TURBO_LORA_SCALE.get(e, 1.0)
            for module in m.modules():
                scaling = getattr(module, "scaling", None)
                if isinstance(scaling, dict) and "default" in scaling:
                    scales.append((scaling, scaling["default"]))
                    scaling["default"] *= factor
        return states, scales

    @classmethod
    def detach(cls, undo):
        states, scales = undo
        for s in states:
            cls.lora.remove(s)
        for scaling, value in scales:
            scaling["default"] = value
        cls.lora.release()


def denoise_turbo(experts, embed, neg, shape, generator):
    """
    Euler sobre los sigmas del scheduler beta de ComfyUI. Con CFG 1 (lo que pone el turbo) una pasada por
    paso; si en la página se sube, cond y negativo por separado, como en denoise.
    """
    latents = torch.randn((1, wan.LATENT_CHANNELS, *shape), generator=generator, device="cuda", dtype=torch.float32)
    sigmas = wan.turbo_sigmas(max(1, int(PREVIEW_STEPS)))
    texts = torch.stack([pad_text(embed), pad_text(neg)]).to("cuda")
    n_steps, t0 = len(sigmas) - 1, time.time()
    high_steps = max(1, round(n_steps / 3))
    for i in range(n_steps):
        expert = "high" if i < high_steps else "low"
        cfg_scale = PREVIEW_CFG_HIGH if expert == "high" else PREVIEW_CFG
        if expert not in experts.models:
            expert = next(iter(experts.models))
        model, x = experts.use(expert), latents.to(COMPUTE_DTYPE)
        sigma = torch.tensor([sigmas[i]], device="cuda")
        v = predict(model, x, sigma, texts[:1]).float()
        if cfg_scale > 1.0:
            v_neg = predict(model, x, sigma, texts[1:]).float()
            v = v_neg + cfg_scale * (v - v_neg)
        latents = latents + (sigmas[i + 1] - sigmas[i]) * v
        elapsed = time.time() - t0
        print(f"\r  ↳ {t('Preview sampling')} {i + 1}/{n_steps} ({(i + 1) * 100 // n_steps}%) | {expert} | "
              f"{mmss(elapsed)} | ETA {mmss(elapsed / (i + 1) * (n_steps - i - 1))}", end="", flush=True)
    print(flush=True)
    return latents


def run_preview(model, experts, scheduler, embed, neg, shape, step, train_expert_now):
    was_training = model.training
    for m in experts.models.values():
        m.eval()

    actual_seed = PREVIEW_SEED if PREVIEW_SEED > 0 else (SEED if SEED > 0 else random.randint(1, 2147483647))
    print("  ↳ " + t("Preview seed used: {seed}", seed=actual_seed))

    turbo = None
    if PREVIEW_TURBO:
        try:
            turbo = Turbo.attach(experts)
            print("  ↳ " + t("Turbo preview (lightx2v, strength {s:g}): {n} steps, CFG {h:g}/{l:g}.",
                             s=TURBO_STRENGTH, n=PREVIEW_STEPS, h=PREVIEW_CFG_HIGH, l=PREVIEW_CFG), flush=True)
        except Exception as e:
            # Sin conexión la primera vez, por ejemplo: preview normal.
            print("  ↳ [!] " + t("Turbo LoRA not available ({error}): normal preview.", error=e), flush=True)

    stage = "sampling"
    try:
        with torch.no_grad():
            g = torch.Generator(device="cuda").manual_seed(actual_seed)
            # Vídeo: un fotograma latente más al principio, y sus 4 fotogramas fuera al decodificar. Con
            # los expertos en NF4 el primero sale lleno de bloques y destellos (también con WanPipeline,
            # sin LoRA, con el VAE en FP32 y con shift 12); desde el segundo, limpio. Es lo que hace
            # --trim-first-frames de mlx-video con Wan 14B cuantizado.
            trim = 4 if shape[0] > 1 else 0
            gen_shape = (shape[0] + trim // 4, *shape[1:])
            if turbo:
                latents = denoise_turbo(experts, embed, neg, gen_shape, g)
                Turbo.detach(turbo)
                turbo = None
            else:
                latents = denoise(experts, scheduler, embed, neg, gen_shape, g)
            stage = "VAE decode"
            # Con el experto en la GPU (~8 GB) el VAE no cabe al decodificar varios fotogramas,
            # ni por mosaicos. Una imagen sí cabe y se ahorra el ir y venir del experto.
            if shape[0] > 1:
                print("  ↳ " + t("Decoding {n} frames...", n=(shape[0] - 1) * 4 + 1), flush=True)
                experts.release()

            vae = VaeHolder.get().to("cuda")
            mean, std = wan.latent_stats(vae, "cuda")
            lat = (latents * std + mean).to(vae.dtype)
            try:
                video = vae.decode(lat, return_dict=False)[0]
            except torch.OutOfMemoryError:
                # Con el entrenamiento cargado puede no caber entero: por mosaicos usa mucha menos VRAM,
                # a cambio de alguna marca leve en las uniones. Sigue así el resto del run.
                print("  ↳ " + t("Low VRAM: tiled VAE decode for previews"))
                torch.cuda.empty_cache()
                vae.enable_tiling()
                video = vae.decode(lat, return_dict=False)[0]
            frames = ((video.float() / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 3, 0).cpu().numpy() * 255).astype("uint8")
            frames = frames[trim:]
            vae.to("cpu")

        if frames.shape[0] == 1:
            from PIL import Image
            out = os.path.join(OUTPUT_DIR, preview_prompts.preview_name(step, PREVIEW_NOW["index"]))
            preview_prompts.save_png(frames[0], out, PREVIEW_NOW["prompt"])
        else:
            out = wan.write_video(frames, os.path.join(OUTPUT_DIR, preview_prompts.preview_name(step, PREVIEW_NOW["index"], ".mp4")))
            preview_prompts.save_sidecar(out, PREVIEW_NOW["prompt"])
        print("  ↳ " + t("Preview saved to: {path}", path=out))
    except torch.OutOfMemoryError:
        # Una preview que no cabe no debe parar el entrenamiento.
        print("  ↳ [!] " + t("Out of VRAM in the preview ({stage}, {f} frames at {w}x{h}): skipped. Lower Preview Frames or Preview Size.",
                             stage=stage, f=(shape[0] - 1) * 4 + 1, w=shape[2] * 8, h=shape[1] * 8), flush=True)
        if VaeHolder.vae is not None:
            VaeHolder.vae.to("cpu")
    finally:
        if turbo:
            Turbo.detach(turbo)  # la preview falló a medias: el entrenamiento sigue sin lightx2v
        # Vuelve a la GPU el experto con el que sigue el entrenamiento.
        experts.use(train_expert_now)
        for e, m in experts.models.items():
            if e in TRAINED:
                m.train(was_training)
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
    Ajustes en caliente: si train_settings_wan22.json ha cambiado (la GUI lo reescribe con
    Save JSON aunque el entrenamiento esté en marcha), aplica la lista de abajo en el
    paso siguiente. El coste por paso es un getmtime. Experto, rank, alpha, batch, resolución
    y carpetas se fijan al arrancar y siguen necesitando Stop -> Resume.
    """
    global _live_mtime, TOTAL_STEPS, SAVE_EVERY, LR, MAX_GRAD_NORM
    global PREVIEW_EVERY, PREVIEW_STEPS, PREVIEW_CFG, PREVIEW_CFG_HIGH, PREVIEW_FRAMES, PREVIEW_SIZE, PREVIEW_WIDTH, PREVIEW_HEIGHT
    global PREVIEW_CAPTION_MODE, PREVIEW_CUSTOM_PROMPT, PREVIEW_SEED, PREVIEW_TURBO, TURBO_STRENGTH

    try:
        mtime = os.path.getmtime(CONFIG_PATH)
    except OSError:
        return []
    if _live_mtime is None or mtime == _live_mtime:
        # La primera llamada solo memoriza la fecha: el guardado previo al lanzamiento no es un cambio.
        _live_mtime = _live_mtime or mtime
        return []

    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return []  # guardado a medias: se vuelve a intentar en el paso siguiente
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
    PREVIEW_CFG_HIGH      = fresh("preview_cfg_high",      float, PREVIEW_CFG_HIGH)
    PREVIEW_FRAMES        = fresh("preview_frames",        lambda v: wan.valid_frames(int(v)), PREVIEW_FRAMES)
    PREVIEW_TURBO         = fresh("preview_turbo",         bool,  PREVIEW_TURBO)
    TURBO_STRENGTH        = fresh("turbo_lora_strength",   float, TURBO_STRENGTH)
    PREVIEW_SIZE          = fresh("preview_size",          int,   PREVIEW_SIZE)
    PREVIEW_WIDTH         = fresh("preview_width",         int,   PREVIEW_WIDTH)
    PREVIEW_HEIGHT        = fresh("preview_height",        int,   PREVIEW_HEIGHT)
    PREVIEW_CAPTION_MODE  = fresh("preview_caption_mode",  str,   PREVIEW_CAPTION_MODE)
    PREVIEW_CUSTOM_PROMPT = fresh("preview_custom_prompt", lambda v: str(v).strip(), PREVIEW_CUSTOM_PROMPT)
    PREVIEW_SEED          = fresh("preview_seed",          int,   PREVIEW_SEED)
    preview_prompts.live_update(PREVIEW_PROMPTS, raw, changes)
    return changes


# Expertos que se entrenan en este run: los del checkpoint al reanudar, si no los de Train Expert.
TRAINED = []


def read_resume_lora(expert_dir):
    """(capas, rank, alpha, extra) del LoRA o LoKr guardado en expert_dir, o None si no hay."""
    lora_weights = os.path.join(expert_dir, "adapter_model.safetensors")
    lokr_weights = os.path.join(expert_dir, lora_options.LOKR_WEIGHTS)
    if USE_LOKR and os.path.exists(lokr_weights):
        with safe_open(lokr_weights, framework="pt", device="cpu") as f:
            targets = sorted({k.rsplit(".", 1)[0] for k in f.keys()})
        with open(os.path.join(expert_dir, lora_options.LOKR_CONFIG), "r", encoding="utf-8") as f:
            saved_cfg = json.load(f)
        return targets, saved_cfg["r"], saved_cfg["lora_alpha"], saved_cfg
    if not USE_LOKR and os.path.exists(lora_weights):
        with safe_open(lora_weights, framework="pt", device="cpu") as f:
            targets = sorted({k.split(".lora_")[0].replace("base_model.model.", "", 1) for k in f.keys()})
        with open(os.path.join(expert_dir, "adapter_config.json"), "r", encoding="utf-8") as f:
            saved_cfg = json.load(f)
        return targets, saved_cfg["r"], saved_cfg["lora_alpha"], saved_cfg
    return None


def train_wan22():
    global LORA_RANK, LORA_ALPHA, USE_RSLORA, USE_LORAPLUS, LORAPLUS_RATIO, USE_LOKR, LOKR_FACTOR, USE_DORA  # al reanudar se toman del checkpoint (el alpha se exporta con el LoRA)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    if not os.path.exists(CACHE_DIR) or not any(f.endswith("_latent.pt") for f in os.listdir(CACHE_DIR)):
        print("\n[!] ERROR: " + t("Cache directory '{path}' is empty or does not exist.", path=CACHE_DIR))
        print("[!] " + t("Please run Pre-Cache first!"))
        sys.exit(2)  # la GUI muestra este código como "falta la pre-caché"

    # Reanudar es continuar EL MISMO entrenamiento: expertos, método, capas, rank y alpha salen del
    # checkpoint, no de la GUI. Si se construyera con otros, el optimizador no encajaría.
    resuming = os.path.exists(STEP_FILE) and os.path.exists(EXPERTS_FILE)
    if resuming:
        with open(EXPERTS_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        wanted = ["high", "low"] if TRAIN_EXPERT == "both" else [TRAIN_EXPERT]
        if saved["experts"] != wanted:
            print("\n[!] " + t("Resuming with the checkpoint's experts: {e} (settings ask for {e2}; they apply to new trainings).",
                              e="+".join(saved["experts"]), e2="+".join(wanted)))
        if saved["lokr"] != USE_LOKR:
            print("\n[!] " + t("Resuming with the checkpoint's method: {m} (settings ask for {m2}; it applies to new trainings).",
                              m="LoKr" if saved["lokr"] else "LoRA", m2="LoKr" if USE_LOKR else "LoRA"))
        TRAINED[:] = saved["experts"]
        USE_LOKR = saved["lokr"]
    else:
        TRAINED[:] = ["high", "low"] if TRAIN_EXPERT == "both" else [TRAIN_EXPERT]
    if USE_LOKR:
        USE_RSLORA = USE_LORAPLUS = USE_DORA = False

    wan.ensure_base(MODEL_ID)
    for e in TRAINED:
        wan.ensure_expert(MODEL_ID, e)

    # En Windows el driver de NVIDIA no da "out of memory": cuando la VRAM se llena pasa a la RAM
    # compartida y cada paso tarda 30 veces más sin avisar (un clip de 33 fotogramas a 480p en 16 GB:
    # 544 s en vez de ~30). Con el asignador limitado a la VRAM libre, una muestra que no cabe da
    # OutOfMemoryError al momento y el bucle la aparta (ver más abajo).
    # Con VRAM Profile el tope es el de la tarjeta simulada, descontando lo que ya usan las demás aplicaciones.
    card_gb, usable_gb = block_swap.apply_vram_profile(SWAP_CFG.vram_profile, log=print, t=t)

    experts = Experts()
    lora_models = {}
    for e in TRAINED:
        print(t("Loading {name}...", name=f"Wan 2.2 Transformer ({'high' if e == 'high' else 'low'} noise, NF4)"))
        t0 = time.time()
        # Los bloques quedan mapeados a sus part_XX: el plan sube después los que caben.
        transformer = lora_options.to_compute_dtype(wan.load_expert(MODEL_ID, e, "cuda", mmap_blocks=True), COMPUTE_DTYPE)
        print(t("Transformer loaded in {s:.1f}s.", s=time.time() - t0), flush=True)

        # Checkpoint reentrante en dos mitades por bloque (ver wan.split_block_checkpoint): guarda la entrada
        # de cada mitad con save_for_backward, que es lo que save_on_cpu manda a la RAM con Activation
        # Offload. Necesita que la entrada de los bloques pida gradiente.
        transformer.enable_gradient_checkpointing(gradient_checkpointing_func=wan.split_block_checkpoint)
        transformer.patch_embedding.register_forward_hook(lambda m, i, o: o.requires_grad_(True))

        # "blocks" deja intactas las capas de entrada/salida, del timestep y del texto:
        # no hacen falta para una cara o un estilo y así el LoRA combina mejor con otros.
        target_modules = [name for name, m in transformer.named_modules() if wan.is_lora_target(name, m, LORA_TARGETS)]

        expert_dir = os.path.join(RESUME_DIR, e)
        saved = read_resume_lora(expert_dir) if resuming else None
        if saved:
            s_targets, s_rank, s_alpha, s_cfg = saved
            if (len(s_targets), s_rank, s_alpha) != (len(target_modules), LORA_RANK, LORA_ALPHA):
                print("\n[!] " + t("Resuming with the checkpoint's LoRA: {n} layers, rank {r}, alpha {a} "
                                  "(settings ask for {n2} layers, rank {r2}, alpha {a2}; they apply to new trainings).",
                                  n=len(s_targets), r=s_rank, a=s_alpha, n2=len(target_modules), r2=LORA_RANK, a2=LORA_ALPHA))
            target_modules, LORA_RANK, LORA_ALPHA = s_targets, s_rank, s_alpha
            if USE_LOKR:
                LOKR_FACTOR = s_cfg["lokr_factor"]
            else:
                # rsLoRA lo guarda PEFT en adapter_config.json; LoRA+ va en lora_options.json.
                opts_file = os.path.join(RESUME_DIR, "lora_options.json")
                opts = {}
                if os.path.exists(opts_file):
                    with open(opts_file, "r", encoding="utf-8") as f:
                        opts = json.load(f)
                saved_opts = (bool(s_cfg.get("use_rslora", False)), bool(opts.get("use_loraplus", False)),
                              float(opts.get("loraplus_ratio", LORAPLUS_RATIO)))
                if saved_opts[:2] != (USE_RSLORA, USE_LORAPLUS):
                    print("\n[!] " + t("Resuming with the checkpoint's options: rsLoRA {a}, LoRA+ {b} "
                                      "(settings ask for rsLoRA {a2}, LoRA+ {b2}; they apply to new trainings).",
                                      a=saved_opts[0], b=saved_opts[1], a2=USE_RSLORA, b2=USE_LORAPLUS))
                USE_RSLORA, USE_LORAPLUS, LORAPLUS_RATIO = saved_opts
                # DoRA también lo guarda PEFT en adapter_config.json; el checkpoint manda, como con rsLoRA.
                saved_dora = bool(s_cfg.get("use_dora", False))
                if saved_dora != USE_DORA:
                    print("\n[!] " + t("Resuming with the checkpoint's DoRA: {a} (settings ask for {b}; it applies to new trainings).",
                                      a=saved_dora, b=USE_DORA))
                USE_DORA = saved_dora
        print(t("Target LoRA layers: {n} ({kind})", n=len(target_modules), kind=LORA_TARGETS))

        if USE_LOKR:
            model = lora_options.LoKrModel(transformer, target_modules, LORA_RANK, LORA_ALPHA, LOKR_FACTOR)
        else:
            lora_config = LoraConfig(
                r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                target_modules=target_modules, use_dora=USE_DORA, init_lora_weights=True, use_rslora=USE_RSLORA
            )
            if USE_DORA:
                # La magnitud inicial descomprime cada peso NF4: con los bloques aún en el fichero, se sube a la
                # GPU solo para eso (y sin la copia profunda de PEFT).
                block_swap.patch_peft_dora_init(len(target_modules))
            model = get_peft_model(transformer, lora_config)
            if USE_DORA:
                lora_options.attach_dora_norms(model, wan.nf4_dir(MODEL_ID, e), DORA_NORMFIX, repo_id=wan.NF4_REPO_ID, root=MODEL_ID)
        # LoRA y estados del optimizador en FP32: en 8/16 bits se pierde el detalle fino (caras).
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        # El LoRA de las capas con el peso aún en el fichero se creó en la CPU: a la GPU, sin subir los bloques.
        block_swap.to_device_except_nf4(model, "cuda")
        model.print_trainable_parameters()
        lora_models[e] = model
        experts.models[e] = model

    # Para las previews hace falta también el experto que no se entrena (sin LoRA). Solo se usa si
    # ya está convertido: convertirlo son otros ~57 GB de descarga.
    other = "high" if TRAINED == ["low"] else "low" if TRAINED == ["high"] else None
    preview_note = None
    if other and PREVIEW_EVERY > 0:
        if wan.expert_ready(MODEL_ID, other):
            print(t("Loading {name}...", name=f"Wan 2.2 Transformer ({other} noise, NF4, previews)"))
            experts.models[other] = lora_options.to_compute_dtype(
                wan.load_expert(MODEL_ID, other, "cuda", mmap_blocks=True), COMPUTE_DTYPE).eval()
        else:
            preview_note = t("The {other} noise expert is not converted: previews use the trained expert for every step "
                             "(rougher than the final result in ComfyUI).", other=other)
            print("[PREVIEW] " + preview_note)

    current = TRAINED[0]

    scheduler = UniPCMultistepScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")

    named = [(n, p) for e in TRAINED for n, p in lora_models[e].named_parameters() if p.requires_grad]
    trainable = [p for _, p in named]
    # LoRA+: lora_B en su propio grupo, con el LR multiplicado (lr_mult se aplica en cada paso).
    if USE_LORAPLUS:
        optimizer = lora_options.make_optimizer(lora_options.loraplus_groups(named, LORAPLUS_RATIO), lr=LR, weight_decay=WEIGHT_DECAY, kind=OPTIMIZER, warmup=WARMUP_STEPS, default="adamw")
    else:
        optimizer = lora_options.make_optimizer(trainable, lr=LR, weight_decay=WEIGHT_DECAY, kind=OPTIMIZER, warmup=WARMUP_STEPS, default="adamw")
    scaler = lora_options.grad_scaler(PRECISION)   # FP16: loss escalada; BF16: no hace nada

    # New LR curve on resume (issue 88): al reanudar, la curva puede empezar de nuevo en ese paso.
    LR_CURVE = lora_options.LrCurve(OUTPUT_DIR, cfg.get("lr_new_curve", False))
    def lr_at(step):
        return LR * LR_CURVE.factor(LR_SCHEDULER, step, TOTAL_STEPS, WARMUP_STEPS, MIN_LR_RATIO, LR_CYCLES, LR)

    start_step = 0
    if resuming and os.path.exists(OPT_FILE):
        print("=" * 65)
        print(t("Checkpoint detected! Restoring state..."))
        try:
            with open(STEP_FILE, "r", encoding="utf-8") as f:
                start_step = int(f.read().strip())
            for e in TRAINED:
                d = os.path.join(RESUME_DIR, e)
                with open(os.path.join(d, lora_options.LOKR_WEIGHTS if USE_LOKR else "adapter_model.safetensors"), "rb") as f:
                    saved_sd = load(f.read())
                if USE_LOKR:
                    lora_models[e].load_lokr_state_dict(saved_sd)
                else:
                    set_peft_model_state_dict(lora_models[e], {k: v.float() for k, v in saved_sd.items()})
            optimizer.load_state_dict(torch.load(OPT_FILE, weights_only=False))
            # load_state_dict deja cada estado en el dispositivo de su parámetro, y con Both el experto
            # que espera está en la RAM. Todo a la GPU, como cuando AdamW lo crea en el primer paso:
            # si no, al subir ese experto sus pesos están en cuda y sus estados en cpu.
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v) and k != "step":
                        state[k] = v.to("cuda")
            print(t("Resuming training from step {n}...", n=start_step))
        except Exception as e:
            print("[!] " + t("Warning reading checkpoint: {error}", error=e))
            start_step = 0
        print("=" * 65)

    last_step_executed = start_step

    stop_state = {"requested": False, "saving": False, "sig": None, "last_saved": None}

    def save_checkpoint_now(current_s):
        if current_s <= 0:
            return
        stop_state["saving"] = True
        try:
            print("\n" + t("Saving checkpoint state at step {n}...", n=current_s), flush=True)
            for e in TRAINED:
                d = os.path.join(RESUME_DIR, e)
                os.makedirs(d, exist_ok=True)
                lora_models[e].save_pretrained(d)
                # Solo puede quedar uno: los pesos del otro método serían de un entrenamiento anterior.
                stale = os.path.join(d, "adapter_model.safetensors" if USE_LOKR else lora_options.LOKR_WEIGHTS)
                if os.path.exists(stale):
                    os.remove(stale)
            with open(os.path.join(RESUME_DIR, "lora_options.json"), "w", encoding="utf-8") as f:
                json.dump({"use_loraplus": USE_LORAPLUS, "loraplus_ratio": LORAPLUS_RATIO}, f)
            with open(EXPERTS_FILE, "w", encoding="utf-8") as f:
                json.dump({"experts": TRAINED, "lokr": USE_LOKR}, f)
            torch.save(optimizer.state_dict(), OPT_FILE)
            with open(STEP_FILE, "w", encoding="utf-8") as f:
                f.write(str(current_s))
            for e in TRAINED:
                ckpt = os.path.join(OUTPUT_DIR, f"Wan22_{EXPERT_LABEL[e]}_LoRA_step_{current_s}.safetensors")
                _export_lora(lora_models[e], ckpt, current_s, e)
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

    for e in TRAINED:
        lora_models[e].train()
    optimizer.zero_grad(set_to_none=True)

    pin = torch.cuda.is_available()

    def load_tensor(path):
        t_ = torch.load(path, weights_only=True).to(COMPUTE_DTYPE)
        return t_.pin_memory() if pin else t_

    cache_data, buckets = {}, defaultdict(list)
    for f in os.listdir(CACHE_DIR):
        if not f.endswith("_latent.pt"):
            continue
        nombre = f.replace("_latent.pt", "")
        if not os.path.exists(f"{CACHE_DIR}/{nombre}_embed.pt"):
            continue
        cache_data[nombre] = {"lat": load_tensor(f"{CACHE_DIR}/{f}"), "emb": load_tensor(f"{CACHE_DIR}/{nombre}_embed.pt")}
        buckets[tuple(cache_data[nombre]["lat"].shape[2:])].append(nombre)

    # Custom Prompts: los embeddings se releen cuando el servidor los recodifica en CPU.
    custom = preview_prompts.Embeds(CACHE_DIR, lambda slot: {"emb": load_tensor(custom.path(slot))})
    custom.refresh(PREVIEW_PROMPTS)
    check_custom_prompt(custom)

    neg = load_tensor(f"{CACHE_DIR}/_neg_embed.pt")

    all_preview_names = sorted(k for k in cache_data.keys() if not cache_names.is_reserved(k))
    n_video = sum(1 for k in all_preview_names if cache_data[k]["lat"].shape[2] > 1)

    def get_preview_sample(step):
        if PREVIEW_CAPTION_MODE == "random":
            return random.choice(all_preview_names)
        elif PREVIEW_CAPTION_MODE == "rotate4":
            idx = (step // max(1, PREVIEW_EVERY)) % min(4, len(all_preview_names))
            return all_preview_names[idx]
        else:
            return all_preview_names[0]

    # Block swap: cuántos bloques del experto en uso caben residentes. Lo que no son bloques de los expertos, su
    # LoRA y el optimizador viven en la GPU; las activaciones dependen de los tokens del paso más grande.
    max_tokens = max(v["lat"].shape[2] * v["lat"].shape[3] * v["lat"].shape[4] // 4 for v in cache_data.values())
    act_gb = ACT_GB_BASE + max_tokens * ACT_GB_PER_TOKEN + (DORA_EXTRA_GB if USE_DORA else 0.0)
    swap = block_swap.setup(list(experts.models[current].get_base_model().blocks
                                 if hasattr(experts.models[current], "get_base_model") else experts.models[current].blocks),
                            [lora_models[e] for e in TRAINED], card_gb, usable_gb, act_gb,
                            resident_blocks=SWAP_CFG.resident_blocks, park=SWAP_CFG.park_mode,
                            ram_limit_gb=SWAP_CFG.ram_limit_gb, ram_reserve_gb=SWAP_CFG.ram_reserve_gb,
                            dora=USE_DORA, dora_margin_gb=0.0, log=print, t=t)
    experts.swaps[current] = swap
    for e, m in experts.models.items():
        if e == current:
            continue
        # Los demás expertos con los mismos residentes, que esperan fuera de la GPU hasta que se usen.
        swap.suspend()
        base = m.get_base_model() if hasattr(m, "get_base_model") else m
        experts.swaps[e] = block_swap.BlockSwap(list(base.blocks), swap.resident, pin=True, log=print,
                                                park=SWAP_CFG.park_mode, ram_reserve_gb=SWAP_CFG.ram_reserve_gb,
                                                ram_limit_gb=SWAP_CFG.ram_limit_gb)
        experts.swaps[e].suspend()
        swap.resume(keep=True)
    experts.on_gpu = current
    block_swap.ACTIVE_SWAP = swap
    torch.cuda.synchronize()
    print(f"VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    share = high_share()
    if len(TRAINED) == 2:
        print(t("Both experts: {p:.0f}% of the steps go to the high noise one (shift {s:g}).", p=share * 100, s=TRAIN_SHIFT))

    running_loss, t_step_avg, grad_norm = 0.0, 0.0, 0.0
    print("\n" + t("STARTING TRAINING! {n} {kind} in {b} buckets.", n=len(all_preview_names),
                   kind=f"{t('samples')} ({len(all_preview_names) - n_video} {t('images')}, {n_video} {t('videos')})", b=len(buckets)))

    reload_live_settings()
    metrics = training_metrics.MetricsLog(OUTPUT_DIR, start_step)
    sampler = dataset_sampler.BucketEpochSampler(buckets, BATCH_SIZE, seed=SEED)
    step = start_step
    try:
        # while y no range(): TOTAL_STEPS puede cambiar en caliente, en ambos sentidos.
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

            # Cada grupo de acumulación es de un solo experto: el optimizador se aplica sobre gradientes
            # de un mismo modelo y el intercambio de GPU se paga una vez por grupo.
            if (step - 1) % GRAD_ACCUM_STEPS == 0 and len(TRAINED) == 2:
                current = "high" if random.random() < share else "low"
            model = experts.use(current)

            size, names = sampler.next_batch(step=step - 1)
            latents = torch.cat([cache_data[n]["lat"] for n in names]).to("cuda", non_blocking=True).float()
            embeds = torch.stack([pad_text(cache_data[n]["emb"]) for n in names]).to("cuda", non_blocking=True)

            sigma = sample_sigma(len(names), current, "cuda")
            noise = torch.randn_like(latents)
            t_exp = sigma.view(-1, 1, 1, 1, 1)

            noisy = ((1 - t_exp) * latents + t_exp * noise).to(COMPUTE_DTYPE)
            target = noise - latents

            try:
                with (block_swap.SaveOnCpu() if ACTIVATION_OFFLOAD else block_swap._null()):
                    pred = predict(model, noisy, sigma, embeds)

                loss = F.mse_loss(pred.float(), target) / GRAD_ACCUM_STEPS
                scaler.scale(loss).backward()
            except torch.OutOfMemoryError:
                pred = loss = None
                # Con block swap, primero se aparcan 2 bloques más y el paso se repite (como MiniMax-H3).
                if block_swap.oom_recover(experts.swaps.get(current), optimizer, step, log=print, t=t):
                    # Los demás expertos, con los mismos residentes: si no, al usarlos volvería a faltar.
                    for e_, sw_ in experts.swaps.items():
                        if e_ != current:
                            sw_.limit_resident(experts.swaps[current].resident)
                    step -= 1
                    continue
                # El tamaño de este bucket no cabe: se aparta y el paso se repite con otro. Se tiran los
                # gradientes que llevaba acumulados el grupo.
                optimizer.zero_grad(set_to_none=True)
                free_vram()
                f_, h_, w_ = size
                print("\n[!] " + t("Out of VRAM with {n} samples of {f} frames at {w}x{h}: they are left out of this training. "
                                  "Lower Max Frames or the resolution in Pre-Cache, or turn on Activation Offload.",
                                  n=len(buckets[size]), f=(f_ - 1) * 4 + 1, w=w_ * wan.SPATIAL, h=h_ * wan.SPATIAL))
                del buckets[size]
                try:
                    sampler.drop_bucket(size)
                except ValueError:
                    print("[!] " + t("No sample fits in VRAM."))
                    sys.exit(1)
                step -= 1
                continue
            step_loss = loss.item() * GRAD_ACCUM_STEPS
            running_loss += step_loss
            del pred, loss, noisy, target, latents, noise

            # La norma solo existe al aplicar el optimizador: entre medias se muestra la última.
            if step % GRAD_ACCUM_STEPS == 0:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_([p for p in trainable if p.grad is not None], MAX_GRAD_NORM).item()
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
                f"{STEP_WORD} {step:4d}/{TOTAL_STEPS} [{barra}] {pct*100:5.1f}% | {current} | "
                f"Loss {avg_loss:.4f} | gnorm {grad_norm:.3f} | "
                f"lr {lora_options.shown_lr(optimizer, lr_at(step)):.2e} | {t_step_avg:.2f}s/it | ETA {eta}"
            )
            print(f"\r{progress_line}", end="", flush=True)
            metrics.log(step, step_loss, lora_options.shown_lr(optimizer, lr_at(step)), grad_norm, t_step, TOTAL_STEPS)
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
                    if preview_slot is None:
                        p_name = get_preview_sample(step)
                        preview_text = preview_prompts.dataset_caption(cfg, p_name, TRIGGER_WORD)
                    else:
                        cache_data["_custom"] = custom.items[preview_slot]
                        p_name = "_custom"
                        preview_text = preview_prompts.custom_text(CACHE_DIR, preview_slot)
                    PREVIEW_NOW.update(index=preview_index, prompt=preview_text)
                    # El prompt manual no tiene muestra: la preview usa el tamaño de la primera del dataset.
                    ref = cache_data[p_name if p_name != "_custom" else all_preview_names[0]]["lat"]
                    print(f"\n  [Preview] {t('Mode')}: {PREVIEW_CAPTION_MODE} | {t('Sample')}: {p_name} | {t('Frames')}: {PREVIEW_FRAMES}")
                    if preview_note:
                        print("  ↳ " + preview_note)
                    H, W = ref.shape[3], ref.shape[4]
                    if PREVIEW_WIDTH > 0 and PREVIEW_HEIGHT > 0:
                        # Lados explícitos en píxeles: latente 8x y parches 2x2 (16 px).
                        H = max(2, round(PREVIEW_HEIGHT / 8 / 2) * 2)
                        W = max(2, round(PREVIEW_WIDTH / 8 / 2) * 2)
                    elif PREVIEW_SIZE > 0:
                        s = PREVIEW_SIZE / 8 / math.sqrt(H * W)
                        H, W = max(2, round(H * s / 2) * 2), max(2, round(W * s / 2) * 2)
                    if PREVIEW_FRAMES > 1 and H * W * 64 > MAX_VIDEO_PREVIEW_PIXELS:
                        # Vídeo: como mucho 0,5 MP, con la misma forma. Más tarda mucho más (cada fotograma
                        # latente suma tokens y la atención crece más que en proporción) y no enseña más del
                        # parecido ni del movimiento. Las imágenes se quedan con Preview Size.
                        s = math.sqrt(MAX_VIDEO_PREVIEW_PIXELS / (H * W * 64))
                        H, W = max(2, int(H * s / 2) * 2), max(2, int(W * s / 2) * 2)
                        print("  ↳ " + t("Video preview limited to {w}x{h} (0.5 MP): it takes much longer at Preview Size.",
                                         w=W * 8, h=H * 8), flush=True)
                    shape = ((PREVIEW_FRAMES - 1) // 4 + 1, H, W)
                    run_preview(model, experts, scheduler, cache_data[p_name]["emb"], neg, shape, step, current)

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
    print(block_swap.peak_report(t))
    stop_state["saving"] = True
    try:
        for e in TRAINED:
            final = os.path.join(OUTPUT_DIR, f"Wan22_{EXPERT_LABEL[e]}_FINAL_LoRA.safetensors")
            _export_lora(lora_models[e], final, min(last_step_executed, TOTAL_STEPS), e)
            print("✓ " + t("Final LoRA saved to: {path}", path=final), flush=True)
    finally:
        stop_state["saving"] = False
    metrics.close()
    if stop_state["requested"]:
        sys.stdout.flush()
        sys.stderr.flush()
        if __name__ == "__main__":
            os._exit(0)
        return


if __name__ == "__main__":
    try:
        train_wan22()
    except KeyboardInterrupt:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
