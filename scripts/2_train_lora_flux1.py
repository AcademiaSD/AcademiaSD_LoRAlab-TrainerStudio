# -*- coding: utf-8 -*-
"""
2_train_lora_flux1.py — Entrenamiento LoRA para FLUX.1 Dev (Transformer NF4)
LoRA training for FLUX.1 Dev (NF4 Transformer)

Se entrena sobre FLUX.1 [dev]. El LoRA se exporta en formato diffusers, el que carga ComfyUI.

Lee configuración desde train_settings_flux1.json si existe.
Reads configuration from train_settings_flux1.json if present.
"""
import os
import gc
import math
import time
import random
import json
import signal
import sys
import logging
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel
from diffusers.pipelines.flux.pipeline_flux import calculate_shift
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import save_file, load, load_file
from bitsandbytes.functional import QuantState
from bitsandbytes.nn import Linear4bit, Params4bit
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
import block_swap
import dataset_sampler
import preview_progress

# La GUI busca "<Paso> N/Total" en la consola para saber por qué paso va.
STEP_WORD = t("Step")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# NF4 de diffusers, sin acceso restringido. Fijado a un commit: el repo no es nuestro.
HF_REPO_ID = "diffusers/FLUX.1-dev-bnb-4bit"
HF_REVISION = "27114c0933fb58aea21f707e113c25e8c6558487"

DEFAULTS = {
    "model_id": "Models/FLUX.1-Dev_NF4",
    "cache_dir": "./Cache_Data/cached_data_flux1",
    "output_dir": "./Outputs/flux1_lora_output",
    "total_steps": 800,
    "batch_size": 1,
    "grad_accum_steps": 4,
    "lr": 3e-4,
    "min_lr_ratio": 0.1,
    "warmup_steps": 100,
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
    "train_guidance": 1.0,
    "preview_every": 0,
    "preview_steps": 28,
    "preview_cfg": 3.5,
    "preview_size": 0,
    "preview_width": 0,
    "preview_height": 0,
    "preview_caption_mode": "random",
    "preview_custom_prompt": "",
    "project_name": "",
    "trigger_word": "",
    # Memoria (como FLUX.2 Klein 9B): VRAM Profile, Resident Blocks, Block Swap Storage y RAM Limit;
    # sus valores por defecto están en block_swap.SETTINGS_DEFAULTS.
}

CONFIG_PATH = os.environ.get("LORALAB_TRAIN_CONFIG") or "settings/train_settings_flux1.json"

if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
        cfg = settings_limits.check(cfg)
    print("[OK] " + t("Configuration loaded from {path}", path=CONFIG_PATH))
else:
    cfg = {}
    print("[!] " + t("{path} not found, using default values.", path=CONFIG_PATH))

MODEL_ID          = str(resolve_model_dir(cfg.get("model_id"), DEFAULTS["model_id"]))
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
# Valor de la entrada de guía de FLUX.1 dev durante el entrenamiento (ver predict).
TRAIN_GUIDANCE    = float(cfg.get("train_guidance", DEFAULTS["train_guidance"]))
PREVIEW_EVERY     = int(cfg.get("preview_every", DEFAULTS["preview_every"]) or 0)   # null (campo vacío) = 0, sin previews
PREVIEW_STEPS     = cfg.get("preview_steps",     DEFAULTS["preview_steps"])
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

CACHE_DIR = str(resolve_cache_dir(f"./cached_data_flux1_{PROJECT_NAME}" if PROJECT_NAME else cfg.get("cache_dir"), DEFAULTS["cache_dir"]))
OUTPUT_DIR = str(resolve_output_dir(f"./flux1_lora_output_{PROJECT_NAME}" if PROJECT_NAME else cfg.get("output_dir"), DEFAULTS["output_dir"]))

print(f"  {t('Model ID'):<22}: {MODEL_ID}")
print(f"  {t('Project Name'):<22}: {PROJECT_NAME if PROJECT_NAME else t('(Default)')}")
print(f"  {t('Trigger Word'):<22}: {TRIGGER_WORD}")
print(f"  {t('Cache Dir'):<22}: {CACHE_DIR}")
print(f"  {t('Output Dir'):<22}: {OUTPUT_DIR}")
print(f"  {t('Total Steps'):<22}: {TOTAL_STEPS}")
print(f"  {t('Learning Rate'):<22}: {LR}")
print(f"  {t('LR Scheduler'):<22}: {lora_options.lr_scheduler_label(LR_SCHEDULER, WARMUP_STEPS, LR_CYCLES)}")
print(f"  {'LoRA Rank/Alpha':<22}: {LORA_RANK}/{LORA_ALPHA}")
print(f"  {'rsLoRA / LoRA+':<22}: {'on' if USE_RSLORA else 'off'} / {f'x{LORAPLUS_RATIO:g}' if USE_LORAPLUS else 'off'}")
print(f"  {'LoKr':<22}: {f'factor {LOKR_FACTOR}' if USE_LOKR else 'off'}")
print(f"  {'DoRA':<22}: {('on, NormFix' if DORA_NORMFIX else 'on') if USE_DORA else 'off'}")
SWAP_CFG = block_swap.settings(cfg)
print(f"  {'VRAM Profile':<22}: {block_swap.describe(SWAP_CFG)}")
print(f"  {'Precision':<22}: {PRECISION.upper()}{' (auto)' if PRECISION_CFG not in ('bf16', 'fp16') else ''}")
print(f"  {t('LoRA Targets'):<22}: {LORA_TARGETS}")
print(f"  {'Batch / Grad Accum':<22}: {BATCH_SIZE}/{GRAD_ACCUM_STEPS}")
print(f"  {'Timesteps / Guidance':<22}: {TIMESTEP_SAMPLING} / {TRAIN_GUIDANCE}")
print(f"  {t('Preview'):<22}: {t('Mode')}={PREVIEW_CAPTION_MODE} | Prompt='{PREVIEW_CUSTOM_PROMPT}'")
print(f"  {t('Preview Every'):<22}: {PREVIEW_EVERY} | {t('Preview Steps')} {PREVIEW_STEPS} | Guidance {PREVIEW_CFG} | {t('Preview Size')} {PREVIEW_SIZE or t('Training')}")
print(f"  {t('Seed'):<22}: {SEED} ({t('random') if SEED <= 0 else t('fixed')})")
print(f"  {t('Preview Seed'):<22}: {PREVIEW_SEED if PREVIEW_SEED > 0 else t('(uses seed)')}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
RESUME_DIR = os.path.join(OUTPUT_DIR, "resume_checkpoint")
OPT_FILE   = os.path.join(OUTPUT_DIR, "optimizer.pt")
STEP_FILE  = os.path.join(OUTPUT_DIR, "current_step.txt")

if SEED > 0:
    torch.manual_seed(SEED)
    random.seed(SEED)


# Tiempo medio de una ronda de previews, para que el ETA las cuente (issue 107).
PREVIEW_TIMER = preview_progress.Timer()


def free_vram():
    gc.collect()
    torch.cuda.empty_cache()


def get_hf_token():
    if os.path.exists("settings/HF_token.json"):
        try:
            with open("settings/HF_token.json", "r", encoding="utf-8") as f:
                token_data = json.load(f)
                token = token_data.get("token", "").strip()
                if token:
                    print("✓ " + t("Using HF Token"))
                    return token
        except Exception:
            pass
    return None


def enable_hf_file_progress():
    try:
        import tqdm
        import tqdm.auto
        import tqdm.std

        def patch_tqdm(cls):
            orig_init = cls.__init__
            def new_init(self, *args, **kwargs):
                kwargs['disable'] = False
                kwargs['mininterval'] = 0.5
                orig_init(self, *args, **kwargs)
            cls.__init__ = new_init

        patch_tqdm(tqdm.std.tqdm)
        patch_tqdm(tqdm.auto.tqdm)
        if hasattr(tqdm, 'tqdm'):
            patch_tqdm(tqdm.tqdm)

        from huggingface_hub.utils import enable_progress_bars
        enable_progress_bars()
        logging.getLogger("huggingface_hub").setLevel(logging.INFO)
    except Exception:
        pass

    os.environ["TQDM_DISABLE"] = "0"
    os.environ["TQDM_MININTERVAL"] = "0.5"


def ensure_model_downloaded(local_path, repo_id):
    if (os.path.exists(os.path.join(local_path, "transformer", "config.json"))
            and os.path.exists(os.path.join(local_path, "vae", "config.json"))):
        print("[OK] " + t("Local model found at: {path}", path=local_path))
        return local_path

    print("⚠ " + t("Local model not found at: {path}", path=local_path))
    print("  " + t("Downloading from Hugging Face: {repo}", repo=repo_id))

    enable_hf_file_progress()

    from huggingface_hub import snapshot_download

    # El entrenamiento no usa los text encoders: ya está todo en el pre-cache.
    downloaded_path = snapshot_download(
        repo_id=repo_id,
        revision=HF_REVISION,
        local_dir=local_path,
        # False: un token caducado en la caché de Hugging Face haría fallar este repo público.
        token=get_hf_token() or False,
        max_workers=2,
        ignore_patterns=["text_encoder/*", "text_encoder_2/*"],
    )

    print("[OK] " + t("Model downloaded to: {path}", path=downloaded_path))
    return downloaded_path


def sample_sigma(batch_size, image_seq_len, device):
    if TIMESTEP_SAMPLING == "logit_normal":
        u = torch.sigmoid(torch.randn(batch_size, device=device))
    else:
        u = torch.rand(batch_size, device=device)
    # El mismo desplazamiento que la inferencia (el pipeline lo calcula por resolución).
    e_mu = math.exp(calculate_shift(image_seq_len))
    sigma = e_mu / (e_mu + (1.0 / u.clamp(1e-6, 1 - 1e-6) - 1.0))
    return sigma.clamp(1e-4, 1.0 - 1e-4)


def pack_latents(x):
    # Cada parche 2x2 del latente es un token de 64 canales.
    B, C, H, W = x.shape
    return FluxPipeline._pack_latents(x, B, C, H, W)


def unpack_latents(x, H, W):
    B, _, C = x.shape
    x = x.view(B, H // 2, W // 2, C // 4, 2, 2).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(B, C // 4, H, W)


def predict(model, latents, sigma, embeds, H, W, guidance):
    """
    latents ya empaquetados. sigma va de 0 a 1 y guidance es la escala tal cual: el modelo multiplica
    los dos por 1000. FLUX.1 dev aprendió la guía como una entrada más, sin pasada negativa.
    La salida es la velocidad (ruido - x0) en los mismos tokens.
    """
    device, dtype = latents.device, latents.dtype
    return model(
        hidden_states=latents,
        encoder_hidden_states=embeds["t5"],
        pooled_projections=embeds["clip"],
        timestep=sigma,
        img_ids=FluxPipeline._prepare_latent_image_ids(1, H // 2, W // 2, device, dtype),
        txt_ids=torch.zeros(embeds["t5"].shape[1], 3, device=device, dtype=dtype),
        guidance=torch.full((latents.shape[0],), float(guidance), device=device, dtype=dtype),
        return_dict=False,
    )[0]


def load_nf4_transformer(model_dir):
    """
    Construye el Transformer vacío desde transformer/config.json y lo rellena con la
    caché NF4 (weights/ + others.safetensors). No hace falta el Transformer en BF16.
    """
    cache_dir = os.path.join(model_dir, "transformer")
    index_path = os.path.join(cache_dir, "index.json")

    if not os.path.exists(index_path):
        raise FileNotFoundError(t("index.json not found in the NF4 cache: {path}", path=cache_dir))

    with open(index_path, "r", encoding="utf-8") as f:
        index = json.load(f)

    with init_empty_weights():
        transformer = FluxTransformer2DModel.from_config(FluxTransformer2DModel.load_config(cache_dir))

    weights_dir = os.path.join(cache_dir, "weights")

    def set_module(name, module):
        parent_name, _, child_name = name.rpartition(".")
        setattr(transformer.get_submodule(parent_name) if parent_name else transformer, child_name, module)

    for name, info in index["quantized"].items():
        with safe_open(os.path.join(weights_dir, info["file"]), framework="pt", device="cpu") as f:
            weight_data = f.get_tensor("weight")
            bias = f.get_tensor("bias") if info["bias"] else None
            qs_dict = {k[len("quant_state."):]: f.get_tensor(k) for k in f.keys() if k.startswith("quant_state.")}

        weight = Params4bit(weight_data, requires_grad=False, quant_type="nf4", quant_storage=torch.uint8)
        weight.quant_state = QuantState.from_dict(qs_dict, device="cpu")
        weight.bnb_quantized = True

        # En meta: nn.Linear.__init__ reserva y rellena con kaiming una matriz FP32 que se tira enseguida.
        with torch.device("meta"):
            layer = Linear4bit(info["in_features"], info["out_features"], bias=info["bias"], quant_type="nf4", compute_dtype=torch.bfloat16)
        layer.weight = weight
        if bias is not None:
            layer.bias = torch.nn.Parameter(bias, requires_grad=False)
        set_module(name, layer)

    for name, info in index["unquantized"].items():
        with torch.device("meta"):
            layer = torch.nn.Linear(info["in_features"], info["out_features"], bias=info["bias"], dtype=torch.bfloat16)
        layer.load_state_dict(load_file(os.path.join(weights_dir, info["file"])), assign=True)
        layer.requires_grad_(False)
        set_module(name, layer)

    transformer.load_state_dict(load_file(os.path.join(cache_dir, index["others"])), strict=False, assign=True)

    missing = [n for n, t in list(transformer.named_parameters()) + list(transformer.named_buffers()) if t.is_meta]
    if missing:
        raise RuntimeError(t("NF4 cache incomplete: {names}", names=missing[:5]))

    print("[OK] " + t("NF4 layers: {a} | BF16 layers: {b}", a=len(index['quantized']), b=len(index['unquantized'])))
    return transformer


BLOCK_PREFIXES = ("transformer_blocks.", "single_transformer_blocks.")


def load_transformer(model_dir):
    # Sin index.json es el repo de diffusers, ya en NF4; con él, una caché de tools/flux1.
    if os.path.exists(os.path.join(model_dir, "transformer", "index.json")):
        transformer = load_nf4_transformer(model_dir).to("cuda")
    else:
        # Los bloques quedan mapeados a su .safetensors: block_swap.setup sube después los que caben.
        transformer, nq, _ = block_swap.load_bnb_nf4(FluxTransformer2DModel, os.path.join(model_dir, "transformer"),
                                                     BLOCK_PREFIXES, "cuda", torch.bfloat16)
        print("[OK] " + t("NF4 layers: {a} | BF16 layers: {b}", a=nq, b="-"))
    return lora_options.to_compute_dtype(transformer, COMPUTE_DTYPE)


def swap_blocks(transformer):
    """Bloques en el orden en que corren: los 19 dobles y después los 38 simples."""
    return list(transformer.transformer_blocks) + list(transformer.single_transformer_blocks)


# Activaciones del paso (GiB) en función de los tokens (imagen + 512 de T5), con checkpoint reentrante.
ACT_GB_BASE = 0.6
ACT_GB_PER_TOKEN = 0.00045
DORA_EXTRA_GB = 1.8   # medido: el pico sube ~1,7 GB con DoRA (bloques menores que los de Klein)


def build_lora_metadata(step):
    """
    Cabecera del .safetensors: no cambia ningún peso. Claves legibles más la convención
    ss_* de kohya-ss, que es lo que leen CivitAI y los gestores de LoRAs para rellenar la
    ficha. CivitAI saca las palabras de activación de ss_tag_frequency ({carpeta: {tag: veces}}).
    """
    meta = {
        "format": "pt",
        "trained_with": "AcademiaSD LoRAlab FLUX.1 Dev",
        "ss_sd_model_name": "FLUX.1 Dev",
        "ss_base_model_version": "flux1",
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
    meta["ss_output_name"] = PROJECT_NAME or trigger or "flux1_lora"

    # La resolución la fija el pre-caché del proyecto.
    pc_json = os.path.join(CACHE_DIR, f"pre_cache_settings_{PROJECT_NAME}.json")
    if os.path.exists(pc_json):
        with open(pc_json, "r", encoding="utf-8") as f:
            area = json.load(f).get("target_area")
        if area:
            side = int(round(float(area) ** 0.5))
            meta["ss_resolution"] = f"({side},{side})"

    # safetensors exige que todos los valores sean str.
    return {k: str(v) for k, v in meta.items()}


def export_alpha():
    return lora_options.export_alpha(LORA_ALPHA, LORA_RANK, USE_RSLORA)


def _export_lora(model, path, step):
    # Formato PEFT/diffusers que carga ComfyUI (reparte to_q/to_k/to_v en su qkv). Se incluye alpha
    # por capa: sin él, ComfyUI aplicaría el LoRA con escala 1 en lugar de alpha/rank.
    if USE_LOKR:
        save_file(lora_options.lokr_export(model, lambda name: "transformer." + name, export_alpha()),
                  path, metadata=build_lora_metadata(step))
        return
    clean = {}
    for k, v in get_peft_model_state_dict(model).items():
        if "lora_magnitude_vector" in k:
            continue                        # DoRA: va como dora_scale, abajo
        k = "transformer." + k.replace("base_model.model.", "")
        clean[k] = v.to(torch.bfloat16).cpu().contiguous()
        if k.endswith(".lora_A.weight"):
            clean[k[:-len(".lora_A.weight")] + ".alpha"] = torch.tensor(float(export_alpha()))
    # DoRA: <capa>.dora_scale, la clave que leen ComfyUI y Forge (ver lora_options.dora_scales).
    # norm_out.linear: ComfyUI le aplica swap_scale_shift (BFL guarda shift, scale), así que sus filas van cambiadas.
    clean.update(lora_options.dora_export(model, lambda name: "transformer." + name, swapped=("norm_out.linear",)))
    save_file(clean, path, metadata=build_lora_metadata(step))


class VaeHolder:
    vae = None
    @classmethod
    def get(cls):
        if cls.vae is None:
            cls.vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae", dtype=torch.bfloat16 if PRECISION == "bf16" else torch.float32)
        return cls.vae


def denoise(model, scheduler, embed, H, W, generator):
    # Mismo muestreo que FluxPipeline: sigmas lineales con el desplazamiento según la resolución.
    # "CFG" es aquí la entrada de guía del modelo: no añade pasadas, 1 no es "sin guía".
    device = "cuda"
    latents = pack_latents(torch.randn((1, 16, H, W), generator=generator, device=device, dtype=torch.float32))

    sigmas = np.linspace(1.0, 1.0 / PREVIEW_STEPS, PREVIEW_STEPS)
    scheduler.set_timesteps(sigmas=sigmas, device=device, mu=calculate_shift(H * W // 4))
    scheduler.set_begin_index(0)

    embeds = {k: v.to(device) for k, v in embed.items()}

    for t in preview_progress.track(scheduler.timesteps):
        sigma = (t / 1000).expand(1)
        pred = predict(model, latents.to(COMPUTE_DTYPE), sigma, embeds, H, W, PREVIEW_CFG).float()
        latents = scheduler.step(pred, t, latents, return_dict=False)[0]

    return unpack_latents(latents, H, W)


def run_preview(model, scheduler, embed, size, step):
    H, W = size
    was_training = model.training
    model.eval()

    actual_seed = PREVIEW_SEED if PREVIEW_SEED > 0 else (SEED if SEED > 0 else random.randint(1, 2147483647))
    print("  ↳ " + t("Preview seed used: {seed}", seed=actual_seed))

    try:
        with torch.no_grad():
            g = torch.Generator(device="cuda").manual_seed(actual_seed)
            latents = denoise(model, scheduler, embed, H, W, g)

            vae = VaeHolder.get().to("cuda")
            lat = latents.to(vae.dtype) / vae.config.scaling_factor + vae.config.shift_factor
            try:
                img = vae.decode(lat, return_dict=False)[0]
            except torch.OutOfMemoryError:
                # Con 8 GB y el entrenamiento cargado puede no caber entera: por mosaicos usa mucha menos
                # VRAM, a cambio de alguna marca leve en las uniones. Sigue así el resto del run.
                print("  ↳ " + t("Low VRAM: tiled VAE decode for previews"))
                torch.cuda.empty_cache()
                vae.enable_tiling()
                img = vae.decode(lat, return_dict=False)[0]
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
    Ajustes en caliente: si train_settings_flux1.json ha cambiado (la GUI lo reescribe con
    Save JSON aunque el entrenamiento esté en marcha), aplica la lista de abajo en el
    paso siguiente. El coste por paso es un getmtime. Rank, alpha, batch, resolución y
    carpetas se fijan al arrancar y siguen necesitando Stop -> Resume.
    """
    global _live_mtime, TOTAL_STEPS, SAVE_EVERY, LR, MAX_GRAD_NORM
    global PREVIEW_EVERY, PREVIEW_STEPS, PREVIEW_CFG, PREVIEW_SIZE, PREVIEW_WIDTH, PREVIEW_HEIGHT, PREVIEW_CAPTION_MODE, PREVIEW_CUSTOM_PROMPT, PREVIEW_SEED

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
    PREVIEW_SIZE          = fresh("preview_size",          int,   PREVIEW_SIZE)
    PREVIEW_WIDTH         = fresh("preview_width",         int,   PREVIEW_WIDTH)
    PREVIEW_HEIGHT        = fresh("preview_height",        int,   PREVIEW_HEIGHT)
    PREVIEW_CAPTION_MODE  = fresh("preview_caption_mode",  str,   PREVIEW_CAPTION_MODE)
    PREVIEW_CUSTOM_PROMPT = fresh("preview_custom_prompt", lambda v: str(v).strip(), PREVIEW_CUSTOM_PROMPT)
    PREVIEW_SEED          = fresh("preview_seed",          int,   PREVIEW_SEED)
    preview_prompts.live_update(PREVIEW_PROMPTS, raw, changes)
    return changes


def is_target(name, module):
    if not isinstance(module, (torch.nn.Linear, Linear4bit)):
        return False
    if LORA_TARGETS == "all":
        return True
    # "blocks": atención + MLP de los bloques dobles y simples, sin su modulación adaLN.
    return (name.startswith(("transformer_blocks.", "single_transformer_blocks."))
            and not name.endswith((".norm.linear", ".norm1.linear", ".norm1_context.linear")))


def train_flux1():
    global LORA_RANK, LORA_ALPHA, USE_RSLORA, USE_LORAPLUS, LORAPLUS_RATIO, USE_LOKR, LOKR_FACTOR, USE_DORA  # al reanudar se toman del checkpoint (el alpha se exporta con el LoRA)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    if not os.path.exists(CACHE_DIR) or not any(f.endswith("_latent.pt") for f in os.listdir(CACHE_DIR)):
        print("\n[!] ERROR: " + t("Cache directory '{path}' is empty or does not exist.", path=CACHE_DIR))
        print("[!] " + t("Please run Pre-Cache first!"))
        sys.exit(2)  # la GUI muestra este código como "falta la pre-caché"

    ensure_model_downloaded(local_path=MODEL_ID, repo_id=HF_REPO_ID)

    # Masked loss: máscara del sujeto de cada imagen (BiRefNet), también antes de cargar el modelo.
    subject = subject_masks.Subject(cfg, CACHE_DIR, OUTPUT_DIR)
    # Output preservation: los prompts de clase se codifican antes de cargar el transformer (VRAM libre).
    pres = output_preservation.Preservation(cfg, CACHE_DIR, OUTPUT_DIR, TRIGGER_WORD, os.path.join(os.path.dirname(os.path.abspath(__file__)), "1_pre_cache_flux1.py"))

    card_gb, usable_gb = block_swap.apply_vram_profile(SWAP_CFG.vram_profile, log=print, t=t)

    print(t("Loading {name}...", name="FLUX.1 Dev Transformer (NF4)"))
    t0 = time.time()
    transformer = load_transformer(MODEL_ID)
    free_vram()
    print(t("Transformer loaded in {s:.1f}s.", s=time.time() - t0) + f" VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")

    # "blocks" deja intactas la modulación adaLN, el timestep y las capas de entrada/salida:
    # no hacen falta para una cara o un estilo y así el LoRA combina mejor con otros.
    target_modules = [name for name, m in transformer.named_modules() if is_target(name, m)]
    print(t("Target LoRA layers: {n} ({kind})", n=len(target_modules), kind=LORA_TARGETS))

    # Reanudar es continuar EL MISMO LoRA: capas, rank y alpha salen del checkpoint, no de la GUI.
    # Si se construyera con otros, el optimizador no encajaría y quedaría una mezcla de pesos.
    # Las capas se leen de los PESOS guardados: adapter_config.json las guarda abreviadas.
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
        model = lora_options.LoKrModel(transformer, target_modules, LORA_RANK, LORA_ALPHA, LOKR_FACTOR)
    else:
        lora_config = LoraConfig(
            r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
            target_modules=target_modules, use_dora=USE_DORA, init_lora_weights=True, use_rslora=USE_RSLORA
        )

        if USE_DORA:
            # La magnitud inicial descomprime cada peso NF4: con los bloques aún en el fichero, se sube a la GPU
            # solo para eso (y sin la copia profunda de PEFT).
            block_swap.patch_peft_dora_init(len(target_modules))
        model = get_peft_model(transformer, lora_config)
        if USE_DORA:
            lora_options.attach_dora_norms(model, os.path.join(MODEL_ID, "transformer"), DORA_NORMFIX,
                                           repo_id=lora_options.DORA_NORMS_REPO, root=MODEL_ID, prefix="FLUX.1-Dev_NF4")
    # LoRA y estados del optimizador en FP32: en 8/16 bits se pierde el detalle fino (caras).
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    # El LoRA de las capas con el peso aún en el fichero se creó en la CPU: a la GPU, sin subir los bloques.
    block_swap.to_device_except_nf4(model, "cuda")
    # Checkpoint REENTRANTE: el no reentrante guarda el peso NF4 de cada capa y lo fijaría en VRAM (no habría
    # block swap). El reentrante solo da gradiente si alguna entrada del bloque lo pide: la de x_embedder.
    block_swap.enable_reentrant_checkpointing(transformer)
    block_swap.inputs_require_grad(transformer.x_embedder)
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
    scaler = lora_options.grad_scaler(PRECISION)   # FP16: loss escalada; BF16: no hace nada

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
            ckpt = os.path.join(OUTPUT_DIR, f"Flux1_LoRA_step_{current_s}.safetensors")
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

    def load_tensor(path):
        t = torch.load(path, weights_only=True).to(COMPUTE_DTYPE)
        return t.pin_memory() if pin else t

    def load_embed(path):
        # {"t5": [1, 512, 4096], "clip": [1, 768]}
        embed = {k: v.to(COMPUTE_DTYPE) for k, v in torch.load(path, weights_only=True).items()}
        return {k: v.pin_memory() for k, v in embed.items()} if pin else embed

    cache_data, buckets = {}, defaultdict(list)
    for f in os.listdir(CACHE_DIR):
        if not f.endswith("_latent.pt"):
            continue
        nombre = f.replace("_latent.pt", "")
        cache_data[nombre] = {"lat": load_tensor(f"{CACHE_DIR}/{f}"), "emb": load_embed(f"{CACHE_DIR}/{nombre}_embed.pt")}
        buckets[tuple(cache_data[nombre]["lat"].shape[2:])].append(nombre)
        if pres.active:
            cache_data[nombre]["dop"] = load_embed(f"{CACHE_DIR}/{pres.name(nombre)}_embed.pt")
    pres.begin(start_step)

    # Custom Prompts: los embeddings se releen cuando el servidor los recodifica en CPU.
    custom = preview_prompts.Embeds(CACHE_DIR, lambda slot: {"emb": load_embed(custom.path(slot))})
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

    # Tokens del paso más grande: imagen (latente / 4) + 512 de T5.
    max_tokens = max(v["lat"].shape[2] * v["lat"].shape[3] // 4 for v in cache_data.values()) + 512
    act_gb = ACT_GB_BASE + max_tokens * ACT_GB_PER_TOKEN + (DORA_EXTRA_GB if USE_DORA else 0.0)
    swap = block_swap.setup(swap_blocks(transformer), model, card_gb, usable_gb, act_gb,
                            resident_blocks=SWAP_CFG.resident_blocks, park=SWAP_CFG.park_mode,
                            ram_limit_gb=SWAP_CFG.ram_limit_gb, ram_reserve_gb=SWAP_CFG.ram_reserve_gb,
                            dora=USE_DORA, dora_margin_gb=0.0, log=print, t=t)   # medido: DoRA cabe sin margen extra
    offload = SWAP_CFG.activation_offload and swap.swapping
    if offload:
        print("[VRAM] " + t("Activation offload ON: the inputs of each block wait in pinned RAM."))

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
        # El prompt manual no tiene imagen: la preview usa el tamaño de la primera del dataset.
        ref = cache_data[p_name if p_name != "_custom" else all_preview_names[0]]["lat"]
        print(f"\n  [Preview] {t('Mode')}: {PREVIEW_CAPTION_MODE} | {t('Sample')}: {p_name}")
        H, W = ref.shape[2], ref.shape[3]
        if PREVIEW_WIDTH > 0 and PREVIEW_HEIGHT > 0:
            # Lados explícitos en píxeles: latente 8x y parches 2x2 (16 px).
            H = max(2, round(PREVIEW_HEIGHT / 8 / 2) * 2)
            W = max(2, round(PREVIEW_WIDTH / 8 / 2) * 2)
        elif PREVIEW_SIZE > 0:
            # Latente 8x y parches 2x2: lados múltiplos de 2 en el latente (16 px).
            s = PREVIEW_SIZE / 8 / math.sqrt(H * W)
            H, W = max(2, round(H * s / 2) * 2), max(2, round(W * s / 2) * 2)
        run_preview(model, scheduler, cache_data[p_name]["emb"], (H, W), step)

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

            size, names = sampler.next_batch(step=step - 1)
            latents = torch.cat([cache_data[n]["lat"] for n in names]).to("cuda", non_blocking=True).float()
            embeds = {k: torch.cat([cache_data[n]["emb"][k] for n in names]).to("cuda", non_blocking=True) for k in ("t5", "clip")}

            H, W = size
            sigma = sample_sigma(len(names), H * W // 4, "cuda")
            noise = torch.randn_like(latents)
            t_exp = sigma.view(-1, 1, 1, 1)

            noisy = pack_latents((1 - t_exp) * latents + t_exp * noise).to(COMPUTE_DTYPE)
            target = pack_latents(noise - latents)

            while True:
                try:
                    with (block_swap.SaveOnCpu() if offload else block_swap._null()):
                        pred = predict(model, noisy, sigma, embeds, H, W, TRAIN_GUIDANCE)
                    loss = subject_masks.loss(pred.float(), target, subject.weight(names, grid=(H // 2, W // 2))) / GRAD_ACCUM_STEPS
                    scaler.scale(loss).backward()
                    break
                except torch.OutOfMemoryError:
                    pred = loss = None
                    if not block_swap.oom_recover(swap, optimizer, step, log=print, t=t):
                        raise
                    offload = SWAP_CFG.activation_offload
            step_loss = loss.item() * GRAD_ACCUM_STEPS
            running_loss += step_loss

            # Output preservation: mismo latente con ruido y el prompt de clase; la salida con LoRA debe seguir
            # siendo la del modelo sin LoRA. Backward aparte: el grafo de la loss normal ya se ha liberado.
            if pres.due(step):
                cls = {k: torch.cat([cache_data[n]["dop"][k] for n in names]).to("cuda", non_blocking=True)
                       for k in ("t5", "clip")}

                def cls_pred():
                    with (block_swap.SaveOnCpu() if offload else block_swap._null()):
                        return predict(model, noisy, sigma, cls, H, W, TRAIN_GUIDANCE)
                pres.step(model, cls_pred, names, scaler, GRAD_ACCUM_STEPS, to_map=lambda x: unpack_latents(x, H, W))
            pres.report(step)

            # La norma solo existe al aplicar el optimizador: entre medias se muestra la última.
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
    print(block_swap.peak_report(t))
    final = os.path.join(OUTPUT_DIR, "Flux1_FINAL_LoRA.safetensors")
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
        train_flux1()
    except KeyboardInterrupt:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
