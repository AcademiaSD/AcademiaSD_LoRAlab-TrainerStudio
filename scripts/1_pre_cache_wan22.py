# -*- coding: utf-8 -*-
"""
1_pre_cache_wan22.py — Pre-caché de latentes + embeddings para Wan 2.2 T2V-A14B
Pre-cache of latents + embeddings for Wan 2.2 T2V-A14B

El dataset puede mezclar imágenes y vídeos. Una imagen es un vídeo de 1 fotograma; de cada
vídeo se toman los Max Frames primeros fotogramas a 16 fps, en la rejilla 4k+1 del VAE
(1, 5, 9, ..., 33, ..., 81). Cada muestra va a un bucket por resolución y duración.

Lee configuración desde pre_cache_settings_wan22.json si existe.
Reads configuration from pre_cache_settings_wan22.json if present.
"""
import os
import gc
import math
import json
import sys
import weakref

try:
    from trainer_stream import ALLOC_CONF, _torch_is_rocm
except Exception:
    ALLOC_CONF = "expandable_segments:True,garbage_collection_threshold:0.8"

    def _torch_is_rocm():
        try:
            import importlib.util
            spec = importlib.util.find_spec("torch")
            path = os.path.join(os.path.dirname(spec.origin), "version.py")
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("hip") and "=" in line:
                        return line.split("=", 1)[1].strip() not in ("None", "")
        except Exception:
            pass
        return False

if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ and "PYTORCH_ALLOC_CONF" not in os.environ and not _torch_is_rocm():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ALLOC_CONF

import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKLWan
from transformers import AutoTokenizer, UMT5EncoderModel
import cache_names
import gpu_stats
from i18n import t
import settings_limits
import preview_prompts
from text_io import read_text_file
from project_layout import resolve_cache_dir, resolve_model_dir
import wan22_model as wan

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ── DEFAULTS / VALORES POR DEFECTO ──────────────────────────────────────────
DEFAULTS = {
    "model_id": wan.MODEL_DEFAULT,
    "dataset_path": "./dataset",
    "cache_dir": "./Cache_Data/cached_data_wan22",
    # 480p de Wan (832 x 480). 720p (1280 x 720) multiplica por 2,3 el coste de cada paso.
    "target_area": 832 * 480,
    "max_side": 1280,
    "multiple": 16,
    # Fotogramas por clip como máximo (4k+1, a 16 fps). Medido en 16 GB con Activation Offload: 17 a 480p
    # caben (13.2 GB de pico, ~17 s/paso); 33 a 480p no (16.6 GB). 81 son los 5 s nativos de Wan.
    "num_frames": 17,
    "project_name": "",
    "trigger_word": "",
    "preview_custom_prompt": "",
}

# ── CARGAR CONFIGURACIÓN / LOAD CONFIG ──────────────────────────────────────
CONFIG_PATH = os.environ.get("LORALAB_PRECACHE_CONFIG") or "settings/pre_cache_settings_wan22.json"

if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
        cfg = settings_limits.check(cfg)
    print("✓ " + t("Configuration loaded from {path}", path=CONFIG_PATH))
else:
    cfg = {}
    print("⚠ " + t("{path} not found, using default values.", path=CONFIG_PATH))

MODEL_ID     = str(resolve_model_dir(cfg.get("model_id"), DEFAULTS["model_id"]))
DATASET_PATH = cfg.get("dataset_path", DEFAULTS["dataset_path"])
TARGET_AREA  = int(cfg.get("target_area",  DEFAULTS["target_area"]))
MAX_SIDE     = int(cfg.get("max_side",     DEFAULTS["max_side"]))
MULTIPLE     = int(cfg.get("multiple",     DEFAULTS["multiple"]))
NUM_FRAMES   = wan.valid_frames(cfg.get("num_frames", DEFAULTS["num_frames"]))
TRIGGER_WORD = cfg.get("trigger_word", "")
PROJECT_NAME = cfg.get("project_name", "").strip()
PREVIEW_CUSTOM_PROMPT = cfg.get("preview_custom_prompt", "").strip()

CACHE_DIR = str(resolve_cache_dir(f"./cached_data_wan22_{PROJECT_NAME}" if PROJECT_NAME else cfg.get("cache_dir"), DEFAULTS["cache_dir"]))

# VAE 8x + parches 2x2 en el transformer: lados múltiplos de 16 px como mínimo.
if MULTIPLE not in (16, 32, 64):
    print("⚠ " + t("Invalid Multiple {n}. Using {d}.", n=MULTIPLE, d=16))
    MULTIPLE = 16

print(f"  {t('Model ID'):<22}: {MODEL_ID}")
print(f"  {t('Project Name'):<22}: {PROJECT_NAME if PROJECT_NAME else t('(Default)')}")
print(f"  {t('Trigger Word'):<22}: {TRIGGER_WORD}")
print(f"  {t('Dataset Path'):<22}: {DATASET_PATH}")
print(f"  {t('Cache Dir'):<22}: {CACHE_DIR}")
print(f"  {t('Target Area'):<22}: {TARGET_AREA} px²")
print(f"  {t('Max Side'):<22}: {MAX_SIDE}")
print(f"  {t('Multiple'):<22}: {MULTIPLE}")
print(f"  {t('Max Frames'):<22}: {NUM_FRAMES} ({NUM_FRAMES / wan.FPS:.1f} s @ {wan.FPS} fps)")

os.makedirs(DATASET_PATH, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)


def free_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def bucket_size(w: int, h: int):
    ar = w / h
    bh = math.sqrt(TARGET_AREA / ar)
    bw = ar * bh
    bw = max(MULTIPLE, round(bw / MULTIPLE) * MULTIPLE)
    bh = max(MULTIPLE, round(bh / MULTIPLE) * MULTIPLE)
    if max(bw, bh) > MAX_SIDE:
        s = MAX_SIDE / max(bw, bh)
        bw = max(MULTIPLE, int(bw * s) // MULTIPLE * MULTIPLE)
        bh = max(MULTIPLE, int(bh * s) // MULTIPLE * MULTIPLE)
    return bw, bh


def with_trigger(prompt):
    if TRIGGER_WORD and TRIGGER_WORD.lower() not in prompt.lower():
        prompt = f"{TRIGGER_WORD}, {prompt}".strip(", ")
    return prompt


def detach_umt5_embeddings(te):
    shared = getattr(te, "shared", None)
    encoder = getattr(te, "encoder", None)
    enc_emb = getattr(encoder, "embed_tokens", None) if encoder is not None else None
    if shared is None and enc_emb is None:
        return None, None, None
    if shared is not None:
        if getattr(shared, "weight", None) is None or shared.weight.is_meta:
            return None, None, None
        te.shared = torch.nn.Identity()
    if enc_emb is not None:
        if getattr(enc_emb, "weight", None) is None or enc_emb.weight.is_meta:
            if shared is not None:
                te.shared = shared
            return None, None, None
        encoder.embed_tokens = torch.nn.Identity()
    return encoder, shared, enc_emb


def park_umt5_embed_in_ram(embed, host):
    if embed is None:
        return embed
    if hasattr(embed, "_hf_hook"):
        from accelerate.hooks import remove_hook_from_module
        remove_hook_from_module(embed)
    if getattr(embed, "weight", None) is None or embed.weight.is_meta:
        return embed
    if embed.weight.device.type != "cpu":
        embed.to("cpu")
    if getattr(embed, "_wan22_parked", False):
        return embed
    host_ref = weakref.ref(host)

    def _ids_to_cpu(mod, args):
        if mod.weight.device.type != "cpu":
            return None
        return tuple(a.to("cpu") if torch.is_tensor(a) else a for a in args)

    def _out_to_device(mod, args, out):
        owner = host_ref()
        if mod.weight.device.type != "cpu" or owner is None:
            return None
        target = None
        for param in owner.parameters():
            if param is mod.weight or param.is_meta:
                continue
            if param.device.type == "cuda":
                return out.to(param.device)
            if target is None:
                target = param.device
        if target is not None:
            return out.to(target)
        return out

    embed.register_forward_pre_hook(_ids_to_cpu)
    embed.register_forward_hook(_out_to_device)
    embed._wan22_parked = True
    return embed


def _reattach_and_park_umt5_embeddings(te, encoder, shared, enc_emb, unify=False):
    if shared is not None and enc_emb is not None and (unify or shared is enc_emb or shared.weight is enc_emb.weight):
        enc_emb = shared
    if shared is not None:
        te.shared = shared
    if encoder is not None and enc_emb is not None:
        encoder.embed_tokens = enc_emb
    host = encoder if encoder is not None else te
    if shared is not None:
        park_umt5_embed_in_ram(shared, host)
    if enc_emb is not None and enc_emb is not shared:
        park_umt5_embed_in_ram(enc_emb, host)


def move_keeping_umt5_embed_in_ram(te, device):
    encoder, shared, enc_emb = detach_umt5_embeddings(te)
    try:
        te.to(device)
    finally:
        _reattach_and_park_umt5_embeddings(te, encoder, shared, enc_emb)
        encoder = shared = enc_emb = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_text_encoder(device):
    path = os.path.join(MODEL_ID, "text_encoder")
    kwargs = {"dtype": torch.bfloat16}
    is_cuda = str(device).startswith("cuda")
    use_nf4 = False
    if is_cuda:
        free_mem, total_mem = gpu_stats.mem_get_info()
        use_nf4 = total_mem < 14 * 1024 ** 3 or free_mem < int(10.5 * 1024 ** 3)
    if use_nf4:
        from accelerate.hooks import remove_hook_from_module
        from transformers import BitsAndBytesConfig
        print("  " + t("Less than 14 GB of VRAM: text encoder quantized to NF4 on load"))
        dev = torch.device(device)
        gpu_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        nf4_map = {
            "shared": "cpu",
            "encoder.embed_tokens": "cpu",
            "encoder.block": gpu_idx,
            "encoder.final_layer_norm": gpu_idx,
            "encoder.dropout": gpu_idx,
        }
        te = UMT5EncoderModel.from_pretrained(path, device_map=nf4_map, **kwargs).eval()
        remove_hook_from_module(te, recurse=True)
        shared = getattr(te, "shared", None)
        encoder = getattr(te, "encoder", None)
        enc_emb = getattr(encoder, "embed_tokens", None) if encoder is not None else None
        _reattach_and_park_umt5_embeddings(te, encoder, shared, enc_emb, unify=True)
        shared = encoder = enc_emb = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elif is_cuda:
        te = UMT5EncoderModel.from_pretrained(path, low_cpu_mem_usage=True, **kwargs).eval()
        move_keeping_umt5_embed_in_ram(te, device)
    else:
        te = UMT5EncoderModel.from_pretrained(path, device_map=device, **kwargs).eval()
    tok = AutoTokenizer.from_pretrained(os.path.join(MODEL_ID, "tokenizer"))
    return te, tok


def encode_text(text_encoder, tokenizer, prompt, device):
    # Como WanPipeline: 512 tokens como máximo y solo los reales; el trainer rellena con ceros hasta 512.
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    ids = tokenizer([prompt_clean(prompt)], padding="max_length", max_length=wan.TEXT_LEN, truncation=True,
                    add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
    n = int(ids.attention_mask.sum())
    with torch.inference_mode():
        out = text_encoder(ids.input_ids.to(device), ids.attention_mask.to(device)).last_hidden_state
    return out[0, :n].to(torch.bfloat16).cpu()


def find_samples():
    """[(nombre, ruta, es_vídeo)]: cada imagen o vídeo del dataset es una muestra."""
    files = sorted(f for f in os.listdir(DATASET_PATH) if f.lower().endswith(wan.IMAGE_EXTS + wan.VIDEO_EXTS))
    return [(os.path.splitext(f)[0], os.path.join(DATASET_PATH, f), f.lower().endswith(wan.VIDEO_EXTS)) for f in files]


def read_caption(name):
    path = os.path.join(DATASET_PATH, f"{name}.txt")
    if not os.path.exists(path):
        return ""
    return read_text_file(path).strip()


def fit(img, bw, bh):
    # Escala hasta cubrir el bucket y recorta al centro.
    ratio = max(bw / img.width, bh / img.height)
    img = img.resize((math.ceil(img.width * ratio), math.ceil(img.height * ratio)), Image.LANCZOS)
    left, top = (img.width - bw) // 2, (img.height - bh) // 2
    return img.crop((left, top, left + bw, top + bh))


def sample_geometry(src, is_video):
    """(ancho, alto, fotogramas) con los que se cachea la muestra, o None si no se puede leer."""
    if not is_video:
        with Image.open(src) as im:
            return (*bucket_size(*im.size), 1)
    info = wan.video_info(src)
    if info is None:
        return None
    w, h, _, duration = info
    return (*bucket_size(w, h), wan.clip_frames(duration, NUM_FRAMES))


def encode_latents(vae, jobs):
    mean, std = wan.latent_stats(vae, "cuda")
    with torch.inference_mode():
        for idx, (src, is_video, out, (bw, bh, frames)) in enumerate(jobs, 1):
            if is_video:
                pixels = torch.from_numpy(wan.read_video(src, frames, bw, bh).copy()).permute(3, 0, 1, 2)
            else:
                pixels = torch.from_numpy(np.asarray(fit(Image.open(src).convert("RGB"), bw, bh)).copy())
                pixels = pixels.permute(2, 0, 1).unsqueeze(1)
            # [1, 3, F, H, W] en [-1, 1]
            x = (pixels.unsqueeze(0).float() / 127.5 - 1.0).to("cuda", dtype=vae.dtype)
            try:
                z = vae.encode(x).latent_dist.mode().float()
            except torch.OutOfMemoryError:
                print("  ↳ " + t("Low VRAM: tiled VAE encode"))
                torch.cuda.empty_cache()
                vae.enable_tiling()
                z = vae.encode(x).latent_dist.mode().float()
            latent = ((z - mean) / std).to(torch.bfloat16)

            # Escritura atómica: el trainer puede estar leyendo la caché.
            tmp = os.path.join(CACHE_DIR, out + ".tmp")
            torch.save(latent.cpu(), tmp)
            os.replace(tmp, os.path.join(CACHE_DIR, out))
            kind = t("Video") if is_video else t("Image")
            print(f"[{idx}/{len(jobs)}] {kind}: {os.path.basename(src)} -> {out} | {bw}x{bh}x{frames} -> {tuple(latent.shape[2:])}", flush=True)
            del x, z, latent, pixels


def preprocess_wan22():
    if not os.path.exists(DATASET_PATH):
        print("[!] " + t("Dataset folder does not exist: {path}", path=DATASET_PATH))
        sys.exit(1)

    samples = find_samples()
    if not samples:
        print("[!] " + t("No images or videos found in '{path}'.", path=DATASET_PATH))
        sys.exit(1)
    n_video = sum(1 for s in samples if s[2])
    print(f"  {t('Samples'):<22}: {len(samples)} ({len(samples) - n_video} {t('images')}, {n_video} {t('videos')})")

    # El trainer carga todo lo que haya en la caché: se quitan las muestras que ya no están en el dataset.
    expected = {f"{name}_{suffix}.pt" for name, _, _ in samples for suffix in ("latent", "embed")}
    stale = [f for f in os.listdir(CACHE_DIR) if f.endswith(".pt") and not cache_names.is_reserved(f) and f not in expected]
    for f in stale:
        os.remove(os.path.join(CACHE_DIR, f))
    if stale:
        print("  " + t("Removed {n} stale cache files", n=len(stale)))

    wan.ensure_base(MODEL_ID, text_encoder=True)

    # ── FASE 1: TEXT ENCODER (UMT5-XXL) ─────────────────────────────────────
    # El text encoder y el VAE nunca coinciden en VRAM.
    print("\n" + t("Loading {name}...", name="Text Encoder (UMT5-XXL)"))
    te, tok = load_text_encoder("cuda")

    torch.save(encode_text(te, tok, wan.NEGATIVE_PROMPT, "cuda"), os.path.join(CACHE_DIR, "_neg_embed.pt"))

    # Prompts propios de las previews (Custom Prompts, hasta 4). El trainer y el servidor comparan
    # con el texto guardado para saber si la caché está al día.
    preview_prompts.remove_unused(CACHE_DIR, cfg)
    for slot, c_prompt in preview_prompts.wanted(cfg, TRIGGER_WORD):
        print("[Custom Prompt Cache] " + t("Encoding: '{prompt}'", prompt=c_prompt))
        embed = encode_text(te, tok, c_prompt, "cuda")
        preview_prompts.write_atomic(CACHE_DIR, preview_prompts.slot_name("_custom_embed.pt", slot),
                                     lambda f: torch.save(embed, f))
        preview_prompts.save_text(CACHE_DIR, slot, c_prompt)

    for idx, (name, _, _) in enumerate(samples, 1):
        embed = encode_text(te, tok, with_trigger(read_caption(name)), "cuda")
        torch.save(embed, os.path.join(CACHE_DIR, f"{name}_embed.pt"))
        print(f"[{idx}/{len(samples)}] {t('Text')}: {name} | {embed.shape[0]} tokens")

    del te, tok
    free_vram()

    # ── FASE 2: VAE (Wan 2.1: 16 canales, 8x en espacio, 4x en tiempo) ──────
    # Un latente ya cacheado con la geometría actual y más nuevo que su fichero no se vuelve a
    # codificar: relanzar el pre-caché para cambiar el prompt manual o los captions solo cuesta la
    # fase de texto.
    jobs = []
    for name, src, is_video in samples:
        geo = sample_geometry(src, is_video)
        if geo is None:
            print("[!] " + t("Skipped (ffprobe could not read it): {name}", name=os.path.basename(src)))
            continue
        bw, bh, frames = geo
        shape = ((frames - 1) // 4 + 1, bh // wan.SPATIAL, bw // wan.SPATIAL)
        lat_path = os.path.join(CACHE_DIR, f"{name}_latent.pt")
        if (os.path.exists(lat_path) and os.path.getmtime(lat_path) > os.path.getmtime(src)
                and tuple(torch.load(lat_path, weights_only=True).shape[-3:]) == shape):
            continue
        jobs.append((src, is_video, f"{name}_latent.pt", geo))

    if len(jobs) < len(samples):
        print("\n" + t("{n} latents already cached, skipped.", n=len(samples) - len(jobs)))
    if not jobs:
        print("\n✓ " + t("Pre-caching finished!"))
        return

    print("\n" + t("Loading {name}...", name="VAE (Wan 2.1)"))
    vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", dtype=torch.bfloat16).to("cuda")
    encode_latents(vae, jobs)
    del vae
    free_vram()
    print("\n✓ " + t("Pre-caching finished! VRAM freed."))


def encode_preview_prompts(cache_dir, device, items):
    """
    Codifica solo los prompts propios de las previews (Custom Prompts). Lo lanza el servidor al
    guardar prompts nuevos: sin entrenamiento en marcha va en GPU; con el entrenamiento en marcha va
    en CPU para no tocar su VRAM, y el trainer relee cada embedding antes de la siguiente preview.
    """
    where = device.upper().replace("CUDA", "GPU")
    te, tok = load_text_encoder(device)
    for slot, prompt in items:
        print("[Custom Prompt] Prompt: " + t("Encoding the prompt on {device}: '{prompt}'", device=where, prompt=prompt), flush=True)
        embed = encode_text(te, tok, prompt, device)
        # El texto primero y el embedding el último, porque es el fichero que vigila el trainer.
        preview_prompts.save_text(cache_dir, slot, prompt)
        preview_prompts.write_atomic(cache_dir, preview_prompts.slot_name("_custom_embed.pt", slot),
                                     lambda f, data=embed: torch.save(data, f))
    del te, tok
    free_vram()
    print("[Custom Prompt] " + t("Ready."), flush=True)


if __name__ == "__main__":
    prompts_only = preview_prompts.parse_prompts_only(sys.argv)
    if prompts_only:
        # --prompts-only <carpeta de caché> <cuda|cpu> <json [[slot, prompt con el trigger ya puesto], ...]>
        encode_preview_prompts(*prompts_only)
    else:
        preprocess_wan22()
