# -*- coding: utf-8 -*-
"""
1_pre_cache_qwen_image21.py — Pre-caché de latentes + embeddings para Qwen-Image 2.1
Pre-cache of latents + embeddings for Qwen-Image 2.1

Lee configuración desde pre_cache_settings_qwenimage21.json si existe.
Reads configuration from pre_cache_settings_qwenimage21.json if present.
"""
import os
import gc
import math
import json
import warnings
import torch
import torchvision.transforms.functional as F_vision
from PIL import Image
from diffusers import DiffusionPipeline, AutoencoderKLQwenImage21
from transformers import Qwen3VLForConditionalGeneration
import logging
import sys
import cache_names
from i18n import t
import settings_limits
import preview_prompts
from text_io import read_text_file
import gpu_stats
from project_layout import resolve_cache_dir, resolve_model_dir, resolve_output_dir

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# LLM.int8 avisa en cada matmul de que pasa las entradas de bf16 a fp16: miles de líneas por caption.
# bitsandbytes lo emitía por warnings y ahora por logging; se silencian las dos vías.
warnings.filterwarnings("ignore", message=".*MatMul8bitLt.*")
logging.getLogger("bitsandbytes.autograd._functions").addFilter(
    lambda record: "MatMul8bitLt" not in record.getMessage())
# NF4: las capas de visión (4304) no son múltiplo de 64 y usan el kernel general; solo cambia la velocidad.
warnings.filterwarnings("ignore", message=".*is not aligned for fast kernel.*")

HF_REPO_ID = "AcademiaSD/Qwen-Image-2.1-NF4-for-LoRA-Training"

# Modo del text encoder -> (carpeta text_encoder_<precisión>, repartir entre GPU y RAM).
# Error por token frente a BF16: INT8 ~9%, NF4 ~24%. VRAM: BF16 ~15.5 GB, INT8 ~8.5 GB, NF4 ~5 GB.
# BF16_offload es exacto y cabe en cualquier GPU: lo que no entra en VRAM se ejecuta desde RAM.
TEXT_ENCODER_MODES = {
    "BF16_offload": ("BF16", True),
    "BF16":         ("BF16", False),
    "INT8":         ("INT8", False),
    "NF4":          ("NF4",  False),
}
# VRAM que se deja libre al repartir el text encoder entre GPU y RAM (activaciones, contexto CUDA).
OFFLOAD_RESERVE_BYTES = int(1.5 * 1024**3)

# ── DEFAULTS / VALORES POR DEFECTO ──────────────────────────────────────────
DEFAULTS = {
    "model_id": "Models/Qwen-Image21-NF4",
    "dataset_path": "./dataset",
    "cache_dir": "./Cache_Data/cached_data_qwen_image21",
    "target_area": 512 * 512,
    "max_side": 1280,
    "multiple": 32,
    "text_encoder": "BF16_offload",
    "project_name": "",
    "trigger_word": "",
    "preview_custom_prompt": "",
    "preview_edit_image": "",
    "preview_edit_images": [],
    "lora_type": "normal",
}

PREVIEW_MAX = 10

def as_image_list(value):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        value = []
    return [str(p).strip() for p in value if str(p).strip()]


def config_preview_images(cfg):
    images = as_image_list(cfg.get("preview_edit_images"))
    return (images or as_image_list(cfg.get("preview_edit_image")))[:PREVIEW_MAX]


# ── CARGAR CONFIGURACIÓN / LOAD CONFIG ──────────────────────────────────────
CONFIG_PATH = os.environ.get("LORALAB_PRECACHE_CONFIG") or "settings/pre_cache_settings_qwenimage21.json"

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
TARGET_AREA  = cfg.get("target_area",  DEFAULTS["target_area"])
MAX_SIDE     = cfg.get("max_side",     DEFAULTS["max_side"])
MULTIPLE     = cfg.get("multiple",     DEFAULTS["multiple"])
# Resolution "Original size": las imágenes del dataset no se escalan, solo se recortan al múltiplo (issue 107).
# Resolution "Original size": dataset images are not scaled, only cropped to Multiple (issue 107).
PRESERVE_SIZE = bool(cfg.get("preserve_size", False))
TEXT_ENCODER = cfg.get("text_encoder", DEFAULTS["text_encoder"])
TRIGGER_WORD = cfg.get("trigger_word", "")
PROJECT_NAME = cfg.get("project_name", "").strip()
PREVIEW_CUSTOM_PROMPT = cfg.get("preview_custom_prompt", "").strip()
# "normal" (imagen + caption) o "edit" (pares nombre_before / nombre_after + instrucción).
LORA_TYPE = cfg.get("lora_type", DEFAULTS["lora_type"])
# Solo edición: imágenes de referencia (fuera del dataset) para ver en las previews cómo aplica el efecto.
PREVIEW_EDIT_IMAGES = config_preview_images(cfg) if LORA_TYPE == "edit" else []

# Formato automático de carpeta de caché según nombre del proyecto
CACHE_DIR = str(resolve_cache_dir(f"./cached_data_qwen_image21_{PROJECT_NAME}" if PROJECT_NAME else cfg.get("cache_dir"), DEFAULTS["cache_dir"]))

# VAE 16x sin patch + grupos 2x2 de latentes en el transformer: lados múltiplos de 32 px.
if MULTIPLE not in (32, 64):
    print("⚠ " + t("Invalid Multiple {n}. Using {d}.", n=MULTIPLE, d=32))
    MULTIPLE = 32

if TEXT_ENCODER not in TEXT_ENCODER_MODES:
    print("⚠ " + t("Invalid Text Encoder {name}. Using BF16_offload.", name=TEXT_ENCODER))
    TEXT_ENCODER = "BF16_offload"

TEXT_ENCODER_DIR = f"text_encoder_{TEXT_ENCODER_MODES[TEXT_ENCODER][0]}"

print(f"  {t('Model ID'):<22}: {MODEL_ID}")
print(f"  {t('Project Name'):<22}: {PROJECT_NAME if PROJECT_NAME else t('(Default)')}")
print(f"  {t('Trigger Word'):<22}: {TRIGGER_WORD}")
print(f"  {t('Dataset Path'):<22}: {DATASET_PATH}")
print(f"  {t('Cache Dir'):<22}: {CACHE_DIR}")
print(f"  {t('Target Area'):<22}: " + (t("Original size (no resize)") if PRESERVE_SIZE else f"{TARGET_AREA} px²"))
if not PRESERVE_SIZE:   # con Original size, el tope Auto se muestra al ver el dataset
    print(f"  {t('Max Side'):<22}: {MAX_SIDE}")
print(f"  {t('Multiple'):<22}: {MULTIPLE}")
print(f"  {'Text Encoder':<22}: {TEXT_ENCODER}")

os.makedirs(DATASET_PATH, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)


def free_vram():
    gc.collect()
    torch.cuda.empty_cache()


# ── AMD (ROCm): VAE EN UN PROCESO APARTE / VAE IN A SEPARATE PROCESS ─────────
# En AMD Strix Halo (gfx1151, ROCm 7.13 en Windows) el segundo modelo que se sube a la GPU en el mismo
# proceso rompe el driver (0xC0000005 en amdhip64_7.dll, issue 90): primero el VAE tras el text encoder
# y, con el orden al revés, el text encoder tras el VAE. Cada uno por separado funciona, así que con
# ROCm el VAE va en un proceso hijo (este mismo script con --vae-phase) y el text encoder en este.
# En NVIDIA todo sigue en un proceso. LORALAB_PRECACHE_SPLIT=1 / 0 lo fuerza o lo quita.
# On AMD Strix Halo (gfx1151, ROCm 7.13 on Windows) the second model moved to the GPU in the same
# process crashes the driver (issue 90), whichever it is. Each one alone works, so with ROCm the VAE
# runs in a child process (this script with --vae-phase) and the text encoder in this one.
VAE_PHASE_FLAG = "--vae-phase"
VAE_ONLY = VAE_PHASE_FLAG in sys.argv[1:]


def vae_in_child():
    forced = os.environ.get("LORALAB_PRECACHE_SPLIT", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    return bool(getattr(torch.version, "hip", None))


def run_vae_child():
    """Codifica las imágenes en un proceso hijo. Su salida se muestra desde «Loading VAE»: lo de antes
    (la configuración) ya está en pantalla. Si falla, se muestra entera y se para."""
    import subprocess
    print("\n" + t("AMD GPU: encoding the images in a separate process."), flush=True)
    mark = t("Loading {name}...", name="VAE (Qwen-Image 2.1)")
    proc = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), VAE_PHASE_FLAG],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    head, shown = [], False
    for line in proc.stdout:
        shown = shown or mark in line
        if shown:
            print(line, end="", flush=True)
        else:
            head.append(line)
    code = proc.wait()
    if code != 0:
        if not shown:
            print("".join(head), end="", flush=True)
        print("[!] " + t("The image encoding process failed (exit code {code}).", code=code), flush=True)
        sys.exit(1)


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


def bucket_size(w: int, h: int, area=None):
    if area is None and PRESERVE_SIZE:
        # Tamaño original, recortado al múltiplo. Max Side Auto: solo se reducen las que no cabrían
        # al entrenar en la VRAM de esta GPU.
        return _cap(max(MULTIPLE, w // MULTIPLE * MULTIPLE), max(MULTIPLE, h // MULTIPLE * MULTIPLE), auto_max_pixels())
    area = TARGET_AREA if area is None else area
    ar = w / h
    bh = math.sqrt(area / ar)
    bw = ar * bh
    bw = max(MULTIPLE, round(bw / MULTIPLE) * MULTIPLE)
    bh = max(MULTIPLE, round(bh / MULTIPLE) * MULTIPLE)
    if max(bw, bh) > MAX_SIDE:
        s = MAX_SIDE / max(bw, bh)
        bw = max(MULTIPLE, int(bw * s) // MULTIPLE * MULTIPLE)
        bh = max(MULTIPLE, int(bh * s) // MULTIPLE * MULTIPLE)
    return bw, bh


def ensure_model_downloaded(local_path, repo_id, text_encoder_dir):
    if (os.path.exists(os.path.join(local_path, "model_index.json"))
            and os.path.exists(os.path.join(local_path, text_encoder_dir, "config.json"))):
        print("✓ " + t("Local model found at: {path}", path=f"{local_path} ({text_encoder_dir})"))
        return local_path

    print("⚠ " + t("Local model not found at: {path}", path=f"{local_path} ({text_encoder_dir})"))
    print("  " + t("Downloading from Hugging Face: {repo}", repo=repo_id))

    enable_hf_file_progress()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError(t("huggingface_hub is required. Install it with: pip install huggingface_hub"))

    hf_token = get_hf_token()

    # Solo la variante del text encoder elegida: las tres juntas son ~30 GB.
    other_text_encoders = [f"text_encoder_{p}/*" for p, _ in TEXT_ENCODER_MODES.values() if f"text_encoder_{p}" != text_encoder_dir]

    downloaded_path = snapshot_download(
        repo_id=repo_id,
        local_dir=local_path,
        token=hf_token,
        max_workers=2,
        ignore_patterns=other_text_encoders,
    )
    print("✓ " + t("Model downloaded to: {path}", path=downloaded_path))
    return downloaded_path


def with_trigger(prompt):
    if TRIGGER_WORD and TRIGGER_WORD.lower() not in prompt.lower():
        prompt = f"{TRIGGER_WORD}, {prompt}".strip(", ")
    return prompt


def load_text_encoder():
    offload = TEXT_ENCODER_MODES[TEXT_ENCODER][1]
    path = os.path.join(MODEL_ID, TEXT_ENCODER_DIR)

    if not offload:
        return Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")

    # Las capas que no caben en la VRAM libre se quedan en RAM y se ejecutan desde allí.
    free_bytes, _ = gpu_stats.mem_get_info()
    gpu_budget = max(free_bytes - OFFLOAD_RESERVE_BYTES, 0)
    print(f"  {t('GPU budget'):<22}: {gpu_budget / 1024**3:.1f} GB ({t('rest in RAM')})")

    return Qwen3VLForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: gpu_budget, "cpu": "512GiB"},
    )


def _vram_tokens():
    """Original size, Max Side Auto: tokens de imagen (latentes 16x16 px) que caben al entrenar.
    Medido en una RTX 5080 de 16 GB (transformer NF4, LoRA, batch 1): ~5.4 GB fijos más ~0.74 MB
    por token; 1024² + antes de 1 MP = 11.3 GB, 1536² + 1 MP = 15.1 GB, 1920² + 1 MP se sale a la RAM.
    Original size, Max Side Auto: image tokens (16x16 px latents) that fit in training. Measured on a
    16 GB RTX 5080: ~5.4 GB fixed plus ~0.74 MB per token."""
    try:
        total = gpu_stats.mem_get_info()[1]
    except Exception:
        total = 0
    total_mib = total / 2**20 if total else 16 * 1024
    return max(2048, int((total_mib * 0.92 - 5400) / 0.74)), total_mib / 1024


AUTO_TOKENS, AUTO_VRAM_GB = _vram_tokens() if PRESERVE_SIZE else (0, 0)


def ctrl_max_pixels():
    # El antes, como mucho 1 MP (como el pipeline al generar) y, en GPUs pequeñas, la mitad del presupuesto.
    return min(1024 * 1024, AUTO_TOKENS // 2 * 256)


def auto_max_pixels():
    # El después: lo que deja el antes (en edición) y ~512 tokens de texto.
    ref = ctrl_max_pixels() // 256 if LORA_TYPE == "edit" else 0
    return max(512 * 512, (AUTO_TOKENS - ref - 512) * 256)


def _cap(bw, bh, max_pixels):
    if bw * bh <= max_pixels:
        return bw, bh
    s = math.sqrt(max_pixels / (bw * bh))
    return max(MULTIPLE, int(bw * s) // MULTIPLE * MULTIPLE), max(MULTIPLE, int(bh * s) // MULTIPLE * MULTIPLE)


def ctrl_bucket(bw, bh):
    """Tamaño del antes. Qwen3-VL lo lee entero y cada hueco de imagen del texto debe cubrir 2x2
    latentes del antes: el VAE y el text encoder tienen que recibirlo al mismo tamaño. Con Original
    size se reduce a 1 MP, como hace el pipeline al generar (output_resolution = 1024): un antes de
    12 MP llenaba la VRAM del text encoder. El después sigue a su tamaño (hasta el tope de Auto).
    Size of the before. Qwen3-VL reads it whole and every image slot in the text must cover 2x2
    latents of the before, so the VAE and the text encoder must get it at the same size. With
    Original size it is capped at 1 MP, as the pipeline does when generating."""
    if not PRESERVE_SIZE:
        return bw, bh
    return _cap(bw, bh, ctrl_max_pixels())


def encode_and_save(pipe, prompt, name, images=None, device="cuda"):
    # Con imágenes (edición), Qwen3-VL las ve junto a la instrucción y devuelve dónde van sus huecos.
    embeds, mask, imgmask = pipe.encode_prompt(prompt=prompt, image=images or None, device=device)
    # encode_prompt devuelve mask=None cuando no hay padding (siempre, con un solo prompt).
    if mask is None:
        mask = torch.ones(embeds.shape[:2], dtype=torch.bool)
    torch.save(embeds.cpu(), os.path.join(CACHE_DIR, f"{name}_embed.pt"))
    torch.save(mask.bool().cpu(), os.path.join(CACHE_DIR, f"{name}_mask.pt"))
    if images:
        torch.save(imgmask.bool().cpu(), os.path.join(CACHE_DIR, f"{name}_imgmask.pt"))
    return embeds.shape[1]


def fit(img, bw, bh):
    # Si la imagen ya es del tamaño del bucket salvo lo que sobra del múltiplo, solo se recorta: sin
    # escalar, los píxeles quedan tal cual (Resolution "Original size").
    if 0 <= img.width - bw < MULTIPLE and 0 <= img.height - bh < MULTIPLE:
        left, top = (img.width - bw) // 2, (img.height - bh) // 2
        return img.crop((left, top, left + bw, top + bh))
    # Escala hasta cubrir el bucket y recorta al centro.
    ratio = max(bw / img.width, bh / img.height)
    img = img.resize((math.ceil(img.width * ratio), math.ceil(img.height * ratio)), Image.LANCZOS)
    left, top = (img.width - bw) // 2, (img.height - bh) // 2
    return img.crop((left, top, left + bw, top + bh))

def dataset_pairs():
    """(pares nombre_before/nombre_after, imágenes que no forman parte de ningún par)."""
    stems = {os.path.splitext(f)[0] for f in os.listdir(DATASET_PATH) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))}
    pairs = {s[:-len("_before")] for s in stems if s.endswith("_before") and s[:-len("_before")] + "_after" in stems}
    loose = stems - {p + suffix for p in pairs for suffix in ("_before", "_after")}
    return pairs, loose


def find_samples():
    """
    [(nombre, ruta_después_o_imagen, ruta_antes_o_None)]. En un LoRA de edición solo cuentan
    los pares nombre_before / nombre_after; en uno normal, cada imagen es una muestra.
    """
    files = sorted(f for f in os.listdir(DATASET_PATH) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
    stems = {os.path.splitext(f)[0]: f for f in files}
    if LORA_TYPE != "edit":
        return [(stem, os.path.join(DATASET_PATH, f), None) for stem, f in stems.items()]
    pairs = [(s[:-len("_before")], stems[s[:-len("_before")] + "_after"], f) for s, f in stems.items()
             if s.endswith("_before") and s[:-len("_before")] + "_after" in stems]
    return [(name, os.path.join(DATASET_PATH, after), os.path.join(DATASET_PATH, before)) for name, after, before in pairs]


def read_caption(name):
    path = os.path.join(DATASET_PATH, f"{name}.txt")
    if not os.path.exists(path):
        return ""
    return read_text_file(path).strip()


def preview_edit_sources(samples, image_paths=None):
    # Imágenes de edición de la preview: las del usuario (fuera del dataset, miden si generaliza)
    # o, si no hay ninguna válida, el antes del primer par.
    paths = PREVIEW_EDIT_IMAGES if image_paths is None else as_image_list(image_paths)
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print("⚠ " + t("Preview reference image not found (it is skipped; later <imageN> numbers shift): {path}", path=", ".join(missing)))
    paths = [p for p in paths if os.path.exists(p)][:PREVIEW_MAX]
    if paths:
        return paths
    return [samples[0][2]] if samples and samples[0][2] else []


def preview_image_area(count):
    return max(MULTIPLE * MULTIPLE, int(TARGET_AREA * 2 / max(1, count + 1)))


def custom_ctrl_name(index):
    return "_custom_ctrl.pt" if index == 0 else f"_custom_ctrl_{index + 1}.pt"


def custom_ctrl_names(count):
    return {custom_ctrl_name(i) for i in range(count)}


def remove_stale_custom_ctrls(expected):
    for f in os.listdir(CACHE_DIR):
        if f.startswith("_custom_ctrl") and f.endswith(".pt") and f not in expected:
            os.remove(os.path.join(CACHE_DIR, f))


TILE_ABOVE_PIXELS = 2048 * 2048 // 2   # ~2 MP: por encima, el VAE codifica por partes


def report_auto_limit(originals, buckets):
    """Antes de cargar nada: con Original size, el tope de Auto y las imágenes que se reducen a él.
    Before loading anything: with Original size, the Auto limit and the images scaled down to it."""
    if not PRESERVE_SIZE or not buckets:
        return
    mp = auto_max_pixels() / 1e6
    print(f"  {t('Max Side'):<22}: " + t("Auto: up to {mp} MP per image ({gb} GB VRAM)", mp=f"{mp:.1f}", gb=f"{AUTO_VRAM_GB:.0f}")
          + (" | " + t("before images up to {mp} MP", mp=f"{ctrl_max_pixels() / 1e6:.1f}") if LORA_TYPE == "edit" else ""))
    reduced = [(n, originals[n], buckets[n]) for n in buckets
               if originals[n][0] * originals[n][1] > buckets[n][0] * buckets[n][1] + 2 * MULTIPLE * max(originals[n])]
    if reduced:
        print("  " + t("{n} images are larger than that and are scaled down to fit training in VRAM:", n=len(reduced)))
        for n, (w, h), (bw, bh) in reduced[:10]:
            print(f"    {n}: {w}x{h} -> {bw}x{bh}")
        if len(reduced) > 10:
            print("    ...")


def encode_latents(vae, jobs, device):
    # Teselas de 1024 px con 128 px de solape: pocas costuras y poca VRAM.
    vae.enable_tiling(tile_sample_min_height=1024, tile_sample_min_width=1024,
                      tile_sample_stride_height=896, tile_sample_stride_width=896)
    z_dim = vae.config.z_dim
    latents_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
    latents_std  = torch.tensor(vae.config.latents_std,  device=device, dtype=torch.float32).view(1, z_dim, 1, 1, 1)

    with torch.inference_mode():
        for idx, (src, out, (bw, bh)) in enumerate(jobs, 1):
            img = fit(Image.open(src), bw, bh)

            # El VAE lee RGBA: las imágenes sin transparencia llevan alfa = 1, como en el pipeline.
            img_tensor = F_vision.pil_to_tensor(img.convert("RGBA")).unsqueeze(0).unsqueeze(2)
            img_tensor = (img_tensor.float() / 127.5) - 1.0
            img_tensor = img_tensor.to(device, dtype=vae.dtype)

            # Las imágenes grandes (Original size) se codifican por partes solapadas: de una vez, una
            # foto de varios MP agota la VRAM y el driver falla ("device not ready"). Las demás, enteras.
            # Large images (Original size) are encoded in overlapping tiles: in one pass a photo of
            # several MP runs out of VRAM and the driver fails ("device not ready"). Others, whole.
            vae.use_tiling = bw * bh > TILE_ABOVE_PIXELS
            z = vae.encode(img_tensor).latent_dist.mode().float()
            latent = ((z - latents_mean) / latents_std)[:, :, 0].to(torch.bfloat16)

            # Escritura atómica: el trainer puede estar leyendo la caché.
            tmp = os.path.join(CACHE_DIR, out + ".tmp")
            torch.save(latent.cpu(), tmp)
            os.replace(tmp, os.path.join(CACHE_DIR, out))
            del img_tensor, z, latent

            print(f"[{idx}/{len(jobs)}] {t('Image')}: {os.path.basename(src)} -> {out} | {bw}x{bh}", flush=True)


def preprocess_qwen_image21():
    if not os.path.exists(DATASET_PATH):
        print("[!] " + t("Dataset folder does not exist: {path}", path=DATASET_PATH))
        sys.exit(1)

    # Pares nombre_before / nombre_after con el tipo en "normal": se entrenarían como imágenes sueltas,
    # sin la referencia y sin su caption (nombre.txt). Si solo hay pares, es un LoRA de edición.
    global LORA_TYPE, PREVIEW_EDIT_IMAGES
    pairs, loose = dataset_pairs()
    if LORA_TYPE != "edit" and pairs and not loose:
        print("⚠ " + t("The dataset only has name_before / name_after pairs: training an EDIT LoRA. Set LoRA Type to Edit to use the preview reference image."))
        LORA_TYPE = "edit"
        PREVIEW_EDIT_IMAGES = config_preview_images(cfg)
    elif LORA_TYPE != "edit" and pairs:
        print("⚠ " + t("The dataset mixes {n} before/after pairs with normal images: with LoRA Type normal the pairs train as loose images without their caption.", n=len(pairs)))

    samples = find_samples()
    edit = LORA_TYPE == "edit"
    if not samples:
        if edit:
            print("[!] " + t("Edit LoRA but there are no name_before / name_after pairs in '{path}'.", path=DATASET_PATH))
        else:
            print("[!] " + t("No images found in '{path}'. Please add images.", path=DATASET_PATH))
        sys.exit(1)
    print(f"  {t('LoRA Type'):<22}: {t('edit (before/after pairs)') if edit else 'normal'} | {t('{n} samples', n=len(samples))}")

    # El trainer carga todo lo que haya en la caché: se quitan las muestras que ya no están en el
    # dataset y, al pasar de edición a normal, los antes (_ctrl, _imgmask).
    suffixes = ("latent", "embed", "mask") + (("ctrl", "imgmask") if edit else ())
    expected = {f"{name}_{suffix}.pt" for name, _, _ in samples for suffix in suffixes}
    stale = [f for f in os.listdir(CACHE_DIR) if f.endswith(".pt") and not cache_names.is_reserved(f) and f not in expected]
    for f in stale:
        os.remove(os.path.join(CACHE_DIR, f))
    if stale:
        print("  " + t("Removed {n} stale cache files", n=len(stale)))

    ensure_model_downloaded(local_path=MODEL_ID, repo_id=HF_REPO_ID, text_encoder_dir=TEXT_ENCODER_DIR)

    # Bucket de cada muestra: lo fija el después (o la imagen); el antes se ajusta al mismo tamaño
    # (con Original size, como mucho 1 MP: ctrl_bucket),
    # así cada hueco de imagen del text encoder cubre 2x2 latentes, como en el nodo de ComfyUI.
    buckets, originals = {}, {}
    for name, target, _ in samples:
        with Image.open(target) as im:
            originals[name] = im.size
            buckets[name] = bucket_size(*im.size)
    report_auto_limit(originals, buckets)
    preview_sources = preview_edit_sources(samples) if edit else []
    preview_buckets = []
    preview_area = preview_image_area(len(preview_sources))
    for src in preview_sources:
        with Image.open(src) as im:
            preview_buckets.append(bucket_size(*im.size, area=preview_area))
    if preview_buckets:
        # El tamaño de la preview es el de <image1>, reducido si hay más referencias.
        buckets["_custom"] = preview_buckets[0]

    # Prompts propios de las previews (Custom Prompts, hasta 4), cada uno con su nombre de muestra
    # (_custom, _custom2...). En edición van con las imágenes de referencia: todas como <image1>,
    # <image2>... de una misma edición, o una por prompt (One image per prompt).
    custom_prompts = preview_prompts.wanted(cfg, TRIGGER_WORD)
    one_per_prompt = preview_prompts.per_prompt(cfg)
    plan = preview_prompts.ref_plan(preview_sources, [s for s, _ in custom_prompts], one_per_prompt) if edit else {}
    plan_buckets = {}
    for slot, refs in plan.items():
        area = preview_image_area(len(refs))
        for src, ctrl in refs:
            with Image.open(src) as im:
                plan_buckets[ctrl] = (src, bucket_size(*im.size, area=area))
    # Latentes de referencia que ya no corresponden a las imágenes actuales.
    expected_custom_ctrls = {c for c in plan_buckets if c.startswith("_custom_ctrl")}
    preview_prompts.remove_slot_refs(CACHE_DIR, {c[:-len("_ctrl.pt")] for c in plan_buckets})

    # ── FASE 1: VAE (Qwen-Image 2.1, 64 canales, RGBA) ──────────────────────
    # El VAE va antes que el text encoder y los dos nunca coinciden en VRAM. En AMD Strix Halo
    # (gfx1151, ROCm 7.13 en Windows) subir el VAE a la GPU después del text encoder INT8 en el
    # mismo proceso rompe el driver (0xC0000005 en amdhip64_7.dll, issue 90); en un proceso limpio no.
    # The VAE runs before the text encoder, and they never share VRAM. On AMD Strix Halo (gfx1151,
    # ROCm 7.13 on Windows) moving the VAE to the GPU after the INT8 text encoder in the same process
    # crashes the driver (0xC0000005 in amdhip64_7.dll, issue 90); in a clean process it works.
    #
    # Un latente ya cacheado con el tamaño de bucket actual y más nuevo que su imagen no se
    # vuelve a codificar: relanzar el pre-caché para cambiar el prompt manual o los captions
    # solo cuesta la fase de texto. En edición, el antes se guarda como <nombre>_ctrl.pt.
    # Las imágenes de referencia de la preview de edición se codifican siempre: pueden ser otros ficheros más antiguos.
    jobs = [(target, f"{name}_latent.pt", buckets[name]) for name, target, _ in samples]
    jobs += [(control, f"{name}_ctrl.pt", ctrl_bucket(*buckets[name])) for name, _, control in samples if control]
    jobs += [(src, ctrl, bucket) for ctrl, (src, bucket) in plan_buckets.items()]

    pending = []
    for src, out, (bw, bh) in jobs:
        lat_path = os.path.join(CACHE_DIR, out)
        if (not out.startswith("_custom") and os.path.exists(lat_path) and os.path.getmtime(lat_path) > os.path.getmtime(src)
                and tuple(torch.load(lat_path, weights_only=True).shape[-2:]) == (bh // 16, bw // 16)):
            continue
        pending.append((src, out, (bw, bh)))

    if len(pending) < len(jobs):
        print("\n" + t("{n} latents already cached, skipped.", n=len(jobs) - len(pending)))
    if pending and not VAE_ONLY and vae_in_child():
        run_vae_child()
    elif pending:
        print("\n" + t("Loading {name}...", name="VAE (Qwen-Image 2.1)"), flush=True)
        vae = AutoencoderKLQwenImage21.from_pretrained(MODEL_ID, subfolder="vae", dtype=torch.bfloat16).to("cuda")
        encode_latents(vae, pending, "cuda")
        del vae
        free_vram()
    if VAE_ONLY:
        return
    remove_stale_custom_ctrls(expected_custom_ctrls)

    # ── FASE 2: TEXT ENCODER (Qwen3-VL-8B) ──────────────────────────────────
    print("\n" + t("Loading {name}...", name=f"Text Encoder (Qwen3-VL-8B {TEXT_ENCODER})"))
    pipe = DiffusionPipeline.from_pretrained(
        MODEL_ID,
        transformer=None,
        vae=None,
        text_encoder=load_text_encoder(),
        dtype=torch.bfloat16,
    )

    with torch.inference_mode():
        encode_and_save(pipe, "", "_neg")

        for slot, c_prompt in custom_prompts:
            preview_images = []
            for src, ctrl in plan.get(slot, []):
                with Image.open(src) as im:
                    preview_images.append(fit(im.convert("RGBA"), *plan_buckets[ctrl][1]))
            names = ", ".join(os.path.basename(src) for src, _ in plan.get(slot, []))
            print("[Custom Prompt Cache] " + t("Encoding: '{prompt}'", prompt=c_prompt) + (f" + {names}" if edit else ""))
            encode_and_save(pipe, c_prompt, preview_prompts.prefix(slot), images=preview_images)
            # El trainer y el servidor comparan con estos textos para saber si la caché está al día.
            preview_prompts.save_text(CACHE_DIR, slot, c_prompt)
            if not (edit and preview_images):
                imgmask = os.path.join(CACHE_DIR, f"{preview_prompts.prefix(slot)}_imgmask.pt")
                if os.path.exists(imgmask):
                    os.remove(imgmask)
        # Restos de prompts que ya no se usan.
        preview_prompts.remove_unused_prefixed(CACHE_DIR, cfg)
        if custom_prompts:
            preview_prompts.save_images_text(CACHE_DIR, PREVIEW_EDIT_IMAGES, one_per_prompt)
        elif os.path.exists(os.path.join(CACHE_DIR, "_custom_image.txt")):
            os.remove(os.path.join(CACHE_DIR, "_custom_image.txt"))

        for idx, (name, target, control) in enumerate(samples, 1):
            images = [fit(Image.open(control).convert("RGBA"), *ctrl_bucket(*buckets[name]))] if control else None
            tokens = encode_and_save(pipe, with_trigger(read_caption(name)), name, images=images)
            print(f"[{idx}/{len(samples)}] {t('Text')}: {name} | {tokens} tokens")

    del pipe
    free_vram()
    print("\n✓ " + t("Pre-caching finished! VRAM freed."))


def parse_preview_images_arg(value):
    value = (value or "").strip()
    if value.startswith("["):
        try:
            return as_image_list(json.loads(value))
        except (ValueError, TypeError):
            return []
    return as_image_list(value)


def encode_preview_prompts(cache_dir, device, items, images_arg=None):
    """
    Codifica solo los prompts propios de las previews (Custom Prompts) y, en edición, sus imágenes de
    referencia (solo si han cambiado). Lo lanza el servidor al guardar prompts o imágenes nuevos. Sin
    entrenamiento en marcha va en GPU, con el text encoder elegido para el Pre-Cache; con el
    entrenamiento en marcha va en CPU (text encoder BF16 exacto y VAE en FP32) para no tocar su VRAM,
    y el trainer relee cada embedding antes de la siguiente preview.
    """
    global CACHE_DIR
    CACHE_DIR = cache_dir
    where = device.upper().replace("CUDA", "GPU")
    requested = as_image_list(images_arg or [])
    sources = []
    if any(f.endswith("_ctrl.pt") and not cache_names.is_reserved(f) for f in os.listdir(cache_dir)):
        sources = preview_edit_sources(find_samples(), requested)

    # Las referencias de cada prompt: todas como <image1>, <image2>... o una por prompt.
    one_per_prompt = preview_prompts.per_prompt(cfg)
    plan = preview_prompts.ref_plan(sources, [s for s, _ in items], one_per_prompt)
    slot_images, ref_jobs = {}, {}
    for slot, refs in plan.items():
        area = preview_image_area(len(refs))
        slot_images[slot] = []
        for src, ctrl in refs:
            with Image.open(src) as im:
                bucket = bucket_size(*im.size, area=area)
                slot_images[slot].append(fit(im.convert("RGBA"), *bucket))
            ref_jobs[ctrl] = (src, bucket)

    # Las referencias solo se recodifican si han cambiado (o faltan).
    new_refs = bool(sources) and (
        preview_prompts.encoded_images(cache_dir) != preview_prompts.images_key(requested, one_per_prompt)
        or not all(os.path.exists(os.path.join(cache_dir, c)) for c in ref_jobs))
    if new_refs:
        # Se escriben aparte y se colocan al final junto al texto: las referencias nuevas no
        # encajan con el embedding viejo. El servidor lee "[Custom Prompt] Image/Prompt" para
        # mostrar la fase en la GUI.
        names = ", ".join(os.path.basename(p) for p in sources)
        print("[Custom Prompt] Image: " + t("Encoding the reference image on {device}: {path}", device=where, path=names), flush=True)
        vae = AutoencoderKLQwenImage21.from_pretrained(
            MODEL_ID, subfolder="vae", dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device)
        encode_latents(vae, [(src, ctrl + ".new", bucket) for ctrl, (src, bucket) in ref_jobs.items()], device)
        del vae
        free_vram()

    # El text encoder se carga una vez para todos los prompts (en CPU tarda).
    if device == "cuda":
        te = load_text_encoder()
    else:
        te = Qwen3VLForConditionalGeneration.from_pretrained(
            os.path.join(MODEL_ID, "text_encoder_BF16"), dtype=torch.bfloat16, device_map="cpu")
    pipe = DiffusionPipeline.from_pretrained(MODEL_ID, transformer=None, vae=None, text_encoder=te, dtype=torch.bfloat16)
    results = []
    for slot, prompt in items:
        print("[Custom Prompt] Prompt: " + t("Encoding the prompt on {device}: '{prompt}'", device=where, prompt=prompt), flush=True)
        with torch.inference_mode():
            embeds, mask, imgmask = pipe.encode_prompt(prompt=prompt, image=slot_images.get(slot) or None, device=device)
        if mask is None:
            mask = torch.ones(embeds.shape[:2], dtype=torch.bool)
        results.append((slot, prompt, embeds.cpu(), mask.bool().cpu(), imgmask.bool().cpu() if sources else None))
    del pipe, te
    free_vram()

    # Escrituras atómicas: las referencias nuevas y, por prompt, máscaras, texto y el embedding el
    # último, porque es el fichero que vigila el trainer.
    if new_refs:
        for name in ref_jobs:
            os.replace(os.path.join(cache_dir, name + ".new"), os.path.join(cache_dir, name))
    if one_per_prompt:
        remove_stale_custom_ctrls({"_custom_ctrl.pt"})
    else:
        remove_stale_custom_ctrls(custom_ctrl_names(len(sources)))
        preview_prompts.remove_slot_refs(cache_dir)
    preview_prompts.save_images_text(cache_dir, requested, one_per_prompt)
    for slot, prompt, embeds, mask, imgmask in results:
        name = preview_prompts.prefix(slot)
        preview_prompts.write_atomic(cache_dir, f"{name}_mask.pt", lambda f, v=mask: torch.save(v, f))
        if imgmask is not None:
            preview_prompts.write_atomic(cache_dir, f"{name}_imgmask.pt", lambda f, v=imgmask: torch.save(v, f))
        elif os.path.exists(os.path.join(cache_dir, f"{name}_imgmask.pt")):
            os.remove(os.path.join(cache_dir, f"{name}_imgmask.pt"))
        preview_prompts.save_text(cache_dir, slot, prompt)
        preview_prompts.write_atomic(cache_dir, f"{name}_embed.pt", lambda f, v=embeds: torch.save(v, f))
    print("[Custom Prompt] " + t("Ready."), flush=True)



def load_dop_encoder(device):
    """Para --dop-prompts (protección de salida): el pipeline de texto, como en el pre-caché."""
    return DiffusionPipeline.from_pretrained(MODEL_ID, transformer=None, vae=None, text_encoder=load_text_encoder(),
                                             dtype=torch.bfloat16)


def save_dop_prompt(pipe, name, prompt):
    with torch.inference_mode():
        encode_and_save(pipe, prompt, name)

if __name__ == "__main__":
    import output_preservation
    # --dop-prompts: prompts de clase de la protección de salida (los codifica antes de entrenar).
    if output_preservation.dop_job(sys.argv):
        CACHE_DIR = output_preservation.dop_job(sys.argv)[0]
    if output_preservation.run_encoder_job(sys.argv, load_dop_encoder, save=save_dop_prompt):
        sys.exit(0)
    prompts_only = preview_prompts.parse_prompts_only(sys.argv)
    if prompts_only:
        # --prompts-only <carpeta de caché> <cuda|cpu> <json [[slot, prompt con el trigger ya puesto], ...]> [<json rutas>]
        encode_preview_prompts(*prompts_only)
    else:
        preprocess_qwen_image21()
