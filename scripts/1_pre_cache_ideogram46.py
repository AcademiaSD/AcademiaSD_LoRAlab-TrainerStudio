# -*- coding: utf-8 -*-
"""
1_pre_cache_ideogram46.py — Pre-caché de latentes + embeddings para Ideogram 4.6
Pre-cache of latents + embeddings for Ideogram 4.6

Lee configuración desde pre_cache_settings_ideogram46.json si existe.
Reads configuration from pre_cache_settings_ideogram46.json if present.

Dos tipos de LoRA / Two LoRA types:
  normal  cada imagen con su caption (texto o el JSON nativo de Ideogram, con cajas).
  edit    pares nombre_before / nombre_after con la instrucción en nombre.txt. La imagen de antes
          va al transformer como tokens de referencia (parches 4x4 del latente), como en el
          pipeline oficial; el text encoder solo lee la instrucción.
"""
import os
import gc
import math
import json
import warnings
import torch
import torchvision.transforms.functional as F_vision
from PIL import Image
from diffusers import AutoencoderKLFlux2
from transformers import AutoTokenizer, Qwen3VLModel
import logging
import sys
import cache_names
from i18n import t
import settings_limits
import preview_prompts
import ideogram46_model as I46
from text_io import read_text_file
from project_layout import resolve_cache_dir, resolve_model_dir, resolve_output_dir

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# NF4 en CPU (prompt manual durante el entrenamiento): bitsandbytes avisa de que no usa el kernel rápido.
warnings.filterwarnings("ignore", message=".*is not aligned for fast kernel.*")

# Copia sin cambios del repo oficial ideogram-ai/Ideogram-4.6-dev-nf4 (transformer y text encoder ya
# cuantizados por Ideogram), sin el gate de licencia: no hace falta token. La licencia de Ideogram sigue.
HF_REPO_ID = "AcademiaSD/Ideogram-4.6-dev-NF4-for-LoRA-Training"

# ── DEFAULTS / VALORES POR DEFECTO ──────────────────────────────────────────
DEFAULTS = {
    "model_id": "Models/Ideogram46-NF4",
    "dataset_path": "./dataset",
    "cache_dir": "./Cache_Data/cached_data_ideogram46",
    "target_area": 1024 * 1024,
    "max_side": 2048,
    "multiple": 16,
    "project_name": "",
    "trigger_word": "",
    "preview_custom_prompt": "",
    "preview_edit_image": "",
    "preview_edit_images": [],
    "lora_type": "normal",
}

PREVIEW_MAX = 4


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
CONFIG_PATH = os.environ.get("LORALAB_PRECACHE_CONFIG") or "settings/pre_cache_settings_ideogram46.json"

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
TRIGGER_WORD = cfg.get("trigger_word", "")
PROJECT_NAME = cfg.get("project_name", "").strip()
PREVIEW_CUSTOM_PROMPT = cfg.get("preview_custom_prompt", "").strip()
# "normal" (imagen + caption) o "edit" (pares nombre_before / nombre_after + instrucción).
LORA_TYPE = cfg.get("lora_type", DEFAULTS["lora_type"])
# Solo edición: imágenes de referencia (fuera del dataset) para ver en las previews cómo aplica el efecto.
PREVIEW_EDIT_IMAGES = config_preview_images(cfg) if LORA_TYPE == "edit" else []

# Formato automático de carpeta de caché según nombre del proyecto
CACHE_DIR = str(resolve_cache_dir(f"./cached_data_ideogram46_{PROJECT_NAME}" if PROJECT_NAME else cfg.get("cache_dir"), DEFAULTS["cache_dir"]))

# VAE 8x + parches 2x2 en el transformer: lados múltiplos de 16 px. Las referencias van en parches 4x4:
# múltiplos de 32 (en edición el bucket se sube a 32 para que antes y después compartan tamaño).
if MULTIPLE not in (16, 32, 64):
    print("⚠ " + t("Invalid Multiple {n}. Using 16.", n=MULTIPLE))
    MULTIPLE = 16

print(f"  {t('Model ID'):<22}: {MODEL_ID}")
print(f"  {t('Project Name'):<22}: {PROJECT_NAME if PROJECT_NAME else t('(Default)')}")
print(f"  {t('Trigger Word'):<22}: {TRIGGER_WORD}")
print(f"  {t('Dataset Path'):<22}: {DATASET_PATH}")
print(f"  {t('Cache Dir'):<22}: {CACHE_DIR}")
print(f"  {t('Target Area'):<22}: {TARGET_AREA} px²")
print(f"  {t('Max Side'):<22}: {MAX_SIDE}")
print(f"  {t('Multiple'):<22}: {MULTIPLE}")

os.makedirs(DATASET_PATH, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)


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


def bucket_size(w: int, h: int, area=None, multiple=None):
    area = TARGET_AREA if area is None else area
    multiple = MULTIPLE if multiple is None else multiple
    ar = w / h
    bh = math.sqrt(area / ar)
    bw = ar * bh
    bw = max(multiple, round(bw / multiple) * multiple)
    bh = max(multiple, round(bh / multiple) * multiple)
    if max(bw, bh) > MAX_SIDE:
        s = MAX_SIDE / max(bw, bh)
        bw = max(multiple, int(bw * s) // multiple * multiple)
        bh = max(multiple, int(bh * s) // multiple * multiple)
    return bw, bh


def ensure_model_downloaded(local_path, repo_id):
    if (os.path.exists(os.path.join(local_path, "model_index.json"))
            and os.path.exists(os.path.join(local_path, "text_encoder", "config.json"))):
        print("✓ " + t("Local model found at: {path}", path=local_path))
        return local_path

    print("⚠ " + t("Local model not found at: {path}", path=local_path))
    print("  " + t("Downloading from Hugging Face: {repo}", repo=repo_id))

    enable_hf_file_progress()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError(t("huggingface_hub is required. Install it with: pip install huggingface_hub"))

    # Las imágenes de ejemplo y el LoRA del magic prompt (~3 GB) no hacen falta para entrenar.
    downloaded_path = snapshot_download(
        repo_id=repo_id,
        local_dir=local_path,
        token=get_hf_token(),
        max_workers=2,
        ignore_patterns=["assets/*", "magic_prompt_lora/*"],
    )
    print("✓ " + t("Model downloaded to: {path}", path=downloaded_path))
    return downloaded_path


def with_trigger(prompt):
    # La palabra clave delante; en un caption JSON, dentro (ideogram46_model.with_trigger).
    return I46.with_trigger(prompt, TRIGGER_WORD)


def load_text_encoder(device):
    # Qwen3-VL-8B en NF4 (~5.5 GB). Solo se usan sus capas de texto. En CPU también funciona, mucho más lento.
    te = Qwen3VLModel.from_pretrained(MODEL_ID, subfolder="text_encoder", dtype=torch.bfloat16, device_map=device)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    return te, tok


def encode_text(te, tok, prompt, device, with_references=False):
    # Como el pipeline oficial: salidas de 13 capas de Qwen3-VL concatenadas, sin relleno: [tokens, 53248].
    # Con imágenes de referencia (edición) el prompt no abre el turno del asistente.
    return I46.encode_text(te, tok, prompt, with_references, device)


def fit(img, bw, bh):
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
    paths = PREVIEW_EDIT_IMAGES if image_paths is None else as_image_list(image_paths)
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print("⚠ " + t("Preview reference image not found (it is skipped; later image numbers shift): {path}", path=", ".join(missing)))
    paths = [p for p in paths if os.path.exists(p)][:PREVIEW_MAX]
    if paths:
        return paths
    return [samples[0][2]] if samples and samples[0][2] else []


def preview_image_area(count):
    # Las referencias cuestan 4 veces menos tokens que la salida: todas al área de entrenamiento.
    return TARGET_AREA


def custom_ctrl_name(index):
    return "_custom_ctrl.pt" if index == 0 else f"_custom_ctrl_{index + 1}.pt"


def custom_ctrl_names(count):
    return {custom_ctrl_name(i) for i in range(count)}


def remove_stale_custom_ctrls(expected):
    for f in os.listdir(CACHE_DIR):
        if f.startswith("_custom_ctrl") and f.endswith(".pt") and f not in expected:
            os.remove(os.path.join(CACHE_DIR, f))


def encode_latents(vae, jobs, device):
    """
    Como el pipeline oficial: media del VAE (32 canales), normalizada con las estadísticas de Ideogram 4.6.
    Objetivo -> tokens de salida [H/16, W/16, 128]; referencia (_ctrl) -> tokens de 4x4 [H/32, W/32, 512].
    """
    with torch.inference_mode():
        for idx, (src, out, (bw, bh)) in enumerate(jobs, 1):
            img = fit(Image.open(src).convert("RGB"), bw, bh)

            img_tensor = F_vision.pil_to_tensor(img).unsqueeze(0)
            img_tensor = (img_tensor.float() / 127.5) - 1.0
            img_tensor = img_tensor.to(device, dtype=vae.dtype)

            zn = I46.normalize_latent(vae.encode(img_tensor).latent_dist.mode())
            is_ref = "_ctrl" in out
            tokens = I46.reference_tokens(zn) if is_ref else I46.output_tokens(zn)
            latent = tokens[0].to(torch.bfloat16)

            # Escritura atómica: el trainer puede estar leyendo la caché.
            tmp = os.path.join(CACHE_DIR, out + ".tmp")
            torch.save(latent.cpu(), tmp)
            os.replace(tmp, os.path.join(CACHE_DIR, out))
            del img_tensor, zn, latent

            print(f"[{idx}/{len(jobs)}] {t('Image')}: {os.path.basename(src)} -> {out} | {bw}x{bh}", flush=True)


def grid_of(out, bw, bh):
    """Rejilla de tokens que tendrá un fichero de la caché: 16 px por token, o 32 en las referencias."""
    px = I46.REF_PATCH * 8 if "_ctrl" in out else I46.PATCH * 8
    return bh // px, bw // px


def preprocess_ideogram46():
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

    # En edición la referencia va en parches de 32 px: el bucket entero en múltiplos de 32 para que la
    # imagen de antes y la de después tengan exactamente el mismo tamaño.
    multiple = max(MULTIPLE, 32) if edit else MULTIPLE

    # El trainer carga todo lo que haya en la caché: se quitan las muestras que ya no están en el
    # dataset y, al pasar de edición a normal, los antes (_ctrl).
    suffixes = ("latent", "embed") + (("ctrl",) if edit else ())
    expected = {f"{name}_{suffix}.pt" for name, _, _ in samples for suffix in suffixes}
    stale = [f for f in os.listdir(CACHE_DIR) if f.endswith(".pt") and not cache_names.is_reserved(f) and f not in expected]
    for f in stale:
        os.remove(os.path.join(CACHE_DIR, f))
    if stale:
        print("  " + t("Removed {n} stale cache files", n=len(stale)))

    ensure_model_downloaded(local_path=MODEL_ID, repo_id=HF_REPO_ID)

    # Bucket de cada muestra: lo fija el después (o la imagen); el antes se ajusta al mismo tamaño.
    buckets = {}
    for name, target, _ in samples:
        with Image.open(target) as im:
            buckets[name] = bucket_size(*im.size, multiple=multiple)
    preview_sources = preview_edit_sources(samples) if edit else []

    # ── FASE 1: TEXT ENCODER (Qwen3-VL-8B NF4) ──────────────────────────────
    # El text encoder y el VAE nunca coinciden en VRAM. Ideogram 4.6 no usa prompt negativo (sin CFG).
    print("\n" + t("Loading {name}...", name="Text Encoder (Qwen3-VL-8B NF4)"))
    te, tok = load_text_encoder("cuda")

    # Prompts propios de las previews (Custom Prompts, hasta 4), cada uno con su nombre de muestra
    # (_custom, _custom2...). En edición comparten las imágenes de referencia (_custom_ctrl*.pt).
    custom_prompts = preview_prompts.wanted(cfg, TRIGGER_WORD, add_trigger=with_trigger)
    for slot, c_prompt in custom_prompts:
        print("[Custom Prompt Cache] " + t("Encoding: '{prompt}'", prompt=c_prompt) + (f" + {', '.join(os.path.basename(p) for p in preview_sources)}" if edit else ""))
        torch.save(encode_text(te, tok, c_prompt, "cuda", with_references=edit and bool(preview_sources)),
                   os.path.join(CACHE_DIR, f"{preview_prompts.prefix(slot)}_embed.pt"))
        # El trainer y el servidor comparan con estos textos para saber si la caché está al día.
        preview_prompts.save_text(CACHE_DIR, slot, c_prompt)
    # Restos de prompts que ya no se usan.
    preview_prompts.remove_unused_prefixed(CACHE_DIR, cfg)
    # Imágenes de referencia de cada prompt: todas como image 1, image 2... o una por prompt
    # (One image per prompt).
    one_per_prompt = preview_prompts.per_prompt(cfg)
    plan = preview_prompts.ref_plan(preview_sources, [s for s, _ in custom_prompts], one_per_prompt) if edit else {}
    plan_buckets = {}
    for slot, refs in plan.items():
        for src, ctrl in refs:
            with Image.open(src) as im:
                plan_buckets[ctrl] = (src, bucket_size(*im.size, area=preview_image_area(len(refs)), multiple=32))
    if custom_prompts:
        preview_prompts.save_images_text(CACHE_DIR, PREVIEW_EDIT_IMAGES, one_per_prompt)
    elif os.path.exists(os.path.join(CACHE_DIR, "_custom_image.txt")):
        os.remove(os.path.join(CACHE_DIR, "_custom_image.txt"))
    expected_custom_ctrls = {c for c in plan_buckets if c.startswith("_custom_ctrl")}
    preview_prompts.remove_slot_refs(CACHE_DIR, {c[:-len("_ctrl.pt")] for c in plan_buckets})

    for idx, (name, _, _) in enumerate(samples, 1):
        embed = encode_text(te, tok, with_trigger(read_caption(name)), "cuda", with_references=edit)
        torch.save(embed, os.path.join(CACHE_DIR, f"{name}_embed.pt"))
        print(f"[{idx}/{len(samples)}] {t('Text')}: {name} | {embed.shape[0]} tokens")

    del te, tok
    free_vram()

    # ── FASE 2: VAE (FLUX.2, 32 canales) ────────────────────────────────────
    # Un latente ya cacheado con el tamaño de bucket actual y más nuevo que su imagen no se
    # vuelve a codificar: relanzar el pre-caché para cambiar el prompt manual o los captions
    # solo cuesta la fase de texto. En edición, el antes se guarda como <nombre>_ctrl.pt.
    # Las imágenes de las previews de edición se codifican siempre: pueden ser otros ficheros más antiguos.
    jobs = [(target, f"{name}_latent.pt", buckets[name]) for name, target, _ in samples]
    jobs += [(control, f"{name}_ctrl.pt", buckets[name]) for name, _, control in samples if control]
    jobs += [(src, ctrl, bucket) for ctrl, (src, bucket) in plan_buckets.items()]

    pending = []
    for src, out, (bw, bh) in jobs:
        lat_path = os.path.join(CACHE_DIR, out)
        if (not out.startswith("_custom") and os.path.exists(lat_path) and os.path.getmtime(lat_path) > os.path.getmtime(src)
                and tuple(torch.load(lat_path, weights_only=True).shape[:2]) == grid_of(out, bw, bh)):
            continue
        pending.append((src, out, (bw, bh)))

    if len(pending) < len(jobs):
        print("\n" + t("{n} latents already cached, skipped.", n=len(jobs) - len(pending)))
    if not pending:
        remove_stale_custom_ctrls(expected_custom_ctrls)
        print("\n✓ " + t("Pre-caching finished!"))
        return

    print("\n" + t("Loading {name}...", name="VAE (FLUX.2)"))
    vae = AutoencoderKLFlux2.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.bfloat16).to("cuda")
    encode_latents(vae, pending, "cuda")
    remove_stale_custom_ctrls(expected_custom_ctrls)
    del vae
    free_vram()
    print("\n✓ " + t("Pre-caching finished! VRAM freed."))


def encode_preview_prompts(cache_dir, device, items, images_arg=None):
    """
    Codifica solo los prompts propios de las previews (Custom Prompts) y, en edición, sus imágenes de
    referencia (solo si han cambiado). Lo lanza el servidor al guardar prompts o imágenes nuevos: sin
    entrenamiento en marcha va en GPU; con el entrenamiento en marcha, en CPU para no tocar su VRAM.
    El trainer relee cada embedding antes de la siguiente preview.
    """
    global CACHE_DIR
    CACHE_DIR = cache_dir
    where = device.upper().replace("CUDA", "GPU")
    requested = as_image_list(images_arg or [])
    has_image = any(f.endswith("_ctrl.pt") and not cache_names.is_reserved(f) for f in os.listdir(cache_dir))
    sources = preview_edit_sources(find_samples(), requested) if has_image else []
    # Las referencias de cada prompt: todas como image 1, image 2... o una por prompt.
    one_per_prompt = preview_prompts.per_prompt(cfg)
    ref_jobs = {}
    for slot, refs in preview_prompts.ref_plan(sources, [s for s, _ in items], one_per_prompt).items():
        for src, ctrl in refs:
            with Image.open(src) as im:
                ref_jobs[ctrl] = (src, bucket_size(*im.size, area=preview_image_area(len(refs)), multiple=32))

    # Las referencias solo se recodifican si han cambiado (o faltan).
    new_refs = bool(sources) and (
        preview_prompts.encoded_images(cache_dir) != preview_prompts.images_key(requested, one_per_prompt)
        or not all(os.path.exists(os.path.join(cache_dir, c)) for c in ref_jobs))
    if new_refs:
        # Se escribe aparte y se coloca al final junto al texto.
        # El servidor lee las líneas "[Custom Prompt] Image/Prompt" para mostrar la fase en la GUI.
        print("[Custom Prompt] Image: " + t("Encoding the reference image on {device}: {path}", device=where, path=", ".join(os.path.basename(p) for p in sources)), flush=True)
        vae = AutoencoderKLFlux2.from_pretrained(
            MODEL_ID, subfolder="vae", torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device)
        encode_latents(vae, [(src, ctrl + ".new", bucket) for ctrl, (src, bucket) in ref_jobs.items()], device)
        del vae
        free_vram()

    # El text encoder se carga una vez para todos los prompts (en CPU tarda).
    te, tok = load_text_encoder(device)
    results = []
    for slot, prompt in items:
        print("[Custom Prompt] Prompt: " + t("Encoding the prompt on {device}: '{prompt}'", device=where, prompt=prompt), flush=True)
        results.append((slot, prompt, encode_text(te, tok, prompt, device, with_references=bool(sources))))
    del te, tok
    free_vram()

    # Escrituras atómicas: las referencias nuevas y, por prompt, el texto y el embedding el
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
    for slot, prompt, embeds in results:
        preview_prompts.save_text(cache_dir, slot, prompt)
        preview_prompts.write_atomic(cache_dir, f"{preview_prompts.prefix(slot)}_embed.pt",
                                     lambda f, v=embeds: torch.save(v, f))
    print("[Custom Prompt] " + t("Ready."), flush=True)


if __name__ == "__main__":
    import output_preservation
    # --dop-prompts: prompts de clase de la protección de salida (los codifica antes de entrenar).
    if output_preservation.dop_job(sys.argv):
        CACHE_DIR = output_preservation.dop_job(sys.argv)[0]
    if output_preservation.run_encoder_job(sys.argv, load_text_encoder, save=lambda h, n, p: torch.save(encode_text(h[0], h[1], p, "cuda"), os.path.join(CACHE_DIR, n + "_embed.pt"))):
        sys.exit(0)
    prompts_only = preview_prompts.parse_prompts_only(sys.argv)
    if prompts_only:
        # --prompts-only <carpeta de caché> <cuda|cpu> <json [[slot, prompt con el trigger ya puesto], ...]> [<json rutas>]
        encode_preview_prompts(*prompts_only)
    else:
        preprocess_ideogram46()
