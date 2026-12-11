# -*- coding: utf-8 -*-
"""
0_caption_ideogram4.py — Captions automáticos del dataset con Qwen3-VL-8B
Dataset auto-captioning with Qwen3-VL-8B

Un .txt por imagen. La palabra trigger va siempre al principio.
One .txt per image. The trigger word always goes first.

Tres estilos / Three styles:
  json           el caption estructurado nativo de Ideogram 4 (el formato de Ideogram 4.5 y FLUX.3
                 Image), con una caja por cada sujeto, objeto y texto.
  json_detailed  lo mismo, y además una caja por cada parte de cada persona o animal (cara, nariz,
                 orejas, manos, piernas...), prenda y accesorio: para LoRAs de edición.
  natural        un párrafo de descripción.

Los captions JSON se hacen en dos pasadas: el caption con sus cajas y un OCR que lee cada rótulo con
su caja (en una sola pasada el modelo se deja muchos textos en escenas cargadas). El resultado se
guarda en el formato oficial: claves en su orden, cajas [y1, x1, y2, x2] en 0-1000, sin repetidos.
Qwen3-VL localiza en su formato nativo [x1, y1, x2, y2]; aquí se le da la vuelta.

Usa el captioner compartido con los demás entrenadores: el text encoder NF4 del repo de Qwen-Image
2.1 (Qwen3-VL-8B-Instruct, ~5.5 GB de VRAM). El text encoder de Ideogram 4 es el mismo modelo sin
lm_head, así que no puede escribir. La primera vez se descargan solo text_encoder_NF4/ y processor/
(~5 GB) a Models/Captioner-Qwen3-VL-8B/.

Lee caption_settings_ideogram4.json; la ruta del dataset y el trigger salen de
pre_cache_settings_ideogram4.json.
"""
import os
import re
import sys
import json
import time
import warnings

import torch
from PIL import Image
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, StoppingCriteria, StoppingCriteriaList
from i18n import t
from text_io import read_text_file
from project_layout import resolve_model_dir

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# NF4: las capas de visión (4304) no son múltiplo de 64 y usan el kernel general; solo cambia la velocidad.
warnings.filterwarnings("ignore", message=".*is not aligned for fast kernel.*")

DEFAULTS = {
    "captioner_dir": "Models/Captioner-Qwen3-VL-8B",
    "dataset_path": "./dataset",
    "trigger_word": "",
    "caption_style": "json",
    "caption_prompt": (
        "Describe this image for training a text-to-image model, in at most 150 words. "
        "One single paragraph of plain prose, no lists and no preamble. Cover the main "
        "subject and what they are doing, their appearance, hair and clothing, the pose, "
        "the framing and camera angle, the setting and background, the lighting and the "
        "colors. Do not invent a name and do not mention that this is an image or a photo."
    ),
    # Estilo natural: 150 palabras son ~200 tokens. Los JSON con cajas usan su propio límite.
    "max_new_tokens": 300,
    "temperature": 0.3,
    # Lado largo de la copia EN MEMORIA que ve el modelo; el fichero del dataset no se toca.
    # Más píxeles = más tokens de visión y un prefill más lento. 0 = sin reescalar.
    "max_image_side": 1024,
    # False = no toca las imágenes que ya tienen un .txt con contenido.
    "overwrite": True,
}

JSON_MAX_TOKENS = 4096

# Prompts de los estilos JSON, los mismos de la interfaz: si los ajustes no traen uno (o traen el de
# texto normal), el modelo escribiría prosa y no habría caption de Ideogram.
JSON_PROMPTS = {
    "json": (
        "Write a structured JSON caption of this image for the Ideogram 4 image model. Output ONE minified JS"
        "ON object on a single line (no line breaks, no indentation, no markdown, no comments), with the keys"
        " in this order:\n{\"high_level_description\":\"...\",\"style_description\":{...},\"compositional_deconstruct"
        "ion\":{\"background\":\"...\",\"elements\":[...]}}\n\nhigh_level_description: one sentence, at most 50 words,"
        " that starts with the main subject and names the medium (photograph, illustration, painting, 3D rend"
        "er, graphic design...). No \"this image shows\".\n\nstyle_description: for a photograph use exactly the "
        "keys aesthetics, lighting, photo, medium, color_palette, with medium \"photograph\" and photo describi"
        "ng the camera, lens and framing you see, e.g. \"50mm lens, eye-level, medium shot, shallow depth of f"
        "ield\". For anything else use exactly aesthetics, lighting, medium, art_style, color_palette, with me"
        "dium one of illustration, painting, 3d_render, graphic_design, anime, pixel_art. color_palette: 3 to"
        " 8 uppercase #RRGGBB colors that dominate the image.\n\nbackground: only the scene shell: sky, clouds,"
        " horizon, distant scenery, weather, the floor or ground surface, walls or studio backdrop, ambient l"
        "ight. Never people, animals, furniture, vehicles, signs or other objects that could be placed one by"
        " one.\n\nelements: one element for every distinct person, animal, object and every piece of legible te"
        "xt you can see, the main subject first, then every text element, then the other objects from most to"
        " least important. Include small secondary objects too (cups, glasses, bags, plants, lamps, vehicles,"
        " signs, icons). Every sign, poster, label, shop name or screen with readable characters is a text el"
        "ement, with the characters copied exactly in their own script (Korean, Chinese, Japanese and Arabic "
        "stay as they are). At most 40 elements, and each one appears only once: never repeat an element, a b"
        "ox or a description; when every element is written, close the list. A dense group of similar things "
        "(a crowd far away, a shelf of books, a row of identical vases, a pile of fruit) is ONE element for t"
        "he whole group, and the repeated parts of one thing (fence posts, windows of a facade, tiles, bricks"
        ", steps, lights of a chandelier) are described inside one element, never listed one by one. No eleme"
        "nt covers the whole frame or describes the whole scene: that is the background or the high_level_des"
        "cription. A single subject is ONE element: a person's hair, clothes, accessories and anything they h"
        "old go inside that person's desc, not as separate elements. Never make elements for the sky, the gro"
        "und or the walls.\n- Object: {\"type\":\"obj\",\"bbox_2d\":[x1,y1,x2,y2],\"desc\":\"...\"}\n- Text: {\"type\":\"tex"
        "t\",\"bbox_2d\":[x1,y1,x2,y2],\"text\":\"exact characters, use \\n for line breaks\",\"desc\":\"font style, wei"
        "ght, color and position\"}\ndesc: 25 to 60 words (never more than 60), starting with what the element "
        "is, then color, material, shape, pose, expression and position relative to other elements. Describe "
        "what is physically visible; avoid words like stunning, vibrant, radiant, luminous; do not mention sh"
        "adows, bokeh, focus or lens inside a desc.\n\nbbox_2d: the tight box around the element in THIS image,"
        " [x1, y1, x2, y2] with x from left (0) to right (1000) and y from top (0) to bottom (1000) of the im"
        "age. Every box must match where the element really is."
    ),
    "json_detailed": (
        "Write a structured JSON caption of this image for the Ideogram 4 image model. Output ONE minified JS"
        "ON object on a single line (no line breaks, no indentation, no markdown, no comments), with the keys"
        " in this order:\n{\"high_level_description\":\"...\",\"style_description\":{...},\"compositional_deconstruct"
        "ion\":{\"background\":\"...\",\"elements\":[...]}}\n\nhigh_level_description: one sentence, at most 50 words,"
        " that starts with the main subject and names the medium (photograph, illustration, painting, 3D rend"
        "er, graphic design...). No \"this image shows\".\n\nstyle_description: for a photograph use exactly the "
        "keys aesthetics, lighting, photo, medium, color_palette, with medium \"photograph\" and photo describi"
        "ng the camera, lens and framing you see, e.g. \"50mm lens, eye-level, medium shot, shallow depth of f"
        "ield\". For anything else use exactly aesthetics, lighting, medium, art_style, color_palette, with me"
        "dium one of illustration, painting, 3d_render, graphic_design, anime, pixel_art. color_palette: 3 to"
        " 8 uppercase #RRGGBB colors that dominate the image.\n\nbackground: only the scene shell: sky, clouds,"
        " horizon, distant scenery, weather, the floor or ground surface, walls or studio backdrop, ambient l"
        "ight. Never people, animals, furniture, vehicles, signs or other objects that could be placed one by"
        " one.\n\nelements: one element for every distinct person, animal, object and every piece of legible te"
        "xt you can see, the main subject first, then every text element, then the other objects from most to"
        " least important. Include small secondary objects too (cups, glasses, bags, plants, lamps, vehicles,"
        " signs, icons). Every sign, poster, label, shop name or screen with readable characters is a text el"
        "ement, with the characters copied exactly in their own script (Korean, Chinese, Japanese and Arabic "
        "stay as they are). At most 60 elements, and each one appears only once: never repeat an element, a b"
        "ox or a description; when every element is written, close the list. A dense group of similar things "
        "(a crowd far away, a shelf of books, a row of identical vases, a pile of fruit) is ONE element for t"
        "he whole group, and the repeated parts of one thing (fence posts, windows of a facade, tiles, bricks"
        ", steps, lights of a chandelier) are described inside one element, never listed one by one. No eleme"
        "nt covers the whole frame or describes the whole scene: that is the background or the high_level_des"
        "cription. For every person and animal, first add ONE element for the whole subject, then a separate "
        "element with its own tight box for EACH visible part: head, face, hair, eyes, eyebrows, nose, mouth,"
        " ears, neck, each hand, each arm, each leg, each foot, tail, wings; then one element for EACH clothi"
        "ng item (shirt, jacket, dress, trousers, shoes, hat...) and EACH accessory (glasses, earrings, neckl"
        "ace, watch, bag...). Name in each desc whose part it is, e.g. 'Nose of the woman in the red dress'. "
        "Large objects can also be split into their main parts (wheels and doors of a car, screen of a laptop"
        "). Never make elements for the sky, the ground or the walls.\n- Object: {\"type\":\"obj\",\"bbox_2d\":[x1,y"
        "1,x2,y2],\"desc\":\"...\"}\n- Text: {\"type\":\"text\",\"bbox_2d\":[x1,y1,x2,y2],\"text\":\"exact characters, use "
        "\\n for line breaks\",\"desc\":\"font style, weight, color and position\"}\ndesc: 25 to 60 words (never mor"
        "e than 60), starting with what the element is, then color, material, shape, pose, expression and pos"
        "ition relative to other elements. Describe what is physically visible; avoid words like stunning, vi"
        "brant, radiant, luminous; do not mention shadows, bokeh, focus or lens inside a desc.\n\nbbox_2d: the "
        "tight box around the element in THIS image, [x1, y1, x2, y2] with x from left (0) to right (1000) an"
        "d y from top (0) to bottom (1000) of the image. Every box must match where the element really is."
    ),
}

OCR_PROMPT = (
    "Read every piece of legible text in this image: signs, shop names, posters, labels, screens, prices, logos "
    "with letters, license plates. Go through the whole image from left to right and from top to bottom. Each "
    "complete sign or text block is ONE item, with all its lines together and \\n between lines; never one item per "
    "word. Copy the characters exactly in their own script (Korean, Chinese, Japanese and Arabic stay as they are). "
    "At most 40 items. If there is no legible text, output [].\n"
    'Output a JSON list and nothing else: [{"bbox_2d":[x1,y1,x2,y2],"text":"..."}, ...] with x from the left edge (0) '
    "to the right edge (1000) and y from the top edge (0) to the bottom edge (1000)."
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")

PRECACHE_CONFIG = "settings/pre_cache_settings_ideogram4.json"
CONFIG_PATH = "settings/caption_settings_ideogram4.json"
HF_REPO_ID = "AcademiaSD/Qwen-Image-2.1-NF4-for-LoRA-Training"


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception:
        return {}


def load_config():
    cfg = dict(DEFAULTS)
    precache = read_json(PRECACHE_CONFIG)
    for key in ("dataset_path", "trigger_word"):
        if precache.get(key):
            cfg[key] = precache[key]
    cfg.update({k: v for k, v in read_json(CONFIG_PATH).items() if v != ""})
    style = str(cfg.get("caption_style", "json"))
    if style.startswith("json"):
        key = style if style in JSON_PROMPTS else "json"
        prompt = str(cfg.get("caption_prompt_" + key) or cfg.get("caption_prompt") or "")
        if "compositional_deconstruction" not in prompt:
            prompt = JSON_PROMPTS[key]
        cfg["caption_prompt"] = prompt
    return cfg


def enable_hf_file_progress():
    # Lanzado desde la GUI la salida no es una terminal y tqdm se desactiva: la descarga del captioner
    # (~5 GB) parecería colgada. Se fuerzan las barras de progreso por fichero (en bytes).
    import logging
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


def load_captioner(captioner_dir):
    captioner_dir = str(resolve_model_dir(captioner_dir, "Models/Captioner-Qwen3-VL-8B"))
    path = os.path.join(captioner_dir, "text_encoder_NF4")
    if not os.path.exists(os.path.join(path, "config.json")):
        print(t("Downloading the captioner from Hugging Face: {repo} (~5 GB)", repo=HF_REPO_ID), flush=True)
        enable_hf_file_progress()
        token = read_json("settings/HF_token.json").get("token", "").strip() or None
        snapshot_download(repo_id=HF_REPO_ID, local_dir=captioner_dir, token=token, max_workers=2,
                          allow_patterns=["text_encoder_NF4/*", "processor/*"])

    print(t("Loading {name}...", name="Qwen3-VL-8B (NF4)"), flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    processor = AutoProcessor.from_pretrained(os.path.join(captioner_dir, "processor"))
    print(f"{t('Ready.')} VRAM: {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    return model, processor


def shrink(image, max_side):
    if max_side <= 0 or max(image.size) <= max_side:
        return image
    scale = max_side / max(image.size)
    return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)


def clean_caption(text):
    text = " ".join(text.split())
    for prefix in ("The image shows ", "This image shows ", "The image depicts ", "This image depicts ",
                   "The photo shows ", "In this image, ", "In the image, ", "Sure, ", "Certainly, ", "Here is a "):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):]
            text = text[:1].upper() + text[1:]
            break
    return text.strip().strip('"')


class StopOnLoop(StoppingCriteria):
    """En escenas cargadas el modelo a veces repite un elemento sin fin: se corta cuando el mismo
    "desc" aparece tres veces. El JSON se cierra después y lo repetido se quita."""
    def __init__(self, tokenizer, start):
        self.tokenizer, self.start = tokenizer, start

    def __call__(self, input_ids, scores, **kwargs):
        if input_ids.shape[1] % 32:
            return False
        text = self.tokenizer.decode(input_ids[0][self.start:], skip_special_tokens=True)
        descs = re.findall(r'"(?:desc|text)"\s*:\s*"([^"]{12,})"', text[-6000:])
        return len(descs) >= 3 and descs.count(descs[-1]) >= 3


def generate(model, processor, image, prompt, max_new_tokens, temperature):
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda")
    stop = StoppingCriteriaList([StopOnLoop(processor.tokenizer, inputs["input_ids"].shape[1])])
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                             temperature=max(temperature, 1e-4), top_p=0.9, repetition_penalty=1.05,
                             stopping_criteria=stop)
    return processor.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# ── Lectura tolerante del JSON ───────────────────────────────────────────────

def close_json(text):
    """Cierra la cadena, las listas y los objetos que hayan quedado abiertos."""
    stack, in_str, esc = [], False, False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    text = re.sub(r"[,:\s]+$", "", text + ('"' if in_str else ""))
    return text + "".join(reversed(stack))


def repair_tail(fragment):
    """Un JSON cortado: se cierra, quitando elementos del final hasta que sea válido."""
    while True:
        try:
            return json.loads(close_json(fragment))
        except ValueError:
            k = max(fragment.rfind("},"), fragment.rfind("}]"))
            if k <= 0:
                return None
            fragment = fragment[:k + 1]


def loads_caption(text):
    """El caption llega a veces partido en varios objetos, sin cerrar o las dos cosas: se juntan los
    trozos y el último se cierra."""
    text = re.sub(r"```(?:json)?", "", text)
    dec, merged, i = json.JSONDecoder(), {}, text.find("{")
    while i >= 0:
        try:
            obj, i = dec.raw_decode(text, i)
        except ValueError:
            obj, i = repair_tail(text[i:]), -1
        if isinstance(obj, dict):
            merged.update(obj)
        if i >= 0:
            i = text.find("{", i)
    if not isinstance(merged.get("compositional_deconstruction"), dict):
        raise ValueError(t("JSON without the Ideogram caption keys"))
    return merged


def loads_list(text):
    start = text.find("[")
    if start < 0:
        return []
    try:
        items = json.loads(text[start:text.rfind("]") + 1])
    except ValueError:
        items = repair_tail(text[start:]) or []
    return [it for it in items if isinstance(it, dict) and isinstance(it.get("bbox_2d"), list) and len(it["bbox_2d"]) == 4]


# ── Caption JSON ─────────────────────────────────────────────────────────────

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda q: max(0, q[2] - q[0]) * max(0, q[3] - q[1])
    inter = ix * iy
    return inter / max(1, area(a) + area(b) - inter)


def merge_ocr(elements, texts):
    """Los textos del OCR corrigen los caracteres del elemento de texto con el que se solapan; los que
    no se solapan con ninguno se añaden detrás del sujeto principal."""
    added = []
    for x in texts:
        boxed = [e for e in elements if e.get("type") == "text" and isinstance(e.get("bbox_2d"), list) and len(e["bbox_2d"]) == 4]
        match = max(boxed, key=lambda e: iou(e["bbox_2d"], x["bbox_2d"]), default=None)
        if match is not None and iou(match["bbox_2d"], x["bbox_2d"]) > 0.3:
            match["text"] = str(x.get("text", match.get("text", "")))
        else:
            added.append({"type": "text", "bbox_2d": x["bbox_2d"], "text": str(x.get("text", "")),
                          "desc": "Legible text in the same style, color and placement as it appears in the scene."})
    return elements[:1] + added + elements[1:]


def hexes(colors, limit):
    out = []
    for c in colors if isinstance(colors, list) else []:
        m = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(c).strip())
        if m:
            out.append("#" + m.group(1).upper())
    return out[:limit]


def ideogram_caption(data, texts):
    """Formato oficial de Ideogram 4: orden de claves, cajas [y1, x1, y2, x2] en 0-1000, hex en
    mayúsculas y sin elementos repetidos."""
    sd_in = data.get("style_description") if isinstance(data.get("style_description"), dict) else {}
    sd = {"aesthetics": str(sd_in.get("aesthetics", "")), "lighting": str(sd_in.get("lighting", ""))}
    if str(sd_in.get("medium", "")).lower().startswith("photo"):
        sd["photo"] = str(sd_in.get("photo", ""))
        sd["medium"] = "photograph"
    else:
        sd["medium"] = str(sd_in.get("medium", ""))
        sd["art_style"] = str(sd_in.get("art_style", ""))
    palette = hexes(sd_in.get("color_palette"), 16)
    if palette:
        sd["color_palette"] = palette

    cd = data["compositional_deconstruction"]
    raw_elements = [e for e in cd.get("elements") or [] if isinstance(e, dict)]
    elements, seen = [], set()
    for e in merge_ocr(raw_elements, texts):
        el = {"type": "text" if e.get("type") == "text" else "obj"}
        box = e.get("bbox_2d")
        if isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
            x1, y1, x2, y2 = (max(0, min(1000, int(round(v)))) for v in box)
            el["bbox"] = [min(y1, y2), min(x1, x2), max(y1, y2), max(x1, x2)]
        if el["type"] == "text":
            el["text"] = str(e.get("text", ""))
        el["desc"] = str(e.get("desc", ""))
        keys = {("desc", el.get("text", ""), el["desc"][:60].lower())}
        if "bbox" in el:
            keys.add(("box", el["type"], tuple(el["bbox"])))
        if keys & seen:
            continue
        seen |= keys
        elements.append(el)

    caption = {"high_level_description": str(data.get("high_level_description", "")), "style_description": sd,
               "compositional_deconstruction": {"background": str(cd.get("background", "")), "elements": elements}}
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


def caption_image(model, processor, image, prompt, cfg):
    temperature = float(cfg["temperature"])
    if not cfg["caption_style"].startswith("json"):
        return clean_caption(generate(model, processor, image, prompt, int(cfg["max_new_tokens"]), temperature))
    reply = generate(model, processor, image, prompt, JSON_MAX_TOKENS, temperature)
    try:
        data = loads_caption(reply)
    except ValueError:
        # Con temperatura a veces sale una respuesta rota: un segundo intento sin azar.
        reply = generate(model, processor, image, prompt, JSON_MAX_TOKENS, 0.0)
        try:
            data = loads_caption(reply)
        except ValueError as e:
            head = " ".join(reply.split())[:160]
            raise ValueError(f"{e} -> {head!r}") from None
    texts = loads_list(generate(model, processor, image, OCR_PROMPT, 2048, temperature))
    return ideogram_caption(data, texts)


def with_trigger(trigger, caption):
    trigger = trigger.strip().rstrip(",")
    if not trigger or trigger.lower() in caption.lower():
        return caption
    if caption.startswith("{"):
        data = json.loads(caption)
        data["high_level_description"] = f"{trigger}, {data['high_level_description']}"
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"{trigger}, {caption}"


def main():
    cfg = load_config()
    dataset = cfg["dataset_path"]

    if not os.path.isdir(dataset):
        print("[!] " + t("Dataset folder does not exist: {path}", path=dataset))
        return 1

    images = sorted(f for f in os.listdir(dataset) if f.lower().endswith(IMAGE_EXTS))
    pending = []
    for name in images:
        txt = os.path.join(dataset, os.path.splitext(name)[0] + ".txt")
        if not cfg["overwrite"] and os.path.isfile(txt) and read_text_file(txt).strip():
            continue
        pending.append(name)

    print(f"  {t('Dataset'):<22}: {os.path.abspath(dataset)}")
    print(f"  {t('Images'):<22}: {len(images)}, {t('{n} to caption', n=len(pending))}")
    print(f"  {t('Style'):<22}: {cfg['caption_style']}")
    print(f"  {t('Trigger Word'):<22}: {cfg['trigger_word'] or t('(none)')}")
    print(f"  {t('Overwrite'):<22}: {t('yes') if cfg['overwrite'] else t('only missing')}")

    if not pending:
        print(t("Nothing to do: every image already has a caption."))
        return 0

    model, processor = load_captioner(cfg["captioner_dir"])

    started = time.time()
    done, failed = 0, []
    for i, name in enumerate(pending, 1):
        t0 = time.time()
        stem = os.path.splitext(name)[0]
        try:
            with Image.open(os.path.join(dataset, name)) as img:
                image = shrink(img.convert("RGB"), int(cfg["max_image_side"]))
            caption = caption_image(model, processor, image, cfg["caption_prompt"], cfg)
            if not caption:
                raise RuntimeError(t("empty caption"))

            final = with_trigger(cfg["trigger_word"], caption)
            with open(os.path.join(dataset, stem + ".txt"), "w", encoding="utf-8") as f:
                f.write(final)
            done += 1

            eta = (time.time() - started) / i * (len(pending) - i)
            extra = ""
            if final.startswith("{"):
                els = json.loads(final)["compositional_deconstruction"]["elements"]
                extra = f" | {len(els)} elements, {sum(e['type'] == 'text' for e in els)} texts"
            print(f"[{i}/{len(pending)}] {name} | {time.time() - t0:.1f}s{extra} | ETA {int(eta // 60)}m{int(eta % 60):02d}s", flush=True)
            print(f"    {final[:200]}{'...' if len(final) > 200 else ''}", flush=True)
        except Exception as e:
            failed.append(name)
            print(f"[{i}/{len(pending)}] {name} {t('FAILED')}: {e}", flush=True)

    total = time.time() - started
    print("\n✓ " + t("{n} captions in {time} ({per:.1f}s per image).", n=done, time=f"{int(total // 60)}m{int(total % 60):02d}s", per=total / max(done, 1)))
    if failed:
        print("[!] " + t("{n} failed: {names}", n=len(failed), names=', '.join(failed[:10])))
    print(t("Review them in the Dataset Manager before pre-caching."))
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
