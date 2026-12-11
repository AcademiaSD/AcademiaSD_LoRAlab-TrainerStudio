# -*- coding: utf-8 -*-
"""
0_caption_ideogram46.py — Captions automáticos del dataset con Qwen3-VL-8B
Dataset auto-captioning with Qwen3-VL-8B

Un .txt por imagen (o por par antes/después). La palabra trigger va siempre al principio.
One .txt per image (or per before/after pair). The trigger word always goes first.

Dos modos / Two modes (caption_mode):
  normal  un caption por imagen, en uno de los tres estilos de abajo.
  edit    pares nombre_before / nombre_after: un nombre.txt con la INSTRUCCIÓN que convierte la de antes
          en la de después. Con un estilo json, el instruction_caption oficial de Ideogram 4.6 (cinco
          listas: qué cambia y qué se queda, en contenido y en estilo; sin cajas). Con natural, una frase.

Tres estilos / Three styles:
  json           el caption estructurado nativo de Ideogram 4 / 4.6 (el formato de Ideogram 4.5 y FLUX.3
                 Image), con una caja por cada sujeto, objeto y texto.
  json_detailed  lo mismo, y además una caja por cada parte de cada persona o animal (cara, nariz,
                 orejas, manos, piernas...), prenda y accesorio: para LoRAs de edición.
  natural        un párrafo de descripción.

Los captions JSON se hacen en dos pasadas: el caption con sus cajas y un OCR que lee cada rótulo con
su caja (en una sola pasada el modelo se deja muchos textos en escenas cargadas). El resultado se
guarda en el formato oficial: claves en su orden, cajas [y1, x1, y2, x2] en 0-1000, sin repetidos.
Qwen3-VL localiza en su formato nativo [x1, y1, x2, y2]; aquí se le da la vuelta.

Usa el captioner compartido con los demás entrenadores: el text encoder NF4 del repo de Qwen-Image
2.1 (Qwen3-VL-8B-Instruct, ~5.5 GB de VRAM). El text encoder de Ideogram 4.6 es el mismo modelo sin
lm_head, así que no puede escribir. La primera vez se descargan solo text_encoder_NF4/ y processor/
(~5 GB) a Models/Captioner-Qwen3-VL-8B/.

Lee caption_settings_ideogram46.json; la ruta del dataset y el trigger salen de
pre_cache_settings_ideogram46.json.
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
from ideogram46_trigger import with_trigger as _with_trigger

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
    "caption_mode": "normal",
    # Modo edit con estilo natural: una instrucción de una frase.
    "caption_edit_prompt": (
        "The first image is the original and the second image is the edited result. Write ONE "
        "imperative instruction, in at most 40 words, that turns the first image into the second. "
        "Start with a verb such as Colorize, Remove, Replace, Change, Add or Make. Say what changes "
        "and, briefly, what must stay the same. Do not describe content that does not change, do "
        "not mention 'first image' or 'second image', and write no preamble."
    ),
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
        "Write a structured JSON caption of this image for the Ideogram 4.6 image model. Output ONE minified "
        "JSON object on a single line (no line breaks, no indentation, no markdown, no comments), with the ke"
        "ys in this order:\n{\"high_level_description\":\"...\",\"style_description\":{...},\"compositional_deconstru"
        "ction\":{\"background\":\"...\",\"elements\":[...]}}\n\nhigh_level_description: one sentence, at most 50 word"
        "s, that starts with the main subject and names the medium (photograph, illustration, painting, 3D re"
        "nder, graphic design...). No \"this image shows\".\n\nstyle_description: for a photograph use exactly th"
        "e keys aesthetics, lighting, photo, medium, color_palette, with medium \"photograph\" and photo descri"
        "bing the camera, lens and framing you see, e.g. \"50mm lens, eye-level, medium shot, shallow depth of"
        " field\". For anything else use exactly aesthetics, lighting, medium, art_style, color_palette, with "
        "medium one of illustration, painting, 3d_render, graphic_design, anime, pixel_art. color_palette: 3 "
        "to 8 uppercase #RRGGBB colors that dominate the image.\n\nbackground: only the scene shell: sky, cloud"
        "s, horizon, distant scenery, weather, the floor or ground surface, walls or studio backdrop, ambient"
        " light. Never people, animals, furniture, vehicles, signs or other objects that could be placed one "
        "by one.\n\nelements: one element for every distinct person, animal, object and every piece of legible "
        "text you can see, the main subject first, then every text element, then the other objects from most "
        "to least important. Include small secondary objects too (cups, glasses, bags, plants, lamps, vehicle"
        "s, signs, icons). Every sign, poster, label, shop name or screen with readable characters is a text "
        "element, with the characters copied exactly in their own script (Korean, Chinese, Japanese and Arabi"
        "c stay as they are). At most 40 elements, and each one appears only once: never repeat an element, a"
        " box or a description; when every element is written, close the list. A dense group of similar thing"
        "s (a crowd far away, a shelf of books, a row of identical vases, a pile of fruit) is ONE element for"
        " the whole group, and the repeated parts of one thing (fence posts, windows of a facade, tiles, bric"
        "ks, steps, lights of a chandelier) are described inside one element, never listed one by one. No ele"
        "ment covers the whole frame or describes the whole scene: that is the background or the high_level_d"
        "escription. A single subject is ONE element: a person's hair, clothes, accessories and anything they"
        " hold go inside that person's desc, not as separate elements. Never make elements for the sky, the g"
        "round or the walls.\n- Object: {\"type\":\"obj\",\"bbox_2d\":[x1,y1,x2,y2],\"desc\":\"...\"}\n- Text: {\"type\":\"t"
        "ext\",\"bbox_2d\":[x1,y1,x2,y2],\"text\":\"exact characters, use \\n for line breaks\",\"desc\":\"font style, w"
        "eight, color and position\"}\ndesc: 25 to 60 words (never more than 60), starting with what the elemen"
        "t is, then color, material, shape, pose, expression and position relative to other elements. Describ"
        "e what is physically visible; avoid words like stunning, vibrant, radiant, luminous; do not mention "
        "shadows, bokeh, focus or lens inside a desc.\n\nbbox_2d: the tight box around the element in THIS imag"
        "e, [x1, y1, x2, y2] with x from left (0) to right (1000) and y from top (0) to bottom (1000) of the "
        "image. Every box must match where the element really is."
    ),
    "json_detailed": (
        "Write a structured JSON caption of this image for the Ideogram 4.6 image model. Output ONE minified "
        "JSON object on a single line (no line breaks, no indentation, no markdown, no comments), with the ke"
        "ys in this order:\n{\"high_level_description\":\"...\",\"style_description\":{...},\"compositional_deconstru"
        "ction\":{\"background\":\"...\",\"elements\":[...]}}\n\nhigh_level_description: one sentence, at most 50 word"
        "s, that starts with the main subject and names the medium (photograph, illustration, painting, 3D re"
        "nder, graphic design...). No \"this image shows\".\n\nstyle_description: for a photograph use exactly th"
        "e keys aesthetics, lighting, photo, medium, color_palette, with medium \"photograph\" and photo descri"
        "bing the camera, lens and framing you see, e.g. \"50mm lens, eye-level, medium shot, shallow depth of"
        " field\". For anything else use exactly aesthetics, lighting, medium, art_style, color_palette, with "
        "medium one of illustration, painting, 3d_render, graphic_design, anime, pixel_art. color_palette: 3 "
        "to 8 uppercase #RRGGBB colors that dominate the image.\n\nbackground: only the scene shell: sky, cloud"
        "s, horizon, distant scenery, weather, the floor or ground surface, walls or studio backdrop, ambient"
        " light. Never people, animals, furniture, vehicles, signs or other objects that could be placed one "
        "by one.\n\nelements: one element for every distinct person, animal, object and every piece of legible "
        "text you can see, the main subject first, then every text element, then the other objects from most "
        "to least important. Include small secondary objects too (cups, glasses, bags, plants, lamps, vehicle"
        "s, signs, icons). Every sign, poster, label, shop name or screen with readable characters is a text "
        "element, with the characters copied exactly in their own script (Korean, Chinese, Japanese and Arabi"
        "c stay as they are). At most 60 elements, and each one appears only once: never repeat an element, a"
        " box or a description; when every element is written, close the list. A dense group of similar thing"
        "s (a crowd far away, a shelf of books, a row of identical vases, a pile of fruit) is ONE element for"
        " the whole group, and the repeated parts of one thing (fence posts, windows of a facade, tiles, bric"
        "ks, steps, lights of a chandelier) are described inside one element, never listed one by one. No ele"
        "ment covers the whole frame or describes the whole scene: that is the background or the high_level_d"
        "escription. For every person and animal, first add ONE element for the whole subject, then a separat"
        "e element with its own tight box for EACH visible part: head, face, hair, eyes, eyebrows, nose, mout"
        "h, ears, neck, each hand, each arm, each leg, each foot, tail, wings; then one element for EACH clot"
        "hing item (shirt, jacket, dress, trousers, shoes, hat...) and EACH accessory (glasses, earrings, nec"
        "klace, watch, bag...). Name in each desc whose part it is, e.g. 'Nose of the woman in the red dress'"
        ". Large objects can also be split into their main parts (wheels and doors of a car, screen of a lapt"
        "op). Never make elements for the sky, the ground or the walls.\n- Object: {\"type\":\"obj\",\"bbox_2d\":[x1"
        ",y1,x2,y2],\"desc\":\"...\"}\n- Text: {\"type\":\"text\",\"bbox_2d\":[x1,y1,x2,y2],\"text\":\"exact characters, us"
        "e \\n for line breaks\",\"desc\":\"font style, weight, color and position\"}\ndesc: 25 to 60 words (never m"
        "ore than 60), starting with what the element is, then color, material, shape, pose, expression and p"
        "osition relative to other elements. Describe what is physically visible; avoid words like stunning, "
        "vibrant, radiant, luminous; do not mention shadows, bokeh, focus or lens inside a desc.\n\nbbox_2d: th"
        "e tight box around the element in THIS image, [x1, y1, x2, y2] with x from left (0) to right (1000) "
        "and y from top (0) to bottom (1000) of the image. Every box must match where the element really is."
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
EDIT_SUFFIXES = ("_before", "_after")

# Modo edit con estilo json: el instruction_caption de Ideogram 4.6 (docs/prompting.md del repo oficial).
EDIT_JSON_PROMPT = (
    "The first image is the original (image 1) and the second image is the edited result. Describe the edit "
    "that turns image 1 into the second image, as a JSON object with exactly these keys, in this order:\n"
    '{"high_level_instruction": "one sentence stating how the result relates to image 1",\n'
    ' "content_change_instructions": [{"type": "...", "desc": "..."}],\n'
    ' "content_that_stay_the_same": [{"type": "...", "desc": "..."}],\n'
    ' "style_change_instructions": [{"type": "...", "desc": "..."}],\n'
    ' "style_that_stay_the_same": [{"type": "...", "desc": "..."}]}\n'
    "Types for content changes: object_add, object_remove, object_modify, character_reference:character_modify, "
    "text_reference:text_modify, background_variation, pose_change. Types for content that stays: "
    "character_reference:character_same, object_reference:object_same, background_reference, text_reference:text_same. "
    "Types for style: style_transfer, color_palette, lighting, material, art_style, style_reference. "
    "Each desc is a direct instruction that names image 1 for anything taken from it (\"the woman from image 1\"), "
    "gives colour and material for what is added, states positions in words (top-left, center...), and quotes "
    "text exactly in double quotes. A style change names both ends (\"from cool daylight to warm sunset light\"). "
    "Only list the changes that really happen; style lists may be empty. No bounding boxes, no preamble, "
    "output only the JSON."
)
INSTRUCTION_KEYS = ("high_level_instruction", "content_change_instructions", "content_that_stay_the_same",
                    "style_change_instructions", "style_that_stay_the_same")

PRECACHE_CONFIG = "settings/pre_cache_settings_ideogram46.json"
CONFIG_PATH = "settings/caption_settings_ideogram46.json"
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
    images = image if isinstance(image, (list, tuple)) else [image]
    messages = [{"role": "user", "content": [{"type": "image", "image": im} for im in images]
                 + [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=list(images), return_tensors="pt").to("cuda")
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


def loads_caption(text, required="compositional_deconstruction"):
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
    if required not in merged and not isinstance(merged.get("instruction_caption"), dict):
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


def instruction_caption(data):
    """instruction_caption oficial: las cinco claves en su orden y cada entrada con type y desc (texto)."""
    if isinstance(data.get("instruction_caption"), dict):
        data = data["instruction_caption"]
    out = {"high_level_instruction": str(data.get("high_level_instruction", "")).strip()}
    if not out["high_level_instruction"]:
        raise ValueError("no high_level_instruction")
    for key in INSTRUCTION_KEYS[1:]:
        entries = []
        for e in data.get(key) or []:
            if isinstance(e, dict) and str(e.get("desc", "")).strip():
                entries.append({"type": str(e.get("type", "")).strip() or "object_modify", "desc": str(e["desc"]).strip()})
        out[key] = entries
    return json.dumps({"instruction_caption": out}, ensure_ascii=False, separators=(",", ":"))


def caption_pair(model, processor, images, cfg):
    """Instrucción de un par (antes, después): JSON instruction_caption o una frase, según el estilo."""
    temperature = float(cfg["temperature"])
    if cfg["caption_style"].startswith("json"):
        reply = generate(model, processor, images, EDIT_JSON_PROMPT, 2048, temperature)
        try:
            return instruction_caption(loads_caption(reply, required="high_level_instruction"))
        except ValueError:
            reply = generate(model, processor, images, EDIT_JSON_PROMPT, 2048, 0.0)
            try:
                return instruction_caption(loads_caption(reply, required="high_level_instruction"))
            except ValueError as e:
                raise ValueError(f"{e} -> {' '.join(reply.split())[:160]!r}") from None
    return clean_caption(generate(model, processor, images, cfg["caption_edit_prompt"], int(cfg["max_new_tokens"]), temperature))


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
    return _with_trigger(caption, trigger.strip().rstrip(","))


def find_samples(dataset, mode):
    """
    [(nombre del .txt, [rutas de imagen])]. En modo edit, los pares (antes primero); en modo normal,
    cada imagen que no forme parte de un par.
    """
    files = sorted(f for f in os.listdir(dataset) if f.lower().endswith(IMAGE_EXTS))
    stems = {os.path.splitext(f)[0]: f for f in files}
    pairs = {s[:-len("_before")] for s in stems if s.endswith("_before") and s[:-len("_before")] + "_after" in stems}
    if mode == "edit":
        return [(b, [os.path.join(dataset, stems[b + "_before"]), os.path.join(dataset, stems[b + "_after"])])
                for b in sorted(pairs)]
    in_pair = {b + suf for b in pairs for suf in EDIT_SUFFIXES}
    return [(s, [os.path.join(dataset, f)]) for s, f in stems.items() if s not in in_pair]


def main():
    cfg = load_config()
    dataset = cfg["dataset_path"]

    if not os.path.isdir(dataset):
        print("[!] " + t("Dataset folder does not exist: {path}", path=dataset))
        return 1

    mode = "edit" if cfg.get("caption_mode") == "edit" else "normal"
    samples = find_samples(dataset, mode)
    pending = []
    for stem, paths in samples:
        txt = os.path.join(dataset, stem + ".txt")
        if not cfg["overwrite"] and os.path.isfile(txt) and read_text_file(txt).strip():
            continue
        pending.append((stem, paths))

    print(f"  {t('Dataset'):<22}: {os.path.abspath(dataset)}")
    kind = t("before/after pairs") if mode == "edit" else t("Images")
    print(f"  {kind:<22}: {len(samples)}, {t('{n} to caption', n=len(pending))}")
    if not samples and mode == "edit":
        print("[!] " + t("No pairs found. Name them name_before.ext and name_after.ext."))
        return 1
    print(f"  {t('Style'):<22}: {cfg['caption_style']}")
    print(f"  {t('Trigger Word'):<22}: {cfg['trigger_word'] or t('(none)')}")
    print(f"  {t('Overwrite'):<22}: {t('yes') if cfg['overwrite'] else t('only missing')}")

    if not pending:
        print(t("Nothing to do: every image already has a caption."))
        return 0

    model, processor = load_captioner(cfg["captioner_dir"])

    started = time.time()
    done, failed = 0, []
    for i, (stem, paths) in enumerate(pending, 1):
        t0 = time.time()
        name = stem if mode == "edit" else os.path.basename(paths[0])
        try:
            images = []
            for path in paths:
                with Image.open(path) as img:
                    images.append(shrink(img.convert("RGB"), int(cfg["max_image_side"])))
            if mode == "edit":
                caption = caption_pair(model, processor, images, cfg)
            else:
                caption = caption_image(model, processor, images[0], cfg["caption_prompt"], cfg)
            if not caption:
                raise RuntimeError(t("empty caption"))

            final = with_trigger(cfg["trigger_word"], caption)
            with open(os.path.join(dataset, stem + ".txt"), "w", encoding="utf-8") as f:
                f.write(final)
            done += 1

            eta = (time.time() - started) / i * (len(pending) - i)
            extra = ""
            if final.startswith("{") and mode != "edit":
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
