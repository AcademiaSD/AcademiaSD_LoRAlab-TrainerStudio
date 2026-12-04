# -*- coding: utf-8 -*-
"""
ideogram46_model.py — Transformer de Ideogram 4.6 dev para entrenar LoRAs
Ideogram 4.6 dev transformer for LoRA training

Portado del código oficial (ideogram-ai/Ideogram-4.6-dev-code, src/ideogram4/modeling_ideogram4_6.py,
Apache 2.0) a un ModelMixin de diffusers, para que le sirvan las mismas piezas que a los demás trainers:
block_swap.load_bnb_nf4 (load_config / from_config), PEFT y el checkpoint reentrante de block_swap.

Los nombres de las capas son los del checkpoint oficial (attention.qkv fundida, attention.o,
feed_forward.w1/w2/w3), que son también los de ComfyUI: el LoRA se exporta sin renombrar nada.

Respecto a Ideogram 4 cambia poco: la misma red de 34 bloques, más una proyección para las imágenes de
referencia (ref_latent_proj, parches 4x4 del latente = 512 canales) y su embedding de indicador. Ya no hay
transformer incondicional: 4.6 genera sin CFG.

Secuencia (como el pipeline oficial):  [relleno][texto][tokens de referencia][tokens de imagen]
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from ideogram46_trigger import with_trigger  # noqa: F401  (también lo usan el pre-cache y el trainer)

SEQUENCE_PADDING_INDICATOR = -1
OUTPUT_IMAGE_INDICATOR = 2
LLM_TOKEN_INDICATOR = 3
INPUT_IMAGE_LATENT_INDICATOR = 5

# Las posiciones de la imagen de salida empiezan aquí, lejos del texto y de las referencias.
IMAGE_POSITION_OFFSET = 65536

# Capas de Qwen3-VL cuyas salidas se concatenan (13 x 4096 = 53248 canales).
QWEN3_VL_ACTIVATION_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)

PATCH = 2            # parche de los tokens de salida (latente 2x2 -> 128 canales)
REF_PATCH = 4        # parche de los tokens de referencia (latente 4x4 -> 512 canales)
AE_CHANNELS = 32
MAX_TEXT_TOKENS = 2048

# Normalización por canal del latente en orden (fila, columna, canal) del parche 2x2 (latent_norm.py oficial).
LATENT_SHIFT = (
    0.01984364, 0.10149707, 0.29689495, 0.27188619, -0.21445648, -0.15979549, 0.05021099, -0.15083604,
    -0.15360136, -0.20131799, 0.01922352, 0.0622626, 0.10140969, -0.06739428, 0.3758261, -0.233712,
    0.35164491, -0.02590912, -0.0271935, -0.10833897, -0.1476848, -0.01130957, -0.2298372, 0.23526423,
    -0.10893522, 0.11957631, 0.04047799, 0.3134589, -0.17225064, -0.18646109, -0.34691978, -0.03571246,
    0.02583857, 0.10190072, 0.28402294, 0.26952152, -0.21634675, -0.17938656, 0.04358909, -0.15007621,
    -0.1548502, -0.18971131, 0.02710861, 0.05609494, 0.10697846, -0.06854968, 0.38167698, -0.24269937,
    0.35705471, -0.03063305, -0.02946109, -0.11244286, -0.14336038, -0.01362137, -0.21863696, 0.23228983,
    -0.11739769, 0.11693044, 0.02563311, 0.31356594, -0.17420591, -0.19006285, -0.34905377, -0.04025005,
    0.01924137, 0.07652984, 0.2995608, 0.2628057, -0.22011674, -0.12715361, 0.04879879, -0.14075719,
    -0.15935895, -0.2123584, 0.01974813, 0.05523547, 0.10011992, -0.06428964, 0.37781868, -0.21491644,
    0.34254215, -0.03153528, -0.0310082, -0.10761415, -0.14730405, -0.02475182, -0.2285588, 0.2515081,
    -0.10445128, 0.12446, 0.07062869, 0.30880162, -0.18016875, -0.18869164, -0.34533499, -0.0129177,
    0.02578168, 0.07993659, 0.28642181, 0.26038408, -0.22459419, -0.14820155, 0.04059549, -0.14043529,
    -0.16111187, -0.2020305, 0.02602069, 0.04852717, 0.10432153, -0.06309942, 0.38402443, -0.22397003,
    0.34814481, -0.03774432, -0.03381438, -0.11245691, -0.14128767, -0.02853208, -0.21752016, 0.24872463,
    -0.11399775, 0.1222687, 0.05620835, 0.309178, -0.18065738, -0.19401479, -0.34495114, -0.01760592,
)
LATENT_SCALE = (
    1.63933691, 1.70204478, 1.73642566, 1.90004803, 1.6675316, 1.69059584, 1.56853198, 1.62314944,
    1.89106626, 1.58086668, 1.60822129, 1.60962993, 1.63322129, 1.56074359, 1.73419528, 1.7919265,
    1.64040632, 1.66802808, 1.60390303, 1.75480492, 1.63187587, 1.64334594, 1.61722884, 1.60146046,
    1.63459219, 1.55291476, 1.68771497, 1.68415657, 1.78966054, 1.66631641, 1.65626686, 1.65976433,
    1.63487607, 1.69513249, 1.72933756, 1.91310663, 1.67035057, 1.72286863, 1.56719251, 1.61934825,
    1.88628859, 1.56911539, 1.59455129, 1.60829869, 1.62470611, 1.56052853, 1.73677003, 1.77563606,
    1.63732541, 1.66370527, 1.59508952, 1.75153949, 1.63029275, 1.64517667, 1.61659342, 1.59722044,
    1.64103121, 1.5408531, 1.68610394, 1.67772755, 1.78998563, 1.66621713, 1.65458955, 1.66041308,
    1.64710857, 1.68163503, 1.74000294, 1.92784786, 1.67411194, 1.67395548, 1.57406532, 1.62199356,
    1.87618195, 1.5584375, 1.57438785, 1.61711053, 1.63094305, 1.55644029, 1.73124302, 1.80666627,
    1.6463621, 1.65932006, 1.60816188, 1.75682671, 1.64695873, 1.63121722, 1.61380832, 1.60478651,
    1.63396035, 1.53505068, 1.65534289, 1.67132281, 1.80317197, 1.6767314, 1.65700938, 1.68426259,
    1.65339716, 1.67540638, 1.73298504, 1.94067348, 1.67893609, 1.70635117, 1.5730906, 1.61928553,
    1.87148809, 1.56244866, 1.56697152, 1.61584394, 1.62759496, 1.55480378, 1.73484107, 1.79055143,
    1.64688773, 1.66121492, 1.60135887, 1.75254572, 1.64798332, 1.62989921, 1.61381592, 1.60792883,
    1.63939668, 1.53075757, 1.65371318, 1.66801185, 1.80029087, 1.67591476, 1.65655173, 1.68533454,
)


def latent_norm(device="cpu"):
    """(shift, scale) de 128 valores, en el orden (fila, columna, canal) de los tokens de salida."""
    return (torch.tensor(LATENT_SHIFT, dtype=torch.float32, device=device),
            torch.tensor(LATENT_SCALE, dtype=torch.float32, device=device))


# ── Latentes: del VAE a tokens y vuelta ─────────────────────────────────────

def normalize_latent(z):
    """Latente del VAE [B, 32, H, W] (la media) -> normalizado, mismas dimensiones."""
    shift, scale = latent_norm(z.device)
    shift = shift.view(PATCH, PATCH, AE_CHANNELS).permute(2, 0, 1)
    scale = scale.view(PATCH, PATCH, AE_CHANNELS).permute(2, 0, 1)
    tiles = (1, z.shape[-2] // PATCH, z.shape[-1] // PATCH)
    return (z.float() - shift.repeat(tiles)) / scale.repeat(tiles)


def output_tokens(zn):
    """Latente normalizado [B, 32, H, W] -> tokens de salida [B, H/2, W/2, 128] (fila, columna, canal)."""
    b, c, h, w = zn.shape
    gh, gw = h // PATCH, w // PATCH
    return zn.view(b, c, gh, PATCH, gw, PATCH).permute(0, 2, 4, 3, 5, 1).reshape(b, gh, gw, PATCH * PATCH * c)


def reference_tokens(zn):
    """Latente normalizado [B, 32, H, W] -> tokens de referencia [B, H/4, W/4, 512] (fila, columna, canal)."""
    b, c, h, w = zn.shape
    gh, gw = h // REF_PATCH, w // REF_PATCH
    return zn.view(b, c, gh, REF_PATCH, gw, REF_PATCH).permute(0, 2, 4, 3, 5, 1).reshape(b, gh, gw, REF_PATCH * REF_PATCH * c)


def tokens_to_latent(tokens, gh, gw):
    """Tokens de salida [B, gh*gw, 128] -> latente del VAE [B, 32, 2gh, 2gw] sin normalizar (para decodificar)."""
    shift, scale = latent_norm(tokens.device)
    z = tokens.float() * scale + shift
    b = z.shape[0]
    z = z.view(b, gh, gw, PATCH, PATCH, AE_CHANNELS).permute(0, 5, 1, 3, 2, 4)
    return z.reshape(b, AE_CHANNELS, gh * PATCH, gw * PATCH)


# ── Texto ───────────────────────────────────────────────────────────────────

def chat_text(prompt, with_references):
    """
    Plantilla del pipeline oficial: sin imágenes de referencia el prompt termina con el turno del
    asistente abierto; con referencias (edición) no.
    """
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    if not with_references:
        text += "<|im_start|>assistant\n"
    return text


def encode_text(text_encoder, tokenizer, prompt, with_references, device):
    """
    Salidas de las 13 capas de Qwen3-VL concatenadas, sin relleno: [tokens, 53248] en bf16 (CPU).
    El trainer rellena a la izquierda al formar el batch, como el pipeline.
    """
    from transformers.masking_utils import create_causal_mask
    ids = tokenizer(chat_text(prompt, with_references), return_tensors="pt", add_special_tokens=False)["input_ids"]
    ids = ids[:, :MAX_TEXT_TOKENS].to(device)
    n = ids.shape[1]
    lm = text_encoder.language_model
    with torch.inference_mode():
        embeds = lm.embed_tokens(ids)
        pos = torch.arange(n, device=device)[None]
        pos4 = pos[None].expand(4, 1, -1)
        mask = create_causal_mask(config=lm.config, inputs_embeds=embeds, attention_mask=torch.ones_like(ids),
                                  past_key_values=None, position_ids=pos4[0])
        rope = lm.rotary_emb(embeds, pos4[1:])
        taps, h = {}, embeds
        wanted = set(QWEN3_VL_ACTIVATION_LAYERS)
        for i, layer in enumerate(lm.layers):
            if i > max(wanted):
                break
            h = layer(h, attention_mask=mask, position_ids=pos4[0], past_key_values=None, position_embeddings=rope)
            if i in wanted:
                taps[i] = h
        out = torch.stack([taps[i] for i in QWEN3_VL_ACTIVATION_LAYERS], 0)    # [13, 1, n, 4096]
    return out.permute(1, 2, 3, 0).reshape(n, -1).to(torch.bfloat16).cpu()


# ── Secuencia empaquetada ───────────────────────────────────────────────────

def reference_positions(grids, start):
    """
    Posiciones (t, h, w) de los tokens de referencia, justo después del texto: cada imagen ocupa su
    rejilla y la siguiente empieza una posición más allá (como Qwen-VL con su vision_start).
    """
    blocks, nxt = [], 0
    for gh, gw in grids:
        off = nxt + 1
        h = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
        w = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
        blocks.append(torch.stack([torch.zeros_like(h), h, w], 1) + off)
        nxt = off + max(gh, gw)
    pos = torch.cat(blocks, 0)
    return pos - int(pos.min()) + start


def pack_inputs(text_feats, gh, gw, refs=None, device="cuda", dtype=torch.bfloat16):
    """
    Entradas del transformer para un batch con la misma rejilla de salida (gh x gw tokens).
    text_feats: [tokens_i, 53248] por muestra. refs: por muestra, lista de tokens de referencia
    [rh, rw, 512] (vacía o None sin referencias).
    Devuelve (llm, ref, position_ids, segment_ids, indicator, cond_len): los tokens de imagen van
    al final, desde cond_len.
    """
    B = len(text_feats)
    refs = refs or [None] * B
    refs = [list(r) if r else [] for r in refs]
    n_text = [f.shape[0] for f in text_feats]
    n_ref = [sum(r.shape[0] * r.shape[1] for r in rs) for rs in refs]
    cond_len = max(a + b for a, b in zip(n_text, n_ref))
    n_img = gh * gw
    L = cond_len + n_img
    feat_dim = text_feats[0].shape[-1]

    llm = torch.zeros(B, L, feat_dim, dtype=dtype, device=device)
    ref = torch.zeros(B, L, REF_PATCH * REF_PATCH * AE_CHANNELS, dtype=dtype, device=device)
    position_ids = torch.zeros(B, L, 3, dtype=torch.long)
    segment_ids = torch.full((B, L), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)
    indicator = torch.full((B, L), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)

    h = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
    w = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
    image_pos = torch.stack([torch.zeros_like(h), h, w], 1) + IMAGE_POSITION_OFFSET

    for b in range(B):
        start = cond_len - n_text[b] - n_ref[b]
        ref_start = start + n_text[b]
        llm[b, start:ref_start] = text_feats[b].to(device, dtype, non_blocking=True)
        tp = torch.arange(n_text[b])
        position_ids[b, start:ref_start] = torch.stack([tp, tp, tp], 1)
        indicator[b, start:ref_start] = LLM_TOKEN_INDICATOR
        if n_ref[b]:
            grids = [(r.shape[0], r.shape[1]) for r in refs[b]]
            position_ids[b, ref_start:cond_len] = reference_positions(grids, n_text[b])
            indicator[b, ref_start:cond_len] = INPUT_IMAGE_LATENT_INDICATOR
            ref[b, ref_start:cond_len] = torch.cat([r.reshape(-1, r.shape[-1]) for r in refs[b]]).to(device, dtype, non_blocking=True)
        position_ids[b, cond_len:] = image_pos
        indicator[b, cond_len:] = OUTPUT_IMAGE_INDICATOR
        segment_ids[b, start:] = 1
    return (llm, ref, position_ids.to(device), segment_ids.to(device), indicator.to(device), cond_len)


# ── Horario de muestreo (scheduler.py oficial) ──────────────────────────────

def logit_normal_time(u, mean, std, logsnr_min=-15.0, logsnr_max=18.0):
    """Tiempo del modelo (0 = ruido, 1 = imagen) para u en [0, 1]."""
    u = torch.as_tensor(u, dtype=torch.float64)
    t = 1 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t_min = 1.0 / (1 + math.exp(0.5 * logsnr_max))
    t_max = 1.0 / (1 + math.exp(0.5 * logsnr_min))
    return t.clamp(t_min, t_max).float()


def sampling_times(num_steps, height, width, mu=1.25, std=2.25, alpha=0.25):
    """
    Preset V4_6_TURBO_12 del pipeline: media desplazada según la resolución. Devuelve num_steps + 1
    tiempos crecientes, del ruido a la imagen.
    """
    mean = mu + alpha * math.log(height * width / (512 * 512))
    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64).flip(0)
    return logit_normal_time(u, mean, std)


# ── Transformer ─────────────────────────────────────────────────────────────

def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class Ideogram46RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, self.weight.shape, self.weight.to(x.dtype), self.eps)


class Ideogram46MRoPE(nn.Module):
    def __init__(self, head_dim, base, mrope_section):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.mrope_section = tuple(mrope_section)

    @torch.no_grad()
    def forward(self, position_ids):
        # Siempre en FP32: las posiciones de la imagen empiezan en 65536 y en BF16 se juntarían de 512 en 512.
        # Las frecuencias se calculan aquí y no se guardan como buffer: pasar el modelo a BF16 las redondearía.
        b = position_ids.shape[0]
        dev = position_ids.device
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=dev) / self.head_dim))
        pos = position_ids.permute(2, 0, 1).float()
        inv = inv_freq[None, None, :, None].expand(3, b, -1, 1)
        with torch.autocast(device_type=position_ids.device.type, enabled=False):
            freqs = (inv @ pos.unsqueeze(2)).transpose(2, 3)
        ft = freqs[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            idx = torch.arange(offset, self.mrope_section[axis] * 3, 3, device=ft.device)
            ft[..., idx] = freqs[axis][..., idx]
        emb = torch.cat((ft, ft), dim=-1)
        return emb.cos(), emb.sin()


class Ideogram46Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, eps=1e-5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.norm_q = Ideogram46RMSNorm(self.head_dim, eps=eps)
        self.norm_k = Ideogram46RMSNorm(self.head_dim, eps=eps)
        self.o = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x, attn_mask, cos, sin):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.num_heads, self.head_dim).unbind(2)
        q = self.norm_q(q).transpose(1, 2)
        k = self.norm_k(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.o(out.transpose(1, 2).reshape(b, n, -1))


class Ideogram46MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Ideogram46TransformerBlock(nn.Module):
    def __init__(self, hidden_size, intermediate_size, num_heads, norm_eps, adaln_dim):
        super().__init__()
        self.attention = Ideogram46Attention(hidden_size, num_heads, eps=1e-5)
        self.feed_forward = Ideogram46MLP(hidden_size, intermediate_size)
        self.attention_norm1 = Ideogram46RMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm1 = Ideogram46RMSNorm(hidden_size, eps=norm_eps)
        self.attention_norm2 = Ideogram46RMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm2 = Ideogram46RMSNorm(hidden_size, eps=norm_eps)
        self.adaln_modulation = nn.Linear(adaln_dim, 4 * hidden_size, bias=True)

    def forward(self, x, attn_mask, cos, sin, adaln_input):
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaln_modulation(adaln_input).chunk(4, dim=-1)
        attn = self.attention(self.attention_norm1(x) * (1.0 + scale_msa), attn_mask, cos, sin)
        x = x + torch.tanh(gate_msa) * self.attention_norm2(attn)
        x = x + torch.tanh(gate_mlp) * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * (1.0 + scale_mlp)))
        return x


def _sinusoidal_embedding(t, dim, scale=1e4):
    t = t.float()
    half = dim // 2
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -(math.log(scale) / (half - 1)))
    emb = t.unsqueeze(-1) * freq
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return F.pad(emb, (0, 1)) if dim % 2 else emb


class Ideogram46EmbedScalar(nn.Module):
    def __init__(self, dim, input_range=(0.0, 1.0)):
        super().__init__()
        self.dim = dim
        self.range_min, self.range_max = input_range
        self.mlp_in = nn.Linear(dim, dim, bias=True)
        self.mlp_out = nn.Linear(dim, dim, bias=True)

    def forward(self, x):
        scaled = 1e4 * (x.float() - self.range_min) / (self.range_max - self.range_min)
        emb = _sinusoidal_embedding(scaled, self.dim)
        dtype = getattr(self.mlp_in, "compute_dtype", None) or self.mlp_in.weight.dtype
        if not dtype.is_floating_point:
            dtype = torch.bfloat16
        return self.mlp_out(F.silu(self.mlp_in(emb.to(dtype))))


class Ideogram46FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels, adaln_dim):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaln_modulation = nn.Linear(adaln_dim, hidden_size, bias=True)

    def forward(self, x, c):
        return self.linear(self.norm_final(x) * (1.0 + self.adaln_modulation(F.silu(c))))


class Ideogram46Transformer2DModel(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True
    _no_split_modules = ["Ideogram46TransformerBlock"]

    @register_to_config
    def __init__(self, adaln_dim=512, attention_head_dim=256, in_channels=128, intermediate_size=12288,
                 llm_features_dim=53248, mrope_section=(24, 20, 20), norm_eps=1e-5, num_attention_heads=18,
                 num_layers=34, ref_in_channels=512, rope_theta=5000000):
        super().__init__()
        hidden = attention_head_dim * num_attention_heads
        self.in_channels = in_channels
        self.gradient_checkpointing = False

        self.input_proj = nn.Linear(in_channels, hidden, bias=True)
        self.ref_latent_proj = nn.Linear(ref_in_channels, hidden, bias=True)
        self.llm_cond_norm = Ideogram46RMSNorm(llm_features_dim, eps=1e-6)
        self.llm_cond_proj = nn.Linear(llm_features_dim, hidden, bias=True)
        self.t_embedding = Ideogram46EmbedScalar(hidden, input_range=(0.0, 1.0))
        self.adaln_proj = nn.Linear(hidden, adaln_dim, bias=True)
        self.embed_image_indicator = nn.Embedding(2, hidden)
        self.reference_latent_indicator = nn.Embedding(2, hidden)
        self.rotary_emb = Ideogram46MRoPE(attention_head_dim, rope_theta, mrope_section)
        self.layers = nn.ModuleList([
            Ideogram46TransformerBlock(hidden, intermediate_size, num_attention_heads, norm_eps, adaln_dim)
            for _ in range(num_layers)])
        self.final_layer = Ideogram46FinalLayer(hidden, in_channels, adaln_dim)

    def forward(self, x, llm_features, ref_latents, timestep, position_ids, segment_ids, indicator):
        """
        Velocidad (imagen - ruido) en las posiciones de la imagen de salida. x: [B, L, 128] (ceros fuera de la
        imagen), llm_features: [B, L, 53248], ref_latents: [B, L, 512], timestep: [B] con 0 = ruido, 1 = imagen.
        Devuelve [B, L, 128]: solo valen las posiciones con indicador OUTPUT_IMAGE_INDICATOR.
        """
        dtype = self.embed_image_indicator.weight.dtype
        out_mask = (indicator == OUTPUT_IMAGE_INDICATOR).to(dtype).unsqueeze(-1)
        llm_mask = (indicator == LLM_TOKEN_INDICATOR).to(dtype).unsqueeze(-1)
        ref_mask = (indicator == INPUT_IMAGE_LATENT_INDICATOR).to(dtype).unsqueeze(-1)

        h = self.input_proj(x.to(dtype) * out_mask) * out_mask
        if bool(ref_mask.any()):
            h = h + self.ref_latent_proj(ref_latents.to(dtype) * ref_mask) * ref_mask

        t_cond = self.t_embedding(timestep)
        if timestep.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(self.adaln_proj(t_cond.to(dtype)))

        h = h + self.llm_cond_proj(self.llm_cond_norm(llm_features.to(dtype) * llm_mask)) * llm_mask
        h = h + self.embed_image_indicator((indicator == OUTPUT_IMAGE_INDICATOR).long())
        h = h + self.reference_latent_indicator((indicator == INPUT_IMAGE_LATENT_INDICATOR).long())

        cos, sin = self.rotary_emb(position_ids)
        cos, sin = cos.to(h.dtype), sin.to(h.dtype)
        # Máscara por segmentos (cada muestra con lo suyo; el relleno solo consigo mismo). Sin relleno, ninguna:
        # SDPA puede usar su kernel más rápido.
        if bool((segment_ids == segment_ids[:, :1]).all()):
            attn_mask = None
        else:
            attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)

        for block in self.layers:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                h = self._gradient_checkpointing_func(block, h, attn_mask, cos, sin, adaln_input)
            else:
                h = block(h, attn_mask, cos, sin, adaln_input)
        return self.final_layer(h, adaln_input)
