#!/usr/bin/env python3
"""Pixel-accurate original-style subtitle renderer for garlic-drama-swap.

Grafted from `garlic-song-swap/scripts/caption_render.py` (exact pixel-mask IoU font fitting,
dark-shell stroke-width measurement, ALL 3 subtitle styles, locked baseline & center,
bright-background rescue, compound/contraction preservation) and adapted for short-form
drama ads (`swap.py captions`).

Supports ALL THREE major ad-subtitle styles automatically from source video pixels:
  1. Black-outlined fixed-baseline captions (1-line and 2-line, e.g. Helvetica Neue Medium +
     crisp 2px black outer stroke + soft drop shadow, exact separate 1-line and 2-line
     baseline anchors measured directly from the source film).
  2. Black-outlined + per-word colored karaoke text fill (e.g. Anton ALL-CAPS + thick 4px
     black stroke + cyan/yellow active spoken word fill, tracking lit word index per frame).
  3. Karaoke rounded highlight-pill captions (vivid colored rounded pill behind ANY active
     spoken word on 1- or 2-line captions).

Guarantees:
  - NEVER copies raw pixels via LaMa matte subtraction (zero ghost boxes or pouch-print bleed).
  - NEVER invents Whisper captions on shots where the source had none (e.g. sticker-only CTA).
  - Applies exact case- & punctuation-preserving rewrites (`Resilia -> NutriSecret`,
    `Two every morning -> Three every morning`, `60 softgels -> 180 softgels`, etc.).
  - Outputs `RUN/captions/preview_compare.jpg` (`ORIG (L) | NEW (R)`) for visual QA.
"""
from __future__ import annotations

import oscompat  # noqa: E402,F401
import difflib
import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import caption_clean as cc
import competitor as comp
import media_pipeline as media

SCHEMA = 'garlic-drama-caption-render-v2'
MIN_EVENT = 2
FLICKER = 8

_FONTS_DIR = Path(__file__).resolve().parents[1] / 'assets' / 'fonts'

# Candidate fonts for karaoke rounded-pill bold/heavy captions
KARAOKE_FONT_CANDIDATES = [
    ('/System/Library/Fonts/Supplemental/Arial Black.ttf', 0),
    ('/System/Library/Fonts/Avenir Next.ttc', 8),            # Avenir Next Heavy
    ('/System/Library/Fonts/Avenir Next.ttc', 0),            # Avenir Next Bold
    ('/System/Library/Fonts/HelveticaNeue.ttc', 1),          # Helvetica Neue Bold
    ('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 0),
    ('/System/Library/Fonts/HelveticaNeue.ttc', 9),          # Helvetica Neue Condensed Black
    (str(_FONTS_DIR / 'Anton-Regular.ttf'), 0),
    ('/System/Library/Fonts/Supplemental/Impact.ttf', 0),
    ('C:/Windows/Fonts/ariblk.ttf', 0),
    ('C:/Windows/Fonts/arialbd.ttf', 0),
    ('C:/Windows/Fonts/segoeuib.ttf', 0),
    (str(_FONTS_DIR / 'LiberationSans-Bold.ttf'), 0),
]

# Candidate fonts for black-outlined subtitles (regular sans & condensed display — grafted from garlic-song-swap)
OUTLINE_FONT_CANDIDATES = [
    ('/System/Library/Fonts/HelveticaNeue.ttc', 10),         # Helvetica Neue Medium (CapCut/Resilia classic)
    ('/System/Library/Fonts/HelveticaNeue.ttc', 0),          # Helvetica Neue Regular
    ('/System/Library/Fonts/Supplemental/Arial.ttf', 0),     # Arial Regular
    ('/System/Library/Fonts/HelveticaNeue.ttc', 1),          # Helvetica Neue Bold
    ('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 0),
    ('/System/Library/Fonts/Helvetica.ttc', 0),
    ('/System/Library/Fonts/Avenir Next.ttc', 5),            # Avenir Next Medium
    ('/System/Library/Fonts/Avenir Next.ttc', 0),            # Avenir Next Bold
    (str(_FONTS_DIR / 'Anton-Regular.ttf'), 0),              # Anton Regular (TikTok/CapCut condensed ALL-CAPS)
    ('/System/Library/Fonts/Supplemental/Impact.ttf', 0),
    ('/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf', 0),
    ('/System/Library/Fonts/Supplemental/Futura.ttc', 3),
    ('/System/Library/Fonts/Avenir Next Condensed.ttc', 0),
    ('C:/Windows/Fonts/arial.ttf', 0),
    ('C:/Windows/Fonts/arialbd.ttf', 0),
    ('C:/Windows/Fonts/impact.ttf', 0),
    ('C:/Windows/Fonts/segoeui.ttf', 0),
    (str(_FONTS_DIR / 'LiberationSans-Bold.ttf'), 0),
]

COMMON_SHORT_WORDS = {
    'a', 'i', 'in', 'on', 'of', 'to', 'no', 'so', 'go', 'do', 'my', 'me', 'we', 'he', 'up', 'at', 'by', 'or', 'if', 'it', 'is', 'as', 'be',
    'the', 'and', 'for', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his',
    'how', 'man', 'new', 'now', 'old', 'see', 'two', 'four', 'way', 'who', 'boy', 'did', 'its', 'let', 'put', 'say', 'she', 'too', 'use', 'off',
    'stop', 'week', 'same', 'good', 'back', 'long', 'take', 'took', 'held', 'came', 'went', 'said', 'made', 'more', 'most', 'only', 'over',
    'such', 'than', 'that', 'them', 'then', 'this', 'time', 'very', 'when', 'will', 'with', 'your', 'from', 'have', 'been', 'into', 'just',
    'like', 'look', 'make', 'much', 'must', 'name', 'need', 'next', 'open', 'part', 'real', 'rest', 'room', 'side', 'some', 'tell', 'they',
    'want', 'well', 'were', 'what', 'work', 'year', 'body', 'life', 'home', 'love', 'face', 'hand', 'head', 'mind', 'felt', 'down', 'write',
    'sale', 'ends', 'today', 'right', 'weeks', 'years', 'first', 'still', 'stock', 'night', 'pouch', 'house', 'woman', 'women', 'after',
    'about', 'every', 'never', 'other', 'there', 'their', 'these', 'thing', 'think', 'three', 'under', 'where', 'which', 'while', 'world',
    'would', 'could', 'going', 'being', 'doing', 'taken', 'given', 'found', 'heard', 'built', 'clean', 'clear', 'quiet', 'sleep', 'slept',
    'soft', 'gels', 'grab', 'link', 'below', 'means', 'money', 'batch', 'small', 'dark', 'age', 'aged', 'raw', 'ate', 'road', 'walls',
    'pills', 'truck', 'card', 'cuff', 'seat', 'pass', 'read', 'smell', 'pale', 'stinks', 'amber', 'walt', 'pack', 'cooler', 'fella',
    'young', 'sixty', 'days', 'morning', 'every', 'garlic', 'mother', 'wife', 'swede', 'county', 'coffee', 'black', 'five',
}

COMPOUND_PARTS = {
    'softgels': ('soft', 'gels'),
    'softgel': ('soft', 'gel'),
    'odourless': ('odorless',),
    'everyday': ('every', 'day'),
    'moneyback': ('money', 'back', 'money-back'),
    'thirty': ('30',),
    'sixty': ('60',),
    'twenty': ('20',),
    'eighteen': ('18',),
    'fourteen': ('14',),
    'two': ('2',),
    'three': ('3',),
    'four': ('4',),
}

STOP = {
    'and', 'the', 'for', 'from', 'her', 'his', 'you', 'your', 'with', 'out', 'off', 'one', 'are', 'was', 'but', 'not', 'its', 'that', 'this',
    'de', 'la', 'el', 'en', 'un', 'una', 'con', 'por', 'para', 'del', 'los', 'las', 'al', 'que', 'tus', 'sus', 'mis',
}


def tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9áéíóúñüÁÉÍÓÚÑÜ'%]+", text or '')


def _norm(tok: str) -> str:
    return re.sub(r"[^a-z0-9áéíóúñü'%]", '', (tok or '').lower())


def match_case(old: str, new: str) -> str:
    if old.isupper() and len(old) > 1:
        return new.upper()
    if old[:1].isupper():
        return ' '.join('NutriSecret' if w.lower() == 'nutrisecret' else (w[:1].upper() + w[1:]) for w in new.split())
    return ' '.join('NutriSecret' if w.lower() == 'nutrisecret' else (w.lower() if old.islower() else w) for w in new.split())


def load_font(style: dict, size: float | None = None) -> ImageFont.FreeTypeFont:
    sz = max(8, int(round(size if size is not None else style.get('font_size', 32))))
    fp = style.get('font_path')
    idx = int(style.get('font_index', 0))
    if fp and Path(fp).is_file():
        return ImageFont.truetype(fp, sz, index=idx)
    cands = OUTLINE_FONT_CANDIDATES if style.get('outlined') else KARAOKE_FONT_CANDIDATES
    for p, i in cands:
        if Path(p).is_file():
            return ImageFont.truetype(p, sz, index=i)
    return ImageFont.load_default()


def strokes(mask: np.ndarray) -> np.ndarray:
    """Pixels that are letter strokes (solid areas wider than a stroke removed)."""
    m = mask.astype(np.uint8)
    solid = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    return mask & ~cv2.dilate(solid, np.ones((3, 3), np.uint8)).astype(bool)


def accent_letter_mask(crop: np.ndarray, accent_rgb=None) -> np.ndarray:
    """Bright saturated colored letter strokes (e.g. cyan/yellow per-word karaoke text fill)."""
    max_c = crop.max(axis=2)
    min_c = crop.min(axis=2)
    spread = max_c - min_c
    if accent_rgb is not None:
        dist = np.abs(crop - np.array(accent_rgb, np.int16)).max(axis=2)
        return (dist <= 62) & (max_c >= 150) & (spread >= 55)
    return (max_c >= 180) & (spread >= 85) & (min_c <= 155)


def measure_outline(crop: np.ndarray, letter_mask: np.ndarray) -> tuple[bool, float, int]:
    """Detect whether letter strokes are surrounded by a crisp dark outline, plus measure stroke width (1..5px)."""
    if letter_mask.sum() < 12:
        return False, 0.0, 2
    m = letter_mask.astype(np.uint8)
    outer = cv2.dilate(m, np.ones((5, 5), np.uint8)).astype(bool)
    inner = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(bool)
    ring = outer & ~letter_mask
    if ring.sum() < 12:
        return False, 0.0, 2
    luma = crop.max(axis=2)
    dark_ratio = float((luma[ring] <= 75).mean())
    tight_ring = inner & ~letter_mask
    tight_dark = float((luma[tight_ring] <= 90).mean()) if tight_ring.any() else dark_ratio
    has_ol = (dark_ratio >= 0.38 or tight_dark >= 0.48)
    if not has_ol:
        return False, max(dark_ratio, tight_dark), 0
    est_sw = 2
    for r in (2, 3, 4, 5):
        k = 2 * r + 1
        d_cur = cv2.dilate(m, np.ones((k, k), np.uint8)).astype(bool)
        d_prev = cv2.dilate(m, np.ones((k - 2, k - 2), np.uint8)).astype(bool)
        shell = d_cur & ~d_prev
        min_cov = 0.52 if r >= 4 else 0.42
        max_luma = 55 if r >= 4 else 65
        if shell.sum() >= 15 and float((luma[shell] <= max_luma).mean()) >= min_cov:
            est_sw = r
        else:
            break
    return True, max(dark_ratio, tight_dark), est_sw


def box_colour(frame: np.ndarray, box) -> np.ndarray | None:
    """Median RGB of a genuine bounded saturated highlight pill inside box.
    Rejects orange/brown packaging, wood, or skin behind white outlined captions by requiring:
    (1) high HSV saturation (>= 145) & brightness, (2) a solid block that ENDS inside the search
    area (never running off the crop border like an orange pouch wave or shirt), and (3) white
    letters sitting inside that solid pill."""
    H, W = frame.shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    px, py = max(8, h), max(6, int(0.65 * h))
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(W, x + w + px), min(H, y + h + py)
    sub = frame[y0:y1, x0:x1]
    if sub.size == 0 or w < 10 or h < 10:
        return None
    bx0, by0 = x - x0, y - y0
    bx1, by1 = min(sub.shape[1], bx0 + w), min(sub.shape[0], by0 + h)
    inner = sub[by0:by1, bx0:bx1]
    if inner.size == 0:
        return None
    hsv_in = cv2.cvtColor(inner, cv2.COLOR_RGB2HSV)
    strong_in = (hsv_in[..., 1] >= 145) & (hsv_in[..., 2] >= 110)
    if strong_in.mean() < 0.14 or strong_in.sum() < 45:
        return None
    c16 = inner.astype(np.int16)
    coloured = c16[strong_in]
    med = np.median(coloured, axis=0)
    close = np.abs(coloured - med).max(axis=1) <= 42
    if close.mean() < 0.58 or close.sum() < 45:
        return None
    # Check connected solid block in the expanded search crop: a real pill ends INSIDE the search crop!
    sub16 = sub.astype(np.int16)
    near = ((np.abs(sub16 - med).max(axis=2) <= 48) & (cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)[..., 1] >= 115)).astype(np.uint8)
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(near, 8)
    if n_cc < 2:
        return None
    seed = np.zeros_like(near)
    seed[by0:by1, bx0:bx1] = strong_in.astype(np.uint8)
    hit_labels = set(np.unique(lab[(seed > 0) & (near > 0)])) - {0}
    if not hit_labels:
        return None
    sel = np.isin(lab, list(hit_labels))
    # Reject colour regions that touch the outer search border (pouches, tables, walls, shirts!)
    if sel[0].any() or sel[-1].any() or sel[:, 0].any() or sel[:, -1].any():
        return None
    solid = cv2.morphologyEx(sel.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    if solid.sum() < max(50, int(w * h * 0.10)):
        return None
    return np.median(coloured[close], axis=0)


def _runs(cols: np.ndarray, gap: int) -> list[tuple[int, int]]:
    idx = np.flatnonzero(cols)
    if not len(idx):
        return []
    out, a, p = [], int(idx[0]), int(idx[0])
    for c in idx[1:]:
        c = int(c)
        if c - p > gap:
            out.append((a, p + 1))
            a = c
        p = c
    out.append((a, p + 1))
    return out


def _seg_vocab(seg: dict, extra_brands: set[str]) -> list[str]:
    words: list[str] = [
        'NutriSecret', 'Resilia', 'Aged', 'Odorless', 'Garlic', 'CoQ10', 'Ubiquinol',
        'S-allyl', 'cysteine', 'Softgels', 'Minnesota', 'Swede', 'Walt', 'amber',
        'Eighteen', 'Sixty', 'Three', 'Four', 'Two', 'Coleman',
    ]
    for sp in seg.get('speech') or []:
        raw = sp.get('text') or ''
        toks = tokens(raw)
        words.extend(toks)
        for hy in re.findall(r"[A-Za-z0-9]+-[A-Za-z0-9]+", raw):
            words.append(hy)
        for t in toks:
            parts = COMPOUND_PARTS.get(t.lower())
            if parts:
                words.extend(parts)
    rw = seg.get('rewrites') or {}
    for r in (rw.get('dialogue') or []) + (rw.get('vo') or []):
        for k in ('original', 'rewrite'):
            raw = r.get(k) or ''
            toks = tokens(raw)
            words.extend(toks)
            for hy in re.findall(r"[A-Za-z0-9]+-[A-Za-z0-9]+", raw):
                words.append(hy)
            for t in toks:
                parts = COMPOUND_PARTS.get(t.lower())
                if parts:
                    words.extend(parts)
    for b in extra_brands:
        words.extend(tokens(b))
    # Remove known Whisper ASR misspellings so canonical spellings win
    bad_asr = {'s-alil', 'alil', 'allil', 'systeine', 'recilia', 'resillia', 'ghen'}
    words = [w for w in words if w.lower() not in bad_asr]
    return list(dict.fromkeys(words))


def _seg_mapping(seg: dict, extra_brands: set[str], target_brand: str = 'NutriSecret') -> dict[str, str]:
    """Build {old_lower: new_word} mapping for this segment from rewrites + competitor brand names."""
    out: dict[str, str] = {}
    for b in extra_brands:
        b_clean = b.strip()
        if b_clean and len(b_clean) >= 4:
            out[b_clean.lower()] = target_brand
    for k in list(out.keys()):
        if k == 'resilia':
            for v in ('recilia', 'resillia', 'resilaia', 'resilias', 'lesilia'):
                out.setdefault(v, target_brand)
    rw = seg.get('rewrites') or {}
    for r in (rw.get('dialogue') or []) + (rw.get('vo') or []):
        a = tokens(r.get('original') or '')
        b = tokens(r.get('rewrite') or '')
        for tag, i0, i1, j0, j1 in difflib.SequenceMatcher(None, [t.lower() for t in a], [t.lower() for t in b], autojunk=False).get_opcodes():
            if tag != 'replace':
                continue
            old, new = a[i0:i1], b[j0:j1]
            phrase_k = ' '.join(old).lower()
            phrase_v = ' '.join(new)
            if phrase_k and phrase_v and phrase_k != phrase_v.lower():
                if ' ' in phrase_k or (len(phrase_k) >= 3 and phrase_k not in STOP):
                    out[phrase_k] = phrase_v
            if len(old) == len(new) and len(old) <= 2:
                for o, n in zip(old, new):
                    ol = o.lower()
                    if len(ol) >= 3 and ol not in STOP and ol != n.lower():
                        out[ol] = n
            # Handle dosage digit/word equivalence (e.g. 'Two every morning' -> 'Three every morning' also catches OCR '2')
            if [x.lower() for x in old] == ['two'] and [x.lower() for x in new] == ['three']:
                out.setdefault('2', '3')
                out.setdefault('two every', 'Three every')
                out.setdefault('two every morning', 'Three every morning')
            if [x.lower() for x in old] == ['two'] and [x.lower() for x in new] == ['four']:
                out.setdefault('2', '4')
                out.setdefault('two every', 'Four every')
                out.setdefault('two every morning', 'Four every morning')
            if [x.lower() for x in old] == ['60'] and [x.lower() for x in new] == ['180']:
                out.setdefault('sixty', 'one hundred eighty')
            if [x.lower() for x in old] == ['60'] and [x.lower() for x in new] == ['240']:
                out.setdefault('sixty', 'two hundred forty')
    return out


def _says_spoken(text: str, spoken_set: set[str]) -> bool:
    ws = [_norm(t) for t in text.split()]
    ws = [w for w in ws if w]
    if not ws:
        return False
    long_ws = [w for w in ws if len(w) >= 3]
    if long_ws:
        for w in long_ws:
            if w in spoken_set:
                return True
            if any(abs(len(w) - len(s)) <= 2 and difflib.SequenceMatcher(None, w, s).ratio() >= 0.76 for s in spoken_set if len(s) >= 3):
                return True
        return False
    return all(w in spoken_set or w in COMMON_SHORT_WORDS for w in ws)


def _is_product_print_only(text: str, spoken_set: set[str]) -> bool:
    """Reject packaging print or CTA stickers when they are NOT spoken subtitles in this segment."""
    low = text.strip().lower()
    pouch_phrases = (
        'dietary supplement', 'aged odorless', 'with coq10', 'coq10 ubiquinol',
        'standardized for', 'heart & circ', 'healthy cholesterol', 'easy to swallow',
        '60 softgels', '180 softgels', '240 softgels', '2,050 mg', '2,150 mg', 'hansen freight', 'freight lines',
        'money-back guarantee', 'order now', 'up to 70%',
    )
    if any(p in low for p in pouch_phrases):
        if not _says_spoken(text, spoken_set) or any(p in low for p in ('aged odorless', 'with coq10', 'dietary supplement', 'hansen freight', 'easy to swallow')):
            return True
    ws = [_norm(t) for t in text.split() if _norm(t)]
    if not ws:
        return True
    banned = {_norm(w) for p in cc.PRODUCT_WORDS for w in p.split() if len(_norm(w)) >= 4} - spoken_set
    if all(w in banned for w in ws):
        return True
    return False


def _preserve_punct_case(raw_tok: str, target_word: str, force_upper: bool = False) -> str:
    m = re.match(r'^([^A-Za-z0-9áéíóúñüÁÉÍÓÚÑÜ%]*)(.*?)([^A-Za-z0-9áéíóúñüÁÉÍÓÚÑÜ%]*)$', raw_tok)
    if not m:
        return target_word.upper() if force_upper else target_word
    lead, core, trail = m.groups()
    trail = re.sub(r'([,.!?])\1+$', r'\1', trail)
    if not core:
        return raw_tok
    if force_upper or (core.isupper() and len(core) > 1):
        fixed = target_word.upper()
    elif core[:1].isupper() and core[1:].islower():
        fixed = 'NutriSecret' if target_word.lower() == 'nutrisecret' else (target_word[:1].upper() + target_word[1:])
    else:
        fixed = match_case(core, target_word)
    return f'{lead}{fixed}{trail}'


def _looks_like_clean_word(core: str) -> bool:
    if not core or len(core) > 22:
        return False
    if re.fullmatch(r'\d+(?:%|-[A-Za-zÁÉÍÓÚÑÜáéíóúñü]+)?', core):
        return True
    if not re.fullmatch(r"[A-Za-zÁÉÍÓÚÑÜáéíóúñü][A-Za-z'áéíóúñüÁÉÍÓÚÑÜ-]*", core):
        return False
    low = core.lower()
    if len(low) >= 3 and not re.search(r'[aeiouyáéíóúü]', low):
        return False
    if re.search(r'([a-z])\1\1', low):
        return False
    return True


def _split_glued_words(key: str, lower: dict[str, str], depth: int = 0) -> list[str] | None:
    """Recursively split glued OCR words like 'couldsmellher' -> ['could','smell','her'] or 'wayido' -> ['way','i','do']."""
    if depth > 4 or len(key) < (3 if depth > 0 else 4):
        return None
    if key in lower:
        return [lower[key]]
    # Prefer longest prefix word in spoken vocab (or common short words)
    vocab = set(lower.keys()) | COMMON_SHORT_WORDS
    for split_i in range(len(key) - 2, 0, -1):
        a_p, b_p = key[:split_i], key[split_i:]
        if split_i == 1 and a_p not in ('i', 'a'):
            continue
        if a_p in vocab:
            if b_p in lower:
                return [lower.get(a_p, a_p), lower[b_p]]
            if b_p in COMMON_SHORT_WORDS and a_p in lower:
                return [lower[a_p], b_p]
            rest = _split_glued_words(b_p, lower, depth + 1)
            if rest is not None and (a_p in lower or any(w.lower() in lower for w in rest)):
                return [lower.get(a_p, a_p)] + rest
    return None


_POUCH_NOISE_TOKS = {
    'coqio', 'coqto', 'coql', 'coq10', 'ubiquinol', 'esteral', 'suppori', 'supp',
    'suppl', 'odorless', 'resilia', 'recilia', 'garlic', 'softgels', 'dietary',
    'standardized', 'cholesterol', 'swallow', 'circulatory',
}


def clean_line(text: str, words: list[str], verified_caption: bool = False, force_upper: bool = False) -> str:
    """Clean OCR caption line against segment speech vocabulary while preserving exact punctuation, hyphens, and contractions."""
    lower = {w.lower(): w for w in words}
    raw_text = re.sub(r'\s*[•·|]\s*$', '', (text or '').strip())
    raw_text = raw_text.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"')
    raw_text = re.sub(r'[®©™*]+', ' ', raw_text)
    # Fix OCR 'l' for capital 'I' in contractions ("l've" -> "I've", "l'm" -> "I'm", "l'd" -> "I'd")
    raw_text = re.sub(r"\bl'(ve|m|d|ll)\b", r"I'\1", raw_text)

    # Split spurious OCR punctuation joining two known words (e.g. 'put-her' -> 'put her', 'A-DARK' -> 'A DARK')
    # while keeping genuine compounds ('S-allyl', '30-day', 'thirty-two', 'ninety-six', 'money-back')
    keep_hyphens = {'s-allyl', '30-day', '60-day', 'thirty-two', 'ninety-six', 'money-back', 'third-party', 'coq10'}
    expanded_toks = []
    for tok in raw_text.split():
        m_hy = re.fullmatch(r'([A-Za-z]+)-([A-Za-z]+)([,.!?"\']*)', tok)
        if m_hy and f'{m_hy.group(1)}-{m_hy.group(2)}'.lower() not in keep_hyphens:
            a_l, b_l = m_hy.group(1).lower(), m_hy.group(2).lower()
            if (a_l in lower or a_l in COMMON_SHORT_WORDS) and (b_l in lower or b_l in COMMON_SHORT_WORDS):
                expanded_toks.extend([m_hy.group(1), m_hy.group(2) + m_hy.group(3)])
                continue
            # Handle pouch prefix glued before hyphen: 'GAput-her' -> 'put', 'her'
            stripped = re.sub(r'^(?:gar|ga|g|ris|res|w|f)', '', a_l)
            if stripped != a_l and stripped in lower and (b_l in lower or b_l in COMMON_SHORT_WORDS):
                expanded_toks.extend([lower[stripped], m_hy.group(2) + m_hy.group(3)])
                continue
        expanded_toks.append(tok)

    out: list[str] = []
    toks = expanded_toks
    for idx, tok in enumerate(toks):
        if tok in ('|', 'l', 'L', '1') and ('i' in lower or force_upper) and len(toks) >= 2:
            out.append('I')
            continue
        if idx == 0 and tok == 'U' and 'i' in lower and 'u' not in lower and len(toks) >= 2:
            out.append('I')
            continue
        m = re.match(r'^([^A-Za-z0-9áéíóúñüÁÉÍÓÚÑÜ%]*)(.*?)([^A-Za-z0-9áéíóúñüÁÉÍÓÚÑÜ%]*)$', tok)
        lead, core, trail = m.groups() if m else ('', tok, '')
        lead = re.sub(r'^[-–—•·]+', '', lead)
        trail = re.sub(r'([,.!?])\1+$', r'\1', trail)
        if core.endswith("'s") and trail == "'":
            trail = ''
        if not core:
            continue
        key = core.lower()
        # Drop stray ALL-CAPS or garbled pouch-print tokens not spoken in this segment (e.g. COQIO, ESTERAL, SUPPORI, GARLIC)
        if key in _POUCH_NOISE_TOKS and key not in lower:
            continue
        if core.isupper() and len(core) >= 4 and not force_upper and key not in lower:
            # Check if it's a pouch word glued onto a spoken word (e.g. 'RISTWO' -> 'Two')
            m_tail = next((w for w in sorted(lower, key=len, reverse=True) if len(w) >= 3 and key.endswith(w) and len(key) - len(w) <= 4), None)
            if m_tail:
                out.append(_preserve_punct_case(f'{lead}{lower[m_tail]}{trail}', lower[m_tail], force_upper=force_upper))
                continue
            continue
        # Strip pouch-letter prefix glued to start of a spoken word ('GANot'->'Not', 'GAim'->"I'm", 'Ghen'->'Then', 'GAPback'->'back')
        if key not in lower and key not in COMMON_SHORT_WORDS:
            pouch_pref = re.match(r'^(?:GAR|GAP|GA|RIS|RES|AR|G)(.+)$', core)
            if pouch_pref:
                rest_raw = pouch_pref.group(1)
                rest_k = rest_raw.lower()
                if rest_k in lower:
                    out.append(f'{lead}{rest_raw}{trail}')
                    continue
                if rest_k == 'im' and ("i'm" in lower or 'im' in lower):
                    out.append(f"{lead}I'm{trail}")
                    continue
                if rest_k == 'hen' and 'then' in lower:
                    out.append(f"{lead}Then{trail}")
                    continue
        # Preserve hyphenated compounds (S-allyl, 30-day, money-back) and percentages (70%) verbatim
        if re.fullmatch(r'\d+%?', core) or re.fullmatch(r'[A-Za-z0-9]+-[A-Za-z0-9]+', core):
            val = core.upper() if force_upper else core
            out.append(f'{lead}{val}{trail}')
            continue
        # Fix common OCR contraction drop ("its"->"it's", "shell"->"she'll", "dont"->"don't")
        contr_map = (('its', "it's"), ('dont', "don't"), ('aint', "ain't"), ('thats', "that's"),
                     ('isnt', "isn't"), ('youre', "you're"), ('shell', "she'll"), ('im', "I'm"))
        matched_contr = False
        for raw_k, fixed_c in contr_map:
            if key == raw_k and fixed_c.lower() in lower:
                out.append(_preserve_punct_case(f'{lead}{core}{trail}', fixed_c, force_upper=force_upper))
                matched_contr = True
                break
        if matched_contr:
            continue
        if key in lower:
            val = lower[key].upper() if force_upper else (core if not (idx > 0 and core == 'It' and lower[key] == 'it') else 'it')
            out.append(f'{lead}{val}{trail}')
            continue
        # Preserve valid English contractions verbatim
        m_contr = re.fullmatch(r"([a-z]+)'(s|d|m|t|ve|re|ll)", key)
        if verified_caption and m_contr and (
            m_contr.group(1) in lower or m_contr.group(1) in COMMON_SHORT_WORDS
            or m_contr.group(1) in ('didn', 'don', 'won', 'can', 'couldn', 'wouldn', 'shouldn', 'isn', 'aren', 'wasn', 'weren', 'haven', 'hasn', 'ain', 'who', 'she', 'he', 'they', 'we', 'i')
        ):
            val = core.upper() if force_upper else core
            out.append(f'{lead}{val}{trail}')
            continue
        # Recursively split glued multi-word OCR strings ('couldsmellher', 'Twoeverymorning')
        glued_list = _split_glued_words(key, lower)
        if glued_list and len(glued_list) >= 2:
            if force_upper or (core.isupper() and len(core) > 1):
                glued_list = [w.upper() for w in glued_list]
            elif core[:1].isupper():
                glued_list[0] = glued_list[0][:1].upper() + glued_list[0][1:]
            glued_list[0] = lead + glued_list[0]
            glued_list[-1] = glued_list[-1] + trail
            out.extend(glued_list)
            continue
        # Trailing OCR noise glued to a spoken word
        prefix_hit = next(
            (w for w in sorted(lower, key=len, reverse=True)
             if len(w) >= 3 and key.startswith(w) and len(key) - len(w) <= 3
             and not re.fullmatch(r"'(?:s|d|m|t|ve|re|ll)", key[len(w):])
             and (not key[len(w):].isalpha() or key[len(w):] in ('s', 'ss', 'as', 'a'))),
            None,
        )
        if prefix_hit and key != prefix_hit + 's':
            out.append(_preserve_punct_case(f'{lead}{core[:len(prefix_hit)]}{trail}', lower[prefix_hit], force_upper=force_upper))
            continue
        # Never fuzzy-mutate an already valid common English word (e.g. 'the' -> 'then', 'into' -> 'in to')!
        if key in COMMON_SHORT_WORDS:
            val = core.upper() if force_upper else core
            out.append(f'{lead}{val}{trail}')
            continue
        # Fuzzy match against spoken vocabulary (catches 'tive'->'five', 'swede', etc.)
        best = max(lower, key=lambda w: difflib.SequenceMatcher(None, key, w).ratio(), default=None)
        ratio = difflib.SequenceMatcher(None, key, best).ratio() if best else 0.0
        if best and ratio >= 0.74 and abs(len(key) - len(best)) <= 2:
            if "'" in best and "'" not in key:
                val = core.upper() if force_upper else core
                out.append(f'{lead}{val}{trail}')
            else:
                out.append(_preserve_punct_case(f'{lead}{core}{trail}', lower[best], force_upper=force_upper))
            continue
        if verified_caption and _looks_like_clean_word(core):
            val = core.upper() if force_upper else core
            out.append(f'{lead}{val}{trail}')
    return ' '.join(out)


def remap_with_lit(text: str, lit_idx: int | None, mapping: dict[str, str], lit_words: list[int] | None = None) -> tuple[str, int | None, list[int]]:
    """Replace old brand/dosage/product words in `text` while keeping `lit_idx` & `lit_words` locked onto active words."""
    if not mapping or not text:
        return text, lit_idx, list(lit_words or [])
    toks = text.split()
    cur_lit = lit_idx
    cur_lits = list(lit_words or [])
    for _ in range(4):
        low = [_norm(t) for t in toks]
        best = None
        for k, v in mapping.items():
            kt, vt = k.split(), v.split()
            for i in range(len(kt)):
                for p in range(len(low)):
                    n = 0
                    while i + n < len(kt) and p + n < len(low) and kt[i + n] == low[p + n]:
                        n += 1
                    if n and any((len(w) >= 3 and w not in STOP) or w.isdigit() for w in kt[i:i + n]) and (best is None or n > best[0]):
                        best = (n, p, i, kt, vt)
        if not best:
            break
        n, p, i, kt, vt = best
        a = round(i * len(vt) / len(kt))
        b = max(a + 1, round((i + n) * len(vt) / len(kt)))
        new = list(vt[a:b] or vt[-1:])
        old = toks[p:p + n]
        lead = re.match(r'^([^A-Za-z0-9áéíóúñüÁÉÍÓÚÑÜ]*)', old[0]).group(1)
        tail = old[-1][len(old[-1].rstrip(',.!?"\'')):]
        if all(o.isupper() and len(_norm(o)) > 1 for o in old):
            new = [w.upper() for w in new]
        elif all(o[:1].isupper() for o in old if _norm(o)):
            new = ['NutriSecret' if w.lower() == 'nutrisecret' else (w[:1].upper() + w[1:]) for w in new]
        elif old[0][:1].isupper():
            new = [('NutriSecret' if new[0].lower() == 'nutrisecret' else (new[0][:1].upper() + new[0][1:]))] + [
                'NutriSecret' if w.lower() == 'nutrisecret' else w.lower() for w in new[1:]
            ]
        else:
            new = ['NutriSecret' if w.lower() == 'nutrisecret' else w.lower() for w in new]
        new[0] = lead + new[0]
        new[-1] += tail
        delta = len(new) - n
        if cur_lit is not None:
            if p <= cur_lit < p + n:
                cur_lit = p + min(len(new) - 1, cur_lit - p)
            elif cur_lit >= p + n:
                cur_lit += delta
        if cur_lits:
            mapped_lits = []
            for li in cur_lits:
                if p <= li < p + n:
                    mapped_lits.append(p + min(len(new) - 1, li - p))
                elif li >= p + n:
                    mapped_lits.append(li + delta)
                else:
                    mapped_lits.append(li)
            cur_lits = sorted(set(mapped_lits))
        toks = toks[:p] + new + toks[p + n:]
    return ' '.join(toks), cur_lit, cur_lits


def _det_is_outlined_caption(frame: np.ndarray, box, word_highlight_color=None) -> bool:
    """Quick per-detection check BEFORE row-merging so dark pouch print ('WITH CoQ10 UBIQUINOL', 'GARLIC')
    on the same Y row as a white black-outlined subtitle is dropped before rows_of() can glue it on!"""
    H, W = frame.shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    if w < 6 or h < 8:
        return False
    X0, Y0 = max(0, x - 6), max(0, y - 6)
    X1, Y1 = min(W, x + w + 6), min(H, y + h + 6)
    crop = frame[Y0:Y1, X0:X1].astype(np.int16)
    if crop.size == 0:
        return False
    sp = crop.max(axis=2) - crop.min(axis=2)
    wh = strokes((crop.min(axis=2) >= 185) & (sp <= 40))
    acc = strokes(accent_letter_mask(crop, word_highlight_color)) if word_highlight_color else np.zeros(wh.shape, bool)
    fill = wh | acc
    if fill.sum() < 12:
        return False
    ol, _, _ = measure_outline(crop, fill)
    return ol


def rows_of(dets: list[dict]) -> list[dict]:
    """Group horizontally adjacent OCR detections on the same visual line into single rows."""
    rows: list[dict] = []
    for d in sorted(dets, key=lambda d: (d['bbox'][1], d['bbox'][0])):
        x, y, w, h = d['bbox']
        placed = False
        for r in rows:
            rx, ry, rw, rh = r['bbox']
            ov = min(y + h, ry + rh) - max(y, ry)
            horiz_gap = max(x - (rx + rw), rx - (x + w))
            if ov >= 0.45 * min(h, rh) and horiz_gap <= max(45, min(h, rh) * 1.4):
                nx, ny = min(x, rx), min(y, ry)
                r['bbox'] = [nx, ny, max(x + w, rx + rw) - nx, max(y + h, ry + rh) - ny]
                r['parts'].append(d)
                placed = True
                break
        if not placed:
            rows.append({'bbox': list(d['bbox']), 'parts': [d]})
    for r in rows:
        r['parts'].sort(key=lambda p: p['bbox'][0])
        r['text'] = ' '.join(p['text'].strip() for p in r['parts'] if p['text'].strip())
    rows.sort(key=lambda r: r['bbox'][1] + r['bbox'][3] / 2.0)
    return rows


def detect_row_state(frame: np.ndarray, row_box, words: list[str], highlight_rgb=None,
                     word_highlight_color=None, font_ref: ImageFont.FreeTypeFont | None = None) -> dict:
    """Measure pixel state of one caption row: white/accent strokes, black outline + stroke_width,
    compact binary glyph mask (for exact pixel-IoU font matching), and active highlighted word(s)."""
    H, W = frame.shape[:2]
    x, y, w, h = [int(round(v)) for v in row_box]
    X0, Y0 = max(0, x - 18), max(0, y - 18)
    X1, Y1 = min(W, x + w + 18), min(H, y + h + 18)
    crop = frame[Y0:Y1, X0:X1].astype(np.int16)
    if crop.size == 0 or w <= 0 or h <= 0:
        return {'valid': False}
    spread = crop.max(axis=2) - crop.min(axis=2)
    white_full = (crop.min(axis=2) >= 190) & (spread <= 38)
    bx0, by0 = max(0, x - X0 - 3), max(0, y - Y0 - 3)
    bx1, by1 = min(crop.shape[1], x - X0 + w + 3), min(crop.shape[0], y - Y0 + h + 3)
    box_mask = np.zeros(white_full.shape, bool)
    box_mask[by0:by1, bx0:bx1] = True

    raw_bright_bg = float(((crop[by0:by1, bx0:bx1].min(axis=2) >= 195) & (spread[by0:by1, bx0:bx1] <= 35)).mean())
    white = strokes(white_full) & box_mask
    white_strict = strokes((crop.min(axis=2) >= 215) & (spread <= 32)) & box_mask

    accent = strokes(accent_letter_mask(crop, word_highlight_color)) & box_mask
    if accent.sum() >= 12:
        acc_ol, _, _ = measure_outline(crop, accent)
        if not acc_ol:
            accent[:] = False
    else:
        accent[:] = False

    lit_idx = None
    box_h = pad_x = pad_y = None
    hmask = np.zeros(white.shape, bool)
    if highlight_rgb is not None:
        h_arr = np.array(highlight_rgb, np.int16)
        dist = np.abs(crop - h_arr).max(axis=2)
        sat = crop.max(axis=2) - crop.min(axis=2)
        hmask = (dist <= 52) & (sat >= 65)
        col_frac = hmask.mean(axis=0)
        hruns = _runs(col_frac >= 0.28, gap=6)
        best_pill = None
        for hx0, hx1 in hruns:
            if hx1 - hx0 < 14:
                continue
            sub = hmask[:, hx0:hx1]
            rys = np.flatnonzero(sub.mean(axis=1) >= 0.35)
            if len(rys) < max(12, int(h * 0.7)):
                continue
            hy0, hy1 = int(rys[0]), int(rys[-1])
            score = (hx1 - hx0) * (hy1 - hy0)
            if best_pill is None or score > best_pill[0]:
                best_pill = (score, hx0, hy0, hx1, hy1)
        if best_pill is not None and words:
            _, hx0, hy0, hx1, hy1 = best_pill
            box_h = int(hy1 - hy0 + 1)
            w_in = white_strict[hy0:hy1 + 1, hx0:hx1]
            wy, wx = np.nonzero(w_in)
            if len(wy) >= 8:
                pad_y = float(((hy1 - hy0) - (wy.max() - wy.min())) / 2.0)
                pad_x = float(((hx1 - hx0 - 1) - (wx.max() - wx.min())) / 2.0)
            px0, px1 = X0 + hx0, X0 + hx1
            pcx = (px0 + px1) / 2.0
            if font_ref is not None:
                sp = font_ref.getlength(' ')
                wws = [max(4.0, font_ref.getlength(wd)) for wd in words]
                tot = sum(wws) + sp * max(0, len(words) - 1)
                ocr_cx = x + w / 2.0
                row_cx = (W / 2.0) if abs(ocr_cx - W / 2.0) <= 28.0 else ocr_cx
                cur_x = row_cx - tot / 2.0
                scale = 1.0
            else:
                row_left = float(x)
                row_span = max(1.0, float(w))
                sp = 1.0
                wws = [max(1.0, float(len(wd))) for wd in words]
                tot = sum(wws) + sp * max(0, len(words) - 1)
                scale = row_span / max(1.0, tot)
                cur_x = row_left
            best_i, best_ov = None, -1e9
            for wi, ww in enumerate(wws):
                wx0 = cur_x
                wx1 = cur_x + ww * scale
                cur_x = wx1 + sp * scale
                ov = min(wx1, px1) - max(wx0, px0)
                dist_c = abs((wx0 + wx1) / 2.0 - pcx)
                metric = ov - 0.35 * dist_c
                if metric > best_ov:
                    best_ov = metric
                    best_i = wi
            if best_i is not None:
                lit_idx = best_i

    fill = white | accent
    non_pill_fill = fill & ~cv2.dilate(hmask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    has_outline, dark_ratio, est_sw = measure_outline(crop, non_pill_fill if non_pill_fill.sum() >= 16 else fill)

    inner_fill = float(fill[by0:by1, bx0:bx1].mean())
    if raw_bright_bg > 0.52 and not has_outline and lit_idx is None:
        return {'valid': False}
    valid = bool((has_outline and inner_fill >= 0.022) or (lit_idx is not None and inner_fill >= 0.015) or (0.05 <= inner_fill <= 0.58))
    if not valid:
        return {'valid': False}

    use_mask = (white_strict | accent) if (white_strict | accent).sum() >= 12 else fill
    ys_w, xs_w = np.nonzero(use_mask)
    if not len(ys_w):
        return {'valid': False}
    w_top = int(Y0 + ys_w.min())
    w_bot = int(Y0 + ys_w.max())
    w_left = int(X0 + xs_w.min())
    w_right = int(X0 + xs_w.max())
    raw_fill_box = (((crop.min(axis=2) >= 210) & (spread <= 34)) | accent) & box_mask
    tight_box = raw_fill_box[ys_w.min():ys_w.max() + 1, xs_w.min():xs_w.max() + 1]
    ink_ratio = float(tight_box.mean()) if tight_box.size else 0.38
    mask_crop = use_mask[ys_w.min():ys_w.max() + 1, xs_w.min():xs_w.max() + 1].copy()

    # Detect per-word accent highlight indices when word_highlight_color is active
    lit_words: list[int] = []
    if word_highlight_color is not None and words and font_ref is not None:
        sp = font_ref.getlength(' ')
        wws = [max(4.0, font_ref.getlength(wd)) for wd in words]
        tot = sum(wws) + sp * max(0, len(words) - 1)
        ocr_cx = x + w / 2.0
        row_cx = (W / 2.0) if abs(ocr_cx - W / 2.0) <= 28.0 else ocr_cx
        cur_x = row_cx - tot / 2.0
        col_arr = np.array(word_highlight_color, np.int16)
        scores = []
        for ww in wws:
            wx0 = max(0, int(round(cur_x - X0 - 2)))
            wx1 = min(crop.shape[1], int(round(cur_x + ww - X0 + 2)))
            sub_c = crop[by0:by1, wx0:wx1]
            if sub_c.size == 0:
                scores.append(0.0)
            else:
                sp_s = sub_c.max(axis=2) - sub_c.min(axis=2)
                wh_s = (sub_c.min(axis=2) >= 175) & (sp_s <= 45)
                ac_s = (np.abs(sub_c - col_arr).max(axis=2) <= 62) & (sub_c.max(axis=2) >= 150) & (sp_s >= 55)
                scores.append(float(ac_s.sum()) / max(12, int((wh_s | ac_s).sum())))
            cur_x += ww + sp
        lit_words = [i for i, sc in enumerate(scores) if sc >= 0.32]
        if not lit_words and scores and max(scores) >= 0.22:
            lit_words = [int(np.argmax(scores))]

    return {
        'valid': True,
        'outlined': has_outline,
        'dark_ratio': dark_ratio,
        'stroke_width': est_sw,
        'lit_idx': lit_idx,
        'lit_words': lit_words,
        'box_h': box_h,
        'pad_x': pad_x,
        'pad_y': pad_y,
        'letter': int(w_bot - w_top + 1),
        'w_top': w_top,
        'w_bot': w_bot,
        'w_width': int(w_right - w_left + 1),
        'w_cx': (w_left + w_right) / 2.0,
        'w_cy': (w_top + w_bot) / 2.0,
        'ink_ratio': ink_ratio,
        'mask_crop': mask_crop,
    }


def frames_of(video: Path):
    cap = cv2.VideoCapture(str(video))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f[:, :, ::-1]
    cap.release()


def _source_clip_and_scan(run: Path, master: Path, seg: dict, fps: float):
    """Ensure untouched source clip & cached OCR scan exist for segment `seg`."""
    gid = seg['id']
    a, b = int(seg['in_frame']), int(seg['out_frame'])
    n_frames = max(1, b - a)
    work = run / 'captions' / 'src_scans'
    work.mkdir(parents=True, exist_ok=True)
    clip = run / 'clips' / f'{gid}.hq.mp4'
    if not clip.is_file() or abs(int(media.probe(str(clip)).get('frame_count') or 0) - n_frames) > 2:
        clip = work / f'{gid}.src.mp4'
        if not clip.is_file() or abs(int(media.probe(str(clip)).get('frame_count') or 0) - n_frames) > 2:
            subprocess.run([
                media.binary('ffmpeg'), '-v', 'error', '-y',
                '-ss', f'{a / fps:.6f}', '-i', str(master), '-frames:v', str(n_frames),
                '-an', '-c:v', 'libx264', '-crf', '10', '-pix_fmt', 'yuv420p', str(clip),
            ], check=True)
    scan_json = work / f'{gid}.ocr.json'
    if scan_json.is_file():
        scan = json.loads(scan_json.read_text(encoding='utf-8'))
        if abs(int(scan.get('frame_count') or 0) - n_frames) <= 2:
            return clip, scan
    scan = cc._scan(clip, work / f'{gid}.work')
    scan_json.write_text(json.dumps(scan, ensure_ascii=False), encoding='utf-8')
    return clip, scan


def _filter_caption_detections(scan: dict, spoken_set: set[str], film_band_y: float | None = None,
                               max_dy: float | None = None) -> dict[int, list[dict]]:
    """Filter OCR detections down to real subtitle lines strictly inside the subtitle band."""
    W, H = int(scan['width']), int(scan['height'])
    cands = []
    for d in scan.get('detections') or []:
        if d.get('confidence', 1.0) < 0.55:
            continue
        x, y, w, h = d['bbox']
        if h < max(14, int(H * 0.011)) or h > int(H * 0.075):
            continue
        cy = y + h / 2.0
        cx = x + w / 2.0
        if cy < H * 0.18 or cy > H * 0.93:
            continue
        if abs(cx - W / 2.0) > W * 0.36:
            continue
        txt = (d.get('text') or '').strip()
        if not txt:
            continue
        if _is_product_print_only(txt, spoken_set):
            continue
        if film_band_y is not None:
            dy_lim = max_dy if max_dy is not None else max(72.0, H * 0.080)
            if abs(cy - film_band_y) > dy_lim:
                continue
        else:
            if not _says_spoken(txt, spoken_set):
                continue
        cands.append(d)
    if not cands:
        return {}
    if film_band_y is None:
        med_y = float(np.median([d['bbox'][1] + d['bbox'][3] / 2.0 for d in cands]))
        cands = [d for d in cands if abs((d['bbox'][1] + d['bbox'][3] / 2.0) - med_y) <= max(72.0, H * 0.080)]
    per: dict[int, list[dict]] = {}
    for d in cands:
        per.setdefault(int(d['frame']), []).append(d)
    fkeys = sorted(per)
    for f0, f1 in zip(fkeys, fkeys[1:]):
        if 1 < f1 - f0 <= 3:
            for fm in range(f0 + 1, f1):
                per[fm] = per[f0 if fm - f0 <= f1 - fm else f1]
    return per


def _probe_film_style(seg_sources: list[tuple[dict, Path, dict, dict[int, list[dict]]]]):
    """Detect film-wide subtitle mode: (1) karaoke pill, (2) outlined + per-word accent color, or (3) plain outlined."""
    band_ys = []
    hi_colors = []
    outline_votes = []
    upper_votes = []
    accent_pixels = []
    accent_frame_hits = 0
    outlined_frame_count = 0
    W, H = 720, 1280
    for seg, clip, scan, per in seg_sources:
        W, H = int(scan['width']), int(scan['height'])
        if not per:
            continue
        fkeys = sorted(per)
        want = set(fkeys[::max(1, len(fkeys) // 10)])
        for k, frame in enumerate(frames_of(clip)):
            if k not in want:
                continue
            for r in rows_of(per[k]):
                bx = r['bbox']
                band_ys.append(bx[1] + bx[3] / 2.0)
                letters = re.findall(r'[A-Za-z]', r['text'])
                if len(letters) >= 4:
                    upper_votes.append(sum(c.isupper() for c in letters) / len(letters) >= 0.8)
                hc = box_colour(frame, bx)
                if hc is not None:
                    hi_colors.append(hc)
                x, y, w, h = [int(round(v)) for v in bx]
                X0, Y0 = max(0, x - 6), max(0, y - 6)
                X1, Y1 = min(W, x + w + 6), min(H, y + h + 6)
                crop = frame[Y0:Y1, X0:X1].astype(np.int16)
                if crop.size:
                    sp = crop.max(2) - crop.min(2)
                    wh = strokes((crop.min(2) >= 185) & (sp <= 38))
                    acc = strokes(accent_letter_mask(crop, None))
                    if acc.sum() >= 12:
                        acc_ol, _, _ = measure_outline(crop, acc)
                        if not acc_ol:
                            acc[:] = False
                    else:
                        acc[:] = False
                    ol, _, _ = measure_outline(crop, wh | acc)
                    outline_votes.append(ol)
                    if ol:
                        outlined_frame_count += 1
                        if acc.sum() >= 25:
                            accent_frame_hits += 1
                            pts = crop[acc]
                            if len(pts) > 200:
                                pts = pts[::max(1, len(pts) // 200)]
                            accent_pixels.append(pts)
    film_band_y = float(np.median(band_ys)) if band_ys else round(H * 0.70, 1)
    n_sampled = max(1, len(outline_votes))
    outline_ratio = sum(outline_votes) / n_sampled
    # A genuine karaoke-pill film shows bounded pills on >= 30% of sampled caption rows and is NOT predominantly plain outlined
    has_highlight_pill = len(hi_colors) >= max(4, int(n_sampled * 0.25)) and outline_ratio < 0.70
    hi_rgb = tuple(int(round(v)) for v in np.median(hi_colors, axis=0)) if has_highlight_pill else None
    film_outlined = (not has_highlight_pill) and len(outline_votes) >= 3 and (outline_ratio >= 0.45)
    word_highlight_color = None
    if film_outlined and accent_pixels and accent_frame_hits >= max(2, int(outlined_frame_count * 0.12)):
        all_acc = np.concatenate(accent_pixels, axis=0)
        word_highlight_color = tuple(int(round(v)) for v in np.median(all_acc, axis=0))
    all_upper = bool(upper_votes) and (sum(upper_votes) >= len(upper_votes) * 0.75)
    return {
        'W': W, 'H': H,
        'film_band_y': film_band_y,
        'outlined': film_outlined,
        'highlight': hi_rgb,
        'word_highlight_color': word_highlight_color,
        'uppercase': all_upper,
    }


def _pixel_iou(font_obj: ImageFont.FreeTypeFont, text: str, gt_mask: np.ndarray | None) -> float:
    """Exact pixel mask IoU between rendered `text` and measured source glyph mask `gt_mask` (from garlic-song-swap)."""
    if gt_mask is None or gt_mask.size == 0:
        return 0.0
    gh, gw = gt_mask.shape
    pad = 4
    canvas = Image.new('L', (gw + 2 * pad, gh + 2 * pad), 0)
    dr = ImageDraw.Draw(canvas)
    l, t, r, b = dr.textbbox((0, 0), text, font=font_obj, anchor='ls')
    tw, th = r - l, b - t
    if tw <= 0 or th <= 0:
        return 0.0
    tx = pad + (gw - tw) / 2.0 - l
    ty = pad + (gh - th) / 2.0 - t
    dr.text((tx, ty), text, font=font_obj, fill=255, anchor='ls')
    pred = np.asarray(canvas)[pad:pad + gh, pad:pad + gw] >= 128
    inter = int(np.logical_and(pred, gt_mask).sum())
    union = int(np.logical_or(pred, gt_mask).sum())
    return inter / max(1, union)


def _fit_style(samples: list[dict], probe: dict) -> dict:
    """Pixel-fit exact font family, size, stroke width, shadow, highlight pill/color, and 1-line/2-line anchors."""
    W, H = probe['W'], probe['H']
    outlined = probe['outlined']
    hi_rgb = probe['highlight']
    wh_col = probe.get('word_highlight_color')
    cands = OUTLINE_FONT_CANDIDATES if outlined else KARAOKE_FONT_CANDIDATES
    avail = [(fp, idx) for fp, idx in cands if Path(fp).is_file()]

    clean = [s for s in samples if s.get('w_width') and s.get('letter') and len(s['text']) >= 5]
    if not clean:
        clean = [s for s in samples if s.get('w_width') and s.get('letter')]
    by_txt: dict[str, list[dict]] = {}
    for s in clean:
        by_txt.setdefault(s['text'], []).append(s)
    agg = []
    for txt, grp in by_txt.items():
        med_w = float(np.median([g['w_width'] for g in grp]))
        med_h = float(np.median([g['letter'] for g in grp]))
        rep = min(
            (g for g in grp if g.get('mask_crop') is not None),
            key=lambda g: abs(g['w_width'] - med_w) + abs(g['letter'] - med_h),
            default=None,
        )
        agg.append({
            'text': txt,
            'w_width': med_w,
            'letter': med_h,
            'w_top': float(np.median([g['w_top'] for g in grp])),
            'w_bot': float(np.median([g['w_bot'] for g in grp])),
            'w_cx': float(np.median([g['w_cx'] for g in grp])),
            'w_cy': float(np.median([g['w_cy'] for g in grp])),
            'ink_ratio': float(np.median([g.get('ink_ratio', 0.35) for g in grp])),
            'n_rows': int(round(float(np.median([g.get('n_rows', 1) for g in grp])))),
            'row_idx': int(round(float(np.median([g.get('row_idx', 0) for g in grp])))),
            'mask_crop': rep['mask_crop'] if rep is not None else None,
        })

    dummy = ImageDraw.Draw(Image.new('L', (10, 10)))
    med_letter_h = float(np.median([g['letter'] for g in agg])) if agg else 26.0
    sz_lo = max(14, int(round(med_letter_h * 0.85)))
    sz_hi = min(84, int(round(med_letter_h * 1.65)))

    # Step 1: Fast width/height screening across all candidate fonts
    shortlist = []
    for rank, (fp, idx) in enumerate(avail):
        best_for_font = None
        for sz in range(sz_lo, sz_hi + 1):
            try:
                f = ImageFont.truetype(fp, sz, index=idx)
            except Exception:
                break
            w_errs, h_errs = [], []
            for g in agg[:30]:
                l, t, r, b = dummy.textbbox((0, 0), g['text'], font=f, anchor='ls')
                w_errs.append(abs((r - l) - g['w_width']) / max(40.0, g['w_width']))
                h_errs.append(abs((b - t) - g['letter']) / max(12.0, g['letter']))
            if not w_errs:
                continue
            geom_err = float(np.median(w_errs)) + 1.2 * float(np.median(h_errs))
            if best_for_font is None or geom_err < best_for_font[0]:
                best_for_font = (geom_err, rank, fp, idx, sz)
        if best_for_font is not None:
            shortlist.append(best_for_font)

    shortlist.sort(key=lambda x: x[0])
    # Step 2: Exact pixel-mask IoU refinement on top 6 fonts (from garlic-song-swap!)
    iou_samples = [g for g in agg if g.get('mask_crop') is not None][:10]
    best_fit = None
    for geom_err, rank, fp, idx, best_sz in shortlist[:6]:
        for sz in range(max(sz_lo, best_sz - 2), min(sz_hi, best_sz + 2) + 1):
            try:
                f = ImageFont.truetype(fp, sz, index=idx)
            except Exception:
                continue
            w_errs, h_errs, ious = [], [], []
            for g in agg[:25]:
                l, t, r, b = dummy.textbbox((0, 0), g['text'], font=f, anchor='ls')
                w_errs.append(abs((r - l) - g['w_width']) / max(40.0, g['w_width']))
                h_errs.append(abs((b - t) - g['letter']) / max(12.0, g['letter']))
            for g in iou_samples:
                ious.append(_pixel_iou(f, g['text'], g['mask_crop']))
            mean_iou = float(np.median(ious)) if ious else 0.0
            score = float(np.median(w_errs)) + 1.15 * float(np.median(h_errs)) + 0.9 * (1.0 - mean_iou) + rank * 0.004
            if best_fit is None or score < best_fit[0]:
                best_fit = (score, mean_iou, fp, idx, sz)

    if best_fit:
        _, best_iou, fp, idx, sz = best_fit
    else:
        fp, idx, sz, best_iou = (avail[0][0], avail[0][1], 24 if outlined else 40, 0.0) if avail else (None, 0, 32, 0.0)

    f = ImageFont.truetype(fp, sz, index=idx) if fp else load_font({'outlined': outlined}, sz)
    cap = dummy.textbbox((0, 0), 'H', font=f, anchor='ls')
    cap_h = float(cap[3] - cap[1])

    # Measure film-wide center X, 1-line baseline, and exact 2-line top/bottom baselines directly from source pixels!
    cxs = [g['w_cx'] for g in agg]
    med_cx = float(np.median(cxs)) if cxs else W / 2.0
    fixed_cx = round(W / 2.0, 1) if abs(med_cx - W / 2.0) <= 28.0 else round(med_cx, 1)

    single_cys = [s['w_cy'] for s in samples if s.get('n_rows') == 1 and s.get('w_cy')]
    two_pitches = [s['pair_pitch'] for s in samples if s.get('pair_pitch')]
    two_mids = [s['pair_mid_y'] for s in samples if s.get('pair_mid_y')]
    all_cys = single_cys + two_mids
    fixed_centre_y = round(float(np.median(all_cys)), 1) if all_cys else round(probe['film_band_y'], 1)
    line_pitch = round(float(np.median(two_pitches)), 1) if two_pitches else round(cap_h * 1.48, 1)

    base_ys_1 = []
    base_ys_2_row0 = []
    base_ys_2_row1 = []
    for s in clean:
        l, t, r, b = dummy.textbbox((0, 0), s['text'], font=f, anchor='ls')
        est_base = s['w_top'] - t - 0.5
        if s.get('n_rows') == 1:
            base_ys_1.append(est_base)
        elif s.get('n_rows') == 2:
            if s.get('row_idx') == 0:
                base_ys_2_row0.append(est_base)
            elif s.get('row_idx') == 1:
                base_ys_2_row1.append(est_base)
    fixed_base_y = round(float(np.median(base_ys_1)), 1) if base_ys_1 else round(fixed_centre_y + cap_h / 2.0, 1)
    two_line_bases = (
        [round(float(np.median(base_ys_2_row0)), 1), round(float(np.median(base_ys_2_row1)), 1)]
        if (len(base_ys_2_row0) >= 2 and len(base_ys_2_row1) >= 2)
        else None
    )

    # Measure actual outline stroke width from dark-shell measurements (garlic-song-swap)
    sw_samples = [int(s['stroke_width']) for s in clean if s.get('outlined') and s.get('stroke_width')]
    if outlined:
        sw = int(round(float(np.median(sw_samples)))) if sw_samples else max(2, int(round(sz * 0.083)))
        sw = max(1, min(6, sw))
    else:
        sw = 0

    box_hs = [s['box_h'] for s in samples if s.get('box_h')]
    pad_xs = [s['pad_x'] for s in samples if s.get('pad_x') is not None and 4 <= s['pad_x'] <= 22]
    pad_ys = [s['pad_y'] for s in samples if s.get('pad_y') is not None and 4 <= s['pad_y'] <= 22]
    box_h = round(float(np.median(box_hs)), 1) if box_hs else round(cap_h * 1.80, 1)
    pad_x = round(max(cap_h * 0.34, float(np.median(pad_xs))) if pad_xs else cap_h * 0.36, 1)
    pad_y = round(float(np.median(pad_ys)), 1) if pad_ys else round((box_h - cap_h) / 2.0, 1)
    radius = round(min(box_h * 0.20, max(5.0, box_h * 0.17)), 1)

    return {
        'schema': SCHEMA,
        'outlined': outlined,
        'uppercase': probe['uppercase'],
        'font_path': fp,
        'font_index': idx,
        'font_name': ' '.join(f.getname()) if hasattr(f, 'getname') else str(fp),
        'font_size': float(sz),
        'font_iou': round(best_iou, 4),
        'cap_height': round(cap_h, 1),
        'stroke_width': sw,
        'shadow_alpha': 90 if outlined else 185,
        'fixed_cx': fixed_cx,
        'fixed_centre_y': fixed_centre_y,
        'fixed_base_y': fixed_base_y,
        'two_line_bases': two_line_bases,
        'line_pitch': line_pitch,
        'highlight': list(hi_rgb) if hi_rgb else None,
        'word_highlight_color': list(wh_col) if wh_col else None,
        'box_height': box_h,
        'pad_x': pad_x,
        'pad_y': pad_y,
        'radius': radius,
    }


def _extract_segment_timeline(seg: dict, clip: Path, scan: dict, per: dict[int, list[dict]],
                              probe: dict, extra_brands: set[str], font_ref=None):
    """Extract frame-by-frame cleaned lines + active highlighted word index(es) for one segment."""
    vocab = _seg_vocab(seg, extra_brands)
    force_upper = probe['uppercase']
    outlined = probe['outlined']
    hi_rgb = probe['highlight']
    wh_col = probe.get('word_highlight_color')
    n_src = int(seg['out_frame']) - int(seg['in_frame'])
    W = int(scan['width'])

    timeline = []
    samples = []
    for k, frame in enumerate(frames_of(clip)):
        if k >= n_src:
            break
        frame_dets = per.get(k, [])
        if outlined and frame_dets:
            frame_dets = [d for d in frame_dets if _det_is_outlined_caption(frame, d['bbox'], word_highlight_color=wh_col)]
        raw_rows = rows_of(frame_dets)
        kept = []
        for r in raw_rows:
            txt = clean_line(r['text'], vocab, verified_caption=True, force_upper=force_upper)
            if not txt:
                continue
            words = txt.split()
            st = detect_row_state(frame, r['bbox'], words, hi_rgb, word_highlight_color=wh_col, font_ref=font_ref)
            if not st.get('valid'):
                continue
            if outlined and not st.get('outlined'):
                continue
            if outlined and abs(st['w_cx'] - W / 2.0) > 0.20 * W:
                continue
            if not outlined and st['lit_idx'] is None and not _says_spoken(txt, {_norm(w) for w in vocab if _norm(w)}):
                continue
            kept.append({
                'text': txt,
                'lit_idx': st['lit_idx'],
                'lit_words': st.get('lit_words') or [],
                'cx': st['w_cx'],
                'cy': st['w_cy'],
                'st': st,
            })
        kept.sort(key=lambda r: r['cy'])
        if len(kept) > 2:
            kept.sort(key=lambda r: abs(r['cy'] - probe['film_band_y']))
            kept = sorted(kept[:2], key=lambda r: r['cy'])
        n_rows = len(kept)
        pair_pitch = (kept[1]['cy'] - kept[0]['cy']) if n_rows == 2 and 18 <= (kept[1]['cy'] - kept[0]['cy']) <= 95 else None
        pair_mid_y = ((kept[0]['cy'] + kept[1]['cy']) / 2.0) if pair_pitch is not None else None
        for r_i, kr in enumerate(kept):
            st = kr['st']
            if st.get('letter'):
                samples.append({
                    'text': kr['text'],
                    'letter': st['letter'],
                    'w_top': st['w_top'],
                    'w_bot': st['w_bot'],
                    'w_width': st['w_width'],
                    'w_cx': st['w_cx'],
                    'w_cy': st['w_cy'],
                    'box_h': st['box_h'],
                    'pad_x': st['pad_x'],
                    'pad_y': st['pad_y'],
                    'outlined': st['outlined'],
                    'stroke_width': st['stroke_width'],
                    'ink_ratio': st.get('ink_ratio', 0.35),
                    'mask_crop': st.get('mask_crop'),
                    'n_rows': n_rows,
                    'row_idx': r_i,
                    'pair_pitch': pair_pitch,
                    'pair_mid_y': pair_mid_y,
                })
        timeline.append({
            'k': k,
            'lines': [{'text': kr['text'], 'lit_idx': kr['lit_idx'], 'lit_words': kr['lit_words'], 'cx': kr['cx'], 'cy': kr['cy']} for kr in kept],
        })
    return timeline, samples


def _stabilize_timeline(timeline: list[dict], outlined: bool = False) -> list[dict]:
    """Remove brief OCR flickers while preserving crisp frame-accurate caption and highlight transitions."""
    if not timeline:
        return timeline

    def text_key(lines):
        return tuple(ln['text'] for ln in lines)

    def norm_key(tk):
        return ' '.join(re.sub(r'[^a-z0-9%]', '', t.lower()) for t in tk)

    blocks = []
    for item in timeline:
        tk = text_key(item['lines'])
        if blocks and blocks[-1]['tk'] == tk:
            blocks[-1]['frames'].append(item)
        else:
            blocks.append({'tk': tk, 'frames': [item]})

    # Bridge empty OCR blips <= 4 frames between identical/similar blocks
    for i in range(1, len(blocks) - 1):
        p, e, n = blocks[i - 1], blocks[i], blocks[i + 1]
        if not e['tk'] and p['tk'] and n['tk'] and len(e['frames']) <= 4:
            if p['tk'] == n['tk'] or difflib.SequenceMatcher(None, norm_key(p['tk']), norm_key(n['tk'])).ratio() >= 0.82:
                tmpl = p['frames'][-1]['lines']
                for it in e['frames']:
                    it['lines'] = [dict(ln) for ln in tmpl]
                e['tk'] = p['tk']

    joined = []
    for b in blocks:
        if joined and joined[-1]['tk'] == b['tk']:
            joined[-1]['frames'].extend(b['frames'])
        else:
            joined.append(b)

    # Collapse short OCR text variants (<= FLICKER frames) adjacent to a dominant highly-similar block
    changed = True
    while changed:
        changed = False
        for i in range(len(joined)):
            if not joined[i]['tk']:
                continue
            cur = joined[i]
            if len(cur['frames']) > FLICKER:
                continue
            nk = norm_key(cur['tk'])
            best_nb = None
            for ni in (i - 1, i + 1):
                if 0 <= ni < len(joined) and joined[ni]['tk']:
                    nb = joined[ni]
                    if len(nb['frames']) < len(cur['frames']):
                        continue
                    nnk = norm_key(nb['tk'])
                    sim = difflib.SequenceMatcher(None, nk, nnk).ratio() if (nk and nnk) else 0.0
                    is_sub = bool(nk and nnk) and (nk in nnk or nnk in nk)
                    if sim >= 0.72 or (len(cur['frames']) <= 4 and is_sub):
                        if best_nb is None or len(nb['frames']) > len(best_nb['frames']):
                            best_nb = nb
            if best_nb is not None:
                target_lines = best_nb['frames'][0]['lines']
                for it in cur['frames']:
                    new_lines = []
                    for r_i, tln in enumerate(target_lines):
                        lit = None
                        lits = []
                        if r_i < len(it['lines']):
                            old_lit = it['lines'][r_i].get('lit_idx')
                            if old_lit is not None and old_lit < len(tln['text'].split()):
                                lit = old_lit
                            lits = [x for x in (it['lines'][r_i].get('lit_words') or []) if x < len(tln['text'].split())]
                        new_lines.append({**tln, 'lit_idx': lit, 'lit_words': lits})
                    it['lines'] = new_lines
                cur['tk'] = best_nb['tk']
                changed = True
                break
        if changed:
            rejoined = []
            for b in joined:
                if rejoined and rejoined[-1]['tk'] == b['tk']:
                    rejoined[-1]['frames'].extend(b['frames'])
                else:
                    rejoined.append(b)
            joined = rejoined

    # Smooth 1-frame highlight blips within stable text blocks
    for b in joined:
        if not b['tk']:
            continue
        frs = b['frames']
        for i in range(1, len(frs) - 1):
            p_lits = tuple(ln.get('lit_idx') for ln in frs[i - 1]['lines'])
            c_lits = tuple(ln.get('lit_idx') for ln in frs[i]['lines'])
            n_lits = tuple(ln.get('lit_idx') for ln in frs[i + 1]['lines'])
            if p_lits == n_lits and c_lits != p_lits:
                for ln, pl in zip(frs[i]['lines'], p_lits):
                    ln['lit_idx'] = pl
            p_wl = tuple(tuple(ln.get('lit_words') or []) for ln in frs[i - 1]['lines'])
            c_wl = tuple(tuple(ln.get('lit_words') or []) for ln in frs[i]['lines'])
            n_wl = tuple(tuple(ln.get('lit_words') or []) for ln in frs[i + 1]['lines'])
            if p_wl == n_wl and c_wl != p_wl:
                for ln, pwl in zip(frs[i]['lines'], p_wl):
                    ln['lit_words'] = list(pwl)
        for it in frs:
            lit_rows = [ri for ri, ln in enumerate(it['lines']) if ln.get('lit_idx') is not None]
            if len(lit_rows) > 1:
                for ri in lit_rows[:-1]:
                    it['lines'][ri]['lit_idx'] = None

    return timeline


def draw_lines(img: Image.Image, lines: list[dict], style: dict, mapping: dict[str, str]) -> Image.Image:
    """Render pixel-accurate captions matching the source film's exact font, size, outline, shadow, highlight & position."""
    if not lines:
        return img
    f = load_font(style)
    sw = int(style.get('stroke_width', 2))
    sh_alpha = int(style.get('shadow_alpha', 90))
    fixed_cx = float(style.get('fixed_cx', img.size[0] / 2.0))
    fixed_cy = float(style.get('fixed_centre_y', img.size[1] * 0.70))
    fixed_base = float(style.get('fixed_base_y', fixed_cy + style.get('cap_height', 24) / 2.0))
    two_bases = style.get('two_line_bases')
    pitch = float(style.get('line_pitch', style.get('font_size', 32) * 1.35))
    wh_col = tuple(int(c) for c in style['word_highlight_color']) if style.get('word_highlight_color') else None
    all_caps = bool(style.get('uppercase'))
    cap = f.getbbox('H', anchor='ls')
    cap_h = float(cap[3] - cap[1])
    half_cap = cap_h / 2.0

    rendered = []
    n_lines = len(lines)
    for idx, ln in enumerate(lines):
        txt, lit_idx, lit_words = remap_with_lit(ln['text'], ln.get('lit_idx'), mapping, ln.get('lit_words'))
        txt = txt.upper().strip() if all_caps else txt.strip()
        if not txt:
            continue
        words = txt.split()
        if lit_idx is not None and (lit_idx < 0 or lit_idx >= len(words)):
            lit_idx = None
        lit_set = {w_i for w_i in lit_words if 0 <= w_i < len(words)}
        if style.get('outlined'):
            if n_lines == 1:
                base = fixed_base
            elif n_lines == 2 and two_bases and len(two_bases) == 2:
                base = float(two_bases[idx])
            else:
                base = fixed_base + (idx - (n_lines - 1) / 2.0) * pitch
        else:
            row_cy = fixed_cy if n_lines == 1 else (fixed_cy + (idx - (n_lines - 1) / 2.0) * pitch)
            base = row_cy + half_cap
        rendered.append((words, lit_idx, lit_set, fixed_cx, base))

    if not rendered:
        return img

    space_w = f.getlength(' ')
    plan = []
    for words, lit_idx, lit_set, cx, base in rendered:
        widths = [f.getlength(w) for w in words]
        total_w = sum(widths) + space_w * max(0, len(words) - 1)
        x = cx - total_w / 2.0
        xs = []
        for ww in widths:
            xs.append(x)
            x += ww + space_w
        plan.append((words, widths, xs, base, lit_idx, lit_set))

    # 1. Soft drop shadow behind text
    if sh_alpha > 0:
        shadow = Image.new('L', img.size, 0)
        sd = ImageDraw.Draw(shadow)
        sh_sw = max(1, sw) if style.get('outlined') else 2
        for words, widths, xs, base, lit_idx, lit_set in plan:
            for wd, x0 in zip(words, xs):
                sd.text((x0, base + 2), wd, font=f, fill=sh_alpha, anchor='ls',
                        stroke_width=sh_sw, stroke_fill=sh_alpha)
        blur_r = (1.5 if sw >= 3 else 1.2) if style.get('outlined') else 2.0
        img.paste(Image.new('RGB', img.size, (0, 0, 0)), (0, 0), shadow.filter(ImageFilter.GaussianBlur(blur_r)))

    draw = ImageDraw.Draw(img)

    # 2. Highlight rounded pill behind active spoken word (karaoke pill style)
    hi = style.get('highlight')
    if hi and not style.get('outlined'):
        hi_rgb = tuple(int(c) for c in hi)
        bh = float(style.get('box_height', cap_h * 1.75))
        px = float(style.get('pad_x', cap_h * 0.34))
        rad = max(3, int(round(float(style.get('radius', bh * 0.18)))))
        for words, widths, xs, base, lit_idx, _ in plan:
            if lit_idx is not None and 0 <= lit_idx < len(words):
                l, t, r, b = f.getbbox(words[lit_idx], anchor='ls')
                wx0 = xs[lit_idx] + l
                wx1 = xs[lit_idx] + r
                top = base - half_cap - bh / 2.0
                draw.rounded_rectangle(
                    [wx0 - px, top, wx1 + px, top + bh],
                    radius=rad,
                    fill=hi_rgb,
                )

    # 3. Crisp text (white or per-word accent color + black outer stroke when outlined)
    for words, widths, xs, base, lit_idx, lit_set in plan:
        for wi, (wd, x0) in enumerate(zip(words, xs)):
            fill_rgb = wh_col if (wh_col and wi in lit_set) else (255, 255, 255)
            if sw > 0:
                draw.text((x0, base), wd, font=f, fill=fill_rgb, anchor='ls',
                          stroke_width=sw, stroke_fill=(0, 0, 0))
            else:
                draw.text((x0, base), wd, font=f, fill=fill_rgb, anchor='ls')
    return img


def render_clip(base_video: Path, out_video: Path, timeline: list[dict], src_fps: float,
                clip_in: float, clip_out: float, style: dict, mapping: dict[str, str],
                src_clip: Path | None = None, preview_pair_out: Path | None = None) -> dict:
    """Burn exact source-timeline captions onto `base_video` into `out_video` (lossless audio copy)."""
    info = media.probe(str(base_video))
    W, H = int(info['video']['width']), int(info['video']['height'])
    cand_fps_str = str(info['fps'])
    cand_fps = float(Fraction(cand_fps_str))
    n_src = len(timeline)

    has_any = any(bool(t['lines']) for t in timeline)
    if not has_any:
        return {'frames': 0, 'frames_captioned': 0, 'events': [], 'method': 'none (source shot has no captions)'}

    dec = subprocess.Popen(
        [media.binary('ffmpeg'), '-v', 'error', '-i', str(base_video), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
        stdout=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        [media.binary('ffmpeg'), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
         '-s', f'{W}x{H}', '-r', cand_fps_str, '-i', '-',
         '-i', str(base_video), '-map', '0:v:0', '-map', '1:a:0?',
         '-c:v', 'libx264', '-preset', 'medium', '-crf', '12', '-pix_fmt', 'yuv420p',
         '-c:a', 'copy', '-movflags', '+faststart', str(out_video)],
        stdin=subprocess.PIPE,
    )
    frame_bytes = W * H * 3
    f_idx = 0
    captioned = 0
    best_preview = None
    while True:
        buf = dec.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        t_s = f_idx / cand_fps
        k = int(round(t_s * src_fps))
        lines = timeline[k]['lines'] if (0 <= k < n_src) else []
        if lines:
            arr = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
            img = draw_lines(Image.fromarray(arr), lines, style, mapping)
            arr_out = np.asarray(img)
            enc.stdin.write(arr_out.tobytes())
            captioned += 1
            has_hi = any(ln.get('lit_idx') is not None or bool(ln.get('lit_words')) for ln in lines)
            has_rw = any(remap_with_lit(ln['text'], ln.get('lit_idx'), mapping)[0] != ln['text'] for ln in lines)
            prio = (3 if has_rw else 0) + (2 if len(lines) == 2 else 0) + (1 if has_hi else 0)
            if preview_pair_out is not None and (best_preview is None or prio > best_preview[0] or (prio == best_preview[0] and k < n_src * 0.65 and best_preview[1] < k)):
                best_preview = (prio, k, arr_out.copy())
        else:
            enc.stdin.write(buf)
        f_idx += 1
    enc.stdin.close()
    enc.wait()
    dec.wait()
    if enc.returncode or dec.returncode:
        raise RuntimeError(f'caption_render encode failed on {base_video.name}')

    if preview_pair_out is not None and best_preview is not None and src_clip is not None and src_clip.is_file():
        _, pk, rendered_rgb = best_preview
        cap = cv2.VideoCapture(str(src_clip))
        cap.set(cv2.CAP_PROP_POS_FRAMES, pk)
        ok, src_bgr = cap.read()
        cap.release()
        if ok:
            src_rgb = src_bgr[:, :, ::-1]
            if src_rgb.shape[:2] != rendered_rgb.shape[:2]:
                src_rgb = cv2.resize(src_rgb, (W, H))
            cy_ref = float(style.get('fixed_centre_y', H * 0.70))
            y0, y1 = max(0, int(cy_ref - H * 0.16)), min(H, int(cy_ref + H * 0.16))
            pair = np.hstack([src_rgb[y0:y1], rendered_rgb[y0:y1]])
            preview_pair_out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pair).save(preview_pair_out, quality=92)

    ev_summary = []
    last_txt = None
    for t in timeline:
        if not t['lines']:
            last_txt = None
            continue
        joined = ' / '.join(remap_with_lit(ln['text'], ln.get('lit_idx'), mapping)[0] for ln in t['lines'])
        if joined != last_txt:
            ev_summary.append({'t': round(t['k'] / src_fps, 2), 'text': joined})
            last_txt = joined

    return {
        'frames': f_idx,
        'frames_captioned': captioned,
        'events': ev_summary,
        'method': 'pixel-matched source timeline (caption_render)',
    }


def apply_run(run: Path, state: dict, plan: dict, sel: dict, only_segments: set[str] | None = None,
              remeasure: bool = False) -> tuple[dict, dict]:
    """Calibrate film-wide caption style and burn pixel-accurate rewritten captions onto selected generated clips."""
    fps = float(Fraction(str(plan.get('fps') or 30)))
    master = Path(state['stages']['prepare']['working_master']['path'])
    if (state.get('stages') or {}).get('watermark', {}).get('working_master'):
        master = Path(state['stages']['watermark']['working_master']['path'])
    brands = {b.strip() for b in ((comp.active(run) or {}).get('brand_names') or []) if b.strip()}
    target_segs = [g for g in plan['segments'] if (sel.get(g['id']) or {}).get('picture') != 'source' and (sel.get(g['id']) or {}).get('job')]
    if not target_segs:
        return {}, {}

    # Pass 1: Collect untouched source clips, OCR scans, and initial subtitle-band detections
    band_cfg = None
    band_file = run / 'plan' / 'subtitle_band.json'
    if band_file.is_file():
        try:
            b_obj = json.loads(band_file.read_text(encoding='utf-8'))
            if 'y_min_frac' in b_obj and 'y_max_frac' in b_obj:
                band_cfg = (float(b_obj['y_min_frac']), float(b_obj['y_max_frac']))
        except Exception:
            band_cfg = None

    seg_sources = []
    for seg in target_segs:
        clip, scan = _source_clip_and_scan(run, master, seg, fps)
        spoken_set = {_norm(w) for w in _seg_vocab(seg, brands) if _norm(w)}
        if band_cfg is not None:
            sh = int(scan['height'])
            b_cy = 0.5 * (band_cfg[0] + band_cfg[1]) * sh
            b_dy = max(48.0, 0.5 * (band_cfg[1] - band_cfg[0]) * sh)
            per_init = _filter_caption_detections(scan, spoken_set, film_band_y=b_cy, max_dy=b_dy)
        else:
            per_init = _filter_caption_detections(scan, spoken_set)
        seg_sources.append((seg, clip, scan, per_init))

    if band_cfg is not None and not any(per_init for _, _, _, per_init in seg_sources):
        seg_sources = [
            (seg, clip, scan, _filter_caption_detections(scan, {_norm(w) for w in _seg_vocab(seg, brands) if _norm(w)}))
            for seg, clip, scan, _ in seg_sources
        ]

    probe = _probe_film_style(seg_sources)

    # Pass 2: Re-filter with film-wide locked subtitle band (rescues ASR-missed / bright-background lines)
    timelines = {}
    all_samples = []
    for seg, clip, scan, _ in seg_sources:
        spoken_set = {_norm(w) for w in _seg_vocab(seg, brands) if _norm(w)}
        per = _filter_caption_detections(scan, spoken_set, film_band_y=probe['film_band_y'])
        tl, samples = _extract_segment_timeline(seg, clip, scan, per, probe, brands)
        timelines[seg['id']] = (clip, tl)
        all_samples.extend(samples)

    style_path = run / 'captions' / 'style_v2.json'
    style_path.parent.mkdir(parents=True, exist_ok=True)
    if remeasure or not style_path.is_file() or all_samples:
        style = _fit_style(all_samples, probe)
        style_path.write_text(json.dumps(style, ensure_ascii=False, indent=2), encoding='utf-8')
    else:
        style = json.loads(style_path.read_text(encoding='utf-8'))

    # Pass 3: Re-run highlight word alignment with exact fitted font, then stabilize timeline
    fitted_font = load_font(style)
    for seg, clip, scan, _ in seg_sources:
        if only_segments and seg['id'] not in only_segments:
            continue
        spoken_set = {_norm(w) for w in _seg_vocab(seg, brands) if _norm(w)}
        per = _filter_caption_detections(scan, spoken_set, film_band_y=probe['film_band_y'])
        tl, _ = _extract_segment_timeline(seg, clip, scan, per, probe, brands, font_ref=fitted_font)
        timelines[seg['id']] = (clip, _stabilize_timeline(tl, outlined=style['outlined']))

    # Pass 4: Render onto each selected generated clip + build side-by-side preview sheet
    report = {}
    preview_tiles = []
    for seg in target_segs:
        gid = seg['id']
        if only_segments and gid not in only_segments:
            continue
        s = sel[gid]
        base = Path((s.get('media_uncaptioned') or s['media'])['path'])
        clip, tl = timelines[gid]
        mapping = _seg_mapping(seg, brands, target_brand='NutriSecret')
        final = base.with_name(base.stem + '.captioned.mp4')
        part = final.with_name(final.stem + '.part.mp4')
        pair_img = run / 'captions' / 'pairs' / f'{gid}.jpg'
        rec = render_clip(
            base, part, tl, fps, float(s.get('clip_in') or 0.0), float(s.get('clip_out') or seg['duration_s']),
            style, mapping, src_clip=clip, preview_pair_out=pair_img,
        )
        if rec['frames_captioned'] == 0:
            part.unlink(missing_ok=True)
            s.pop('captions', None)
            s['media'] = s.get('media_uncaptioned') or s['media']
            s.pop('media_uncaptioned', None)
            report[gid] = {'method': rec['method'], 'frames_captioned': 0}
            continue
        oscompat.replace(part, final)
        s['media_uncaptioned'] = {'path': str(base.resolve()), 'sha256': media.file_sha256(str(base))}
        s['media'] = {'path': str(final.resolve()), 'sha256': media.file_sha256(str(final))}
        s['captions'] = {'style': str(style_path), **rec}
        report[gid] = {
            'method': rec['method'],
            'frames_captioned': rec['frames_captioned'],
            'events': [e['text'] for e in rec['events'][:12]],
        }
        if pair_img.is_file():
            preview_tiles.append((gid, pair_img))

    if preview_tiles:
        imgs = []
        for gid, p in preview_tiles:
            im = Image.open(p).convert('RGB')
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 240, 34], fill=(0, 0, 0))
            d.text((8, 6), f'{gid}  ORIG (L) | NEW (R)', fill=(255, 230, 80))
            imgs.append(im)
        W0, H0 = imgs[0].size
        cols = 2
        rows_n = (len(imgs) + cols - 1) // cols
        sheet = Image.new('RGB', (W0 * cols, H0 * rows_n), (18, 18, 18))
        for i, im in enumerate(imgs):
            if im.size != (W0, H0):
                im = im.resize((W0, H0))
            sheet.paste(im, ((i % cols) * W0, (i // cols) * H0))
        sheet.save(run / 'captions' / 'preview_compare.jpg', quality=92)

    return style, report
