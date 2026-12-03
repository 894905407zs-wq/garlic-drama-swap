#!/usr/bin/env python3
"""Caption OCR, strict subtitle-band localization, and leftover-overlay checks.

Hard rule (user 2026-12-03):
  Subtitle cleaning MUST locate the exact subtitle region FIRST and ONLY touch pixels
  inside verified subtitle boxes within that region. Non-subtitle scene text (e.g.
  'WALT' written on a cooler, '18'/'START' on a blood pressure monitor, 'HANSEN FREIGHT
  LINES' on a t-shirt, packaging text, signs) MUST NEVER be erased.
"""
from __future__ import annotations
import oscompat  # noqa: E402,F401  (first import: UTF-8 mode on Windows, see oscompat.py)
import argparse, difflib, json, os, re, subprocess, sys
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import media_pipeline as _media  # noqa: E402
FFMPEG = _media.binary('ffmpeg'); FFPROBE = _media.binary('ffprobe')   # the one tool lookup: media_pipeline.binary
PAD_X, PAD_Y, HOLD = 10, 8, 6


def probe(path):
    out = subprocess.run([FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,r_frame_rate',
                          '-of', 'json', str(path)], check=True, capture_output=True, text=True).stdout
    s = json.loads(out)['streams'][0]
    return int(s['width']), int(s['height']), s['r_frame_rate']


def scanner(work):
    """The OCR command for this machine as a list (run it as [*argv(scanner(work)), CLIP, OUT_JSON]): the compiled
    macOS Vision scanner on a Mac, vision_scan.py (RapidOCR) on Windows and Linux. See vision_scan.py."""
    import vision_scan
    return vision_scan.text_cmd(work)


def argv(cmd):
    import vision_scan
    return vision_scan.argv(cmd)


def vision_fingerprint(cmd):
    import vision_scan
    return vision_scan.fingerprint(cmd)


def is_caption(box, width, height, band=None):
    """Captions: horizontal, centred, caption-sized, and (when `band` is given) STRICTLY inside the film's
    localized subtitle vertical/horizontal band. Non-subtitle props outside the band are never touched."""
    x, y, w, h = box
    if w <= 0 or h <= 0 or w < h * 1.1:
        return False          # vertical text (e.g. rotated watermark)
    cx, cy = (x + w / 2) / width, (y + h / 2) / height
    h_frac = h / height
    if band:
        if not band['y_min_frac'] <= cy <= band['y_max_frac']:
            return False
        if not band.get('x_min_frac', 0.14) <= cx <= band.get('x_max_frac', 0.86):
            return False
        if not band.get('h_min_frac', 0.010) <= h_frac <= band.get('h_max_frac', 0.085):
            return False
        return w <= 0.95 * width
    if not 0.2 <= cx <= 0.8:
        return False                      # captions are centred
    if not 0.3 <= cy <= 0.93:
        return False                     # not the top band
    if not 0.012 * height <= h <= 0.09 * height:
        return False  # caption line height
    return w <= 0.95 * width


def has_subtitle_ink(frame, box):
    """Pixel-level verification that `box` in BGR `frame` actually looks like burned-in subtitle lettering
    (bright white or vivid saturated glyph strokes with dark outline OR vivid colored highlight backplate).
    Rejects dark scene text printed on bright props (e.g. black marker 'WALT' on beige cooler, dark LCD '18'
    on gray BP monitor, printed pouch text, faded shirt logos)."""
    H, W = frame.shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    if w < 4 or h < 6:
        return False
    X0, Y0 = max(0, x - 8), max(0, y - 8)
    X1, Y1 = min(W, x + w + 8), min(H, y + h + 8)
    crop = frame[Y0:Y1, X0:X1]
    if crop.size == 0:
        return False
    c16 = crop.astype(np.int16)
    max_c = c16.max(axis=2)
    min_c = c16.min(axis=2)
    spread = max_c - min_c

    bx0, by0 = max(0, x - X0 - 2), max(0, y - Y0 - 2)
    bx1, by1 = min(crop.shape[1], x - X0 + w + 2), min(crop.shape[0], y - Y0 + h + 2)
    box_mask = np.zeros(crop.shape[:2], bool)
    box_mask[by0:by1, bx0:bx1] = True

    # 1. White subtitle strokes (remove large solid bright areas wider than a glyph stroke)
    white_raw = (min_c >= 180) & (spread <= 42)
    solid = cv2.morphologyEx(white_raw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    white = white_raw & ~cv2.dilate(solid, np.ones((3, 3), np.uint8)).astype(bool) & box_mask

    # 2. Bright saturated colored subtitle strokes (e.g. yellow/cyan karaoke active word)
    acc_raw = (max_c >= 180) & (spread >= 80) & (min_c <= 155)
    acc_solid = cv2.morphologyEx(acc_raw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    accent = acc_raw & ~cv2.dilate(acc_solid, np.ones((3, 3), np.uint8)).astype(bool) & box_mask

    fill = white | accent
    inner_area = max(1, (by1 - by0) * (bx1 - bx0))
    fill_frac = float(fill.sum()) / inner_area

    # Check crisp dark outline around bright letter strokes
    has_outline = False
    if fill.sum() >= 12:
        m = fill.astype(np.uint8)
        outer = cv2.dilate(m, np.ones((5, 5), np.uint8)).astype(bool)
        inner = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(bool)
        ring = outer & ~fill
        tight = inner & ~fill
        if ring.sum() >= 12:
            dark_ratio = float((max_c[ring] <= 80).mean())
            tight_dark = float((max_c[tight] <= 95).mean()) if tight.any() else dark_ratio
            has_outline = (dark_ratio >= 0.34 or tight_dark >= 0.44)

    if has_outline and fill_frac >= 0.02:
        return True

    # 3. Vivid colored highlight pill behind white letters (e.g. blue/green/yellow rounded box)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    strong_pill = (hsv[..., 1] >= 120) & (hsv[..., 2] >= 80) & box_mask
    if strong_pill.mean() >= 0.12 and white.sum() >= 12:
        return True

    # 4. Crisp white subtitles with drop shadow (no full outline, dark background or visible shadow below)
    if white.sum() >= 18 and 0.04 <= fill_frac <= 0.55:
        # Reject dark text printed on bright cream/white surfaces (high solid white background share)
        bright_bg = float(((min_c[by0:by1, bx0:bx1] >= 185) & (spread[by0:by1, bx0:bx1] <= 40)).mean())
        if bright_bg <= 0.48:
            # Check drop shadow just below-right of white strokes
            shifted = np.zeros_like(white)
            if white.shape[0] > 2 and white.shape[1] > 2:
                shifted[2:, 1:-1] = white[:-2, 1:-1]
            shadow_ring = shifted & ~white
            if shadow_ring.sum() >= 10 and float((max_c[shadow_ring] <= 95).mean()) >= 0.35:
                return True

    return False


def _sample_frames_bgr(clip_path, frame_indices):
    """Read specific frame indices from a video file -> {frame_idx: bgr_frame}."""
    want = sorted({int(f) for f in frame_indices if f >= 0})
    if not want:
        return {}
    cap = cv2.VideoCapture(str(clip_path))
    out = {}
    for fno in want:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
        ok, fr = cap.read()
        if ok:
            out[fno] = fr
    cap.release()
    return out


def locate_subtitle_band(items):
    """Locate the film's exact subtitle vertical/horizontal region from verified spoken + pixel-checked captions.

    `items`: list of (scan_dict, spoken_lines_or_None, clip_path_or_None).
    Returns dict with y_min_frac, y_max_frac, median_cy_frac, median_h_frac, x_min_frac, x_max_frac,
    h_min_frac, h_max_frac, sample_count, sample_texts — or None if no reliable subtitles are found.
    """
    verified = []
    for scan, spoken, clip_path in items:
        W, H = int(scan.get('width') or 0), int(scan.get('height') or 0)
        if W <= 0 or H <= 0:
            continue
        words = spoken_words(spoken) if spoken else None
        # Gather candidate detections that match spoken dialogue (or high-confidence centered lines)
        cands = []
        for d in scan.get('detections') or []:
            if d.get('confidence', 1.0) < 0.65:
                continue
            x, y, w, h = d['bbox']
            if w <= 0 or h <= 0 or w < h * 1.1:
                continue
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            if not (0.20 <= cx <= 0.80 and 0.18 <= cy <= 0.93 and 0.012 * H <= h <= 0.075 * H):
                continue
            txt = (d.get('text') or '').strip()
            if not txt:
                continue
            if words is not None and not spoken_caption(txt, words):
                continue
            cands.append(d)
        if not cands:
            continue
        # Pixel-verify a representative sample (up to 40 frames per clip) when clip_path is available
        frames_map = {}
        if clip_path and Path(clip_path).is_file():
            unique_f = sorted({int(d['frame']) for d in cands})
            step = max(1, len(unique_f) // 40)
            frames_map = _sample_frames_bgr(clip_path, unique_f[::step])
        for d in cands:
            f = int(d['frame'])
            if frames_map and f in frames_map:
                if not has_subtitle_ink(frames_map[f], d['bbox']):
                    continue
            elif frames_map:
                # Only count frames we actually pixel-verified if clip was readable
                continue
            x, y, w, h = d['bbox']
            verified.append({
                'cy': (y + h / 2) / H,
                'top': y / H,
                'bot': (y + h) / H,
                'cx': (x + w / 2) / W,
                'h': h / H,
                'text': d['text'],
            })
    if len(verified) < 3:
        return None

    cys = [v['cy'] for v in verified]
    med_cy = float(np.median(cys))
    # Keep the dominant vertical cluster around med_cy (rejects occasional off-band coincidences)
    cluster = [v for v in verified if abs(v['cy'] - med_cy) <= 0.10]
    if len(cluster) < 3:
        cluster = verified
    med_cy = float(np.median([v['cy'] for v in cluster]))
    med_h = float(np.median([v['h'] for v in cluster]))
    obs_top = float(np.percentile([v['top'] for v in cluster], 2))
    obs_bot = float(np.percentile([v['bot'] for v in cluster], 98))

    # Tight vertical band: covers 1-line and 2-line captions cleanly, strictly excludes props above/below
    pad_y = max(0.015, 0.55 * med_h)
    y_min = max(0.0, min(obs_top, med_cy - 1.55 * med_h) - pad_y)
    y_max = min(1.0, max(obs_bot, med_cy + 1.55 * med_h) + pad_y)
    # Hard sanity cap: subtitle band never swallows half the screen
    max_half = max(0.065, min(0.105, 2.8 * med_h))
    y_min = max(y_min, med_cy - max_half)
    y_max = min(y_max, med_cy + max_half)

    return {
        'y_min_frac': round(float(y_min), 4),
        'y_max_frac': round(float(y_max), 4),
        'median_cy_frac': round(float(med_cy), 4),
        'median_h_frac': round(float(med_h), 4),
        'x_min_frac': 0.14,
        'x_max_frac': 0.86,
        'h_min_frac': round(max(0.010, 0.50 * med_h), 4),
        'h_max_frac': round(min(0.085, 1.95 * med_h), 4),
        'sample_count': len(cluster),
        'sample_texts': sorted({v['text'] for v in cluster})[:20],
    }


def caption_boxes(scan, band=None):
    width, height, n = scan['width'], scan['height'], scan['frame_count']
    per_frame = {}
    for d in scan['detections']:
        if is_caption(d['bbox'], width, height, band=band):
            per_frame.setdefault(d['frame'], []).append(d['bbox'])
    held = {}
    for f, boxes in per_frame.items():
        for g in range(max(0, f - HOLD), min(n, f + HOLD + 1)):
            held.setdefault(g, []).extend(boxes)
    return held, per_frame


def _tokens(text):
    return {w for w in re.findall(r"[a-z']{3,}", text.lower())}


def spoken_caption(text, words):
    """Does this text box repeat what is said? Two shared words, or a one-word box that is itself a spoken word of four
    letters or more. One short shared word is not enough: garbled microtext on packaging must never count as a caption."""
    toks = _tokens(text)
    shared = {t for t in toks if t in words or any(len(w) >= 5 and w in t for w in words)}
    return len(shared) >= 2 or (len(shared) == 1 and len(toks) == 1 and len(next(iter(shared))) >= 4)


def spoken_words(spoken):
    return _tokens(' '.join(spoken)) - PRODUCT_WORDS


def caption_frames(video, work, spoken=None, band=None):
    """Leftover-caption check for a generated candidate: (frames with a caption, total frames, sample texts).
    With `spoken` (the segment's transcript), a text box counts only if it shares a word with what is said, so the
    pouch print ("NutriSecret", "GARLIC", "2,150 mg") on a close-up is not mistaken for a caption."""
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    scan_path = work/(Path(video).stem + '.text.json')
    subprocess.run([*argv(scanner(work)), str(Path(video).resolve()), str(scan_path)], check=True, capture_output=True)
    scan = json.loads(scan_path.read_text())
    words = spoken_words(spoken) if spoken else None
    hits = [d for d in scan['detections'] if is_caption(d['bbox'], scan['width'], scan['height'], band=band)
            and (words is None or spoken_caption(d['text'], words))]
    frames = {d['frame'] for d in hits}
    return len(frames), scan['frame_count'], sorted({d['text'] for d in hits})[:10]


# Words printed on the NutriSecret Aged Odorless Garlic pouch or promo stickers: never evidence of a leftover caption.
PRODUCT_WORDS = {
    'nutrisecret', 'nutri', 'secret', 'aged', 'odorless', 'garlic', 'coq10', 'ubiquinol',
    'olive', 'leaf', 'black', 'seed', 'oil', 'botanical', 'nutrient', 'formula',
    'serving', 'softgel', 'softgels', 'dietary', 'supplement', 'heart', 'health', 'circulatory',
    'cardiovascular', 'cholesterol', 'support', 'antioxidant', 'immune', 'allicin', 'oleuropein',
    'thymoquinone', 'vitamin', 'menaquinone', 'resilia', 'swallow', 'standardized', 'cysteine',
    'supply', 'link', 'below', 'order', 'guarantee',
}


def _scan(video, work):
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    scan_path = work/(Path(video).stem + '.text.json')
    if not scan_path.is_file() or scan_path.stat().st_mtime < Path(video).stat().st_mtime:
        subprocess.run([*argv(scanner(work)), str(Path(video).resolve()), str(scan_path)], check=True, capture_output=True)
    return json.loads(scan_path.read_text())


def leftover_overlay_frames(video, source_clip, work, pattern=None):
    """Text that was on the SOURCE reference (watermark, title cards like MONDAY / WEEK 1, the competitor label) and is
    still on the candidate, anywhere in the frame.
    `pattern`: the competitor's fuzzy watermark pattern on upper-cased letters (competitor.fuzzy_pattern); default Resilia.
    Returns (frames with a leftover, total frames, sample texts)."""
    src = _scan(source_clip, work); cand = _scan(video, work)
    src_words = {w for d in src['detections'] for w in re.findall(r"[a-z]{4,}", d['text'].lower())} - PRODUCT_WORDS
    competitor = re.compile(pattern or r'RESIL|ESILI|SILIA')
    hits = [d for d in cand['detections'] if competitor.search(''.join(c for c in d['text'].upper() if c.isalpha()))
            or (set(re.findall(r"[a-z]{4,}", d['text'].lower())) - PRODUCT_WORDS) & src_words]
    return len({d['frame'] for d in hits}), cand['frame_count'], sorted({d['text'] for d in hits})[:10]


def clean(clip, out, work=None, short_edge=480, keep_audio=False, pixels=None, spoken=None, subtitle_band=None):
    """OCR `clip` for caption boxes strictly inside the localized subtitle band and inpaint them."""
    clip, out = Path(clip).resolve(), Path(out).resolve()
    work = Path(work or out.parent/'caption_work').resolve(); work.mkdir(parents=True, exist_ok=True)
    scan_path = work/(clip.stem + '.text.json')
    subprocess.run([*argv(scanner(work)), str(clip), str(scan_path)], check=True, capture_output=True)
    scan = json.loads(scan_path.read_text())
    band = subtitle_band or locate_subtitle_band([(scan, spoken, clip)])
    if spoken:
        words = spoken_words(spoken)
        scan = {**scan, 'detections': [d for d in scan['detections'] if spoken_caption(d['text'], words)]}
    held, raw = caption_boxes(scan, band=band)
    W, H, rate = probe(clip)
    if pixels:
        src = str(Path(pixels['path']).resolve()); window = ['-ss', f"{pixels['ss']:.6f}", '-t', f"{pixels['t']:.6f}", '-i', src]
        sw, sh = pixels['size']
        if (sw, sh) != (W, H): raise SystemExit(f'pixel source size {sw}x{sh} does not match OCR clip {W}x{H}')
        dec = subprocess.Popen([FFMPEG, '-v', 'error', *window, '-map', '0:v:0', *(['-vf', pixels['vf']] if pixels.get('vf') else []),
                                '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
        audio = (['-ss', f"{pixels['ss']:.6f}", '-t', f"{pixels['t']:.6f}", '-i', src, '-map', '0:v:0', '-map', '1:a:0?',
                  *(['-c:a', 'copy'] if pixels.get('audio_copy') else ['-c:a', 'aac', '-b:a', '256k']),
                  *(['-af', f"apad=pad_dur={pixels['pad_s']:.6f}"] if pixels.get('pad_s') else [])] if keep_audio else ['-an'])
        vf, crf = [], str(pixels.get('crf', 12))
    else:
        if W <= H: sw, sh = short_edge, int(round(H * short_edge / W / 2)) * 2
        else: sh, sw = short_edge, int(round(W * short_edge / H / 2)) * 2
        dec = subprocess.Popen([FFMPEG, '-v', 'error', '-i', str(clip), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
        audio = ['-i', str(clip), '-map', '0:v:0', '-map', '1:a:0?', '-c:a', 'aac', '-b:a', '192k'] if keep_audio else ['-an']
        vf, crf = ['-vf', f'scale={sw}:{sh}:flags=lanczos'], '14' if keep_audio else '18'
    enc = subprocess.Popen([FFMPEG, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', rate, '-i', '-', *audio,
                            *vf, '-c:v', 'libx264', '-preset', 'slow' if pixels else 'medium', '-crf', crf,
                            *(['-maxrate', pixels['maxrate'], '-bufsize', pixels.get('bufsize', pixels['maxrate'])] if pixels and pixels.get('maxrate') else []),
                            '-pix_fmt', 'yuv420p', '-shortest', '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
    size = W * H * 3; i = 0; touched = 0
    while True:
        buf = dec.stdout.read(size)
        if len(buf) < size: break
        frame = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        boxes = held.get(i)
        if boxes:
            mask = np.zeros((H, W), np.uint8)
            for x, y, w, h in boxes:
                mask[max(0, y - PAD_Y):min(H, y + h + PAD_Y), max(0, x - PAD_X):min(W, x + w + PAD_X)] = 255
            if band:
                y0_lim = max(0, int(band['y_min_frac'] * H) - PAD_Y)
                y1_lim = min(H, int(band['y_max_frac'] * H) + PAD_Y)
                mask[:y0_lim, :] = 0
                mask[y1_lim:, :] = 0
            if mask.any():
                frame = cv2.inpaint(frame, mask, 4, cv2.INPAINT_TELEA); touched += 1
        enc.stdin.write(frame.tobytes()); i += 1
    enc.stdin.close(); enc.wait(); dec.wait()
    if enc.returncode or dec.returncode: raise SystemExit('caption clean encode failed')
    texts = sorted({d['text'] for d in scan['detections'] if is_caption(d['bbox'], scan['width'], scan['height'], band=band)})
    report = {'type': 'lymphloop_caption_clean', 'source': str(clip), 'output': str(out), 'frames': i, 'frames_cleaned': touched,
              'frames_with_ocr_captions': len(raw), 'subtitle_band': band, 'caption_texts': texts[:40], 'output_size': [sw, sh], 'audio': 'kept' if keep_audio else 'removed',
              'pixels_from': pixels['path'] if pixels else str(clip)}
    out.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('clip'); p.add_argument('out'); p.add_argument('--work'); p.add_argument('--short-edge', type=int, default=480); p.add_argument('--keep-audio', action='store_true')
    a = p.parse_args()
    print(json.dumps(clean(a.clip, a.out, a.work, a.short_edge, a.keep_audio), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
