#!/usr/bin/env python3
"""Cross-seam original-audio audiovisual inspection gate for garlic-drama-swap.

Catches splice boundary audio defects that single-segment QA misses:
  1. Duplicate words across seams (e.g. 'day. day.' at G03->G04, 'anything. anything.' at G12->ORIG,
     '60 60 days' at G11->ORIG) — checked BOTH on concatenated seam audio AND by comparing the
     left clip's tail word against the right clip's head word independently.
  2. Crushed breath pauses ("气口没了", e.g. G02->G03) — compares the inter-word silence/breath gap
     and seam RMS energy of MASTER vs ORIG around t=0.
  3. Duration overshoot past a mid-sentence boundary (root cause of boundary word repetition).
  4. Exports short 4.4s cross-seam .mp4 clips (with original stereo audio + top label banner) for
     direct multimodal watching & listening via `read_file`.

Usage:
  python seam_audit.py --run RUN [--master OUT/master.mp4] [--out DIR] [--export-all]
"""
from __future__ import annotations

import oscompat  # noqa: E402,F401
import argparse
import difflib
import json
import re
import subprocess
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import media_pipeline as media  # noqa: E402
import words as words_mod  # noqa: E402

NUM_NORM = {
    '0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four', '5': 'five',
    '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine', '10': 'ten', '14': 'fourteen',
    '18': 'eighteen', '20': 'twenty', '30': 'thirty', '60': 'sixty', '70': 'seventy',
}


def _norm_w(w: str) -> str:
    t = re.sub(r"[^a-z0-9']", '', (w or '').lower())
    return NUM_NORM.get(t, t)


def _same_word(a: str, b: str) -> bool:
    na, nb = _norm_w(a), _norm_w(b)
    if not na or not nb or len(na) < 2 or len(nb) < 2:
        return False
    if na == nb:
        return True
    if min(len(na), len(nb)) >= 4 and (na.endswith(nb) or nb.endswith(na)):
        return True
    return min(len(na), len(nb)) >= 4 and difflib.SequenceMatcher(None, na, nb).ratio() >= 0.78


def _rms_db_profile(pcm: np.ndarray, sr: int = 16000, step_ms: int = 20) -> np.ndarray:
    step = max(1, int(sr * step_ms / 1000))
    n = len(pcm) // step
    if n <= 0:
        return np.array([-80.0], dtype=np.float32)
    frames = pcm[:n * step].reshape(n, step)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return (20.0 * np.log10(np.maximum(1e-6, rms))).astype(np.float32)


def _boundary_gap_ms(pcm: np.ndarray, center_s: float, sr: int = 16000, step_ms: int = 20) -> tuple[int, float]:
    """Measure contiguous low-energy breath/pause duration (ms) straddling `center_s`, plus mean dB in ±100ms."""
    db = _rms_db_profile(pcm, sr=sr, step_ms=step_ms)
    if len(db) < 10:
        return 0, -60.0
    speech_lvl = float(np.percentile(db, 90))
    floor_lvl = float(np.percentile(db, 10))
    # Threshold separating active speech from breath/room tone
    thr = max(floor_lvl + 8.0, speech_lvl - 15.0)
    c_idx = int(round(center_s * 1000 / step_ms))
    c_idx = max(0, min(len(db) - 1, c_idx))
    lo_100 = max(0, c_idx - int(round(100 / step_ms)))
    hi_100 = min(len(db), c_idx + int(round(100 / step_ms)) + 1)
    seam_db = float(np.mean(db[lo_100:hi_100]))
    # Find quiet run touching the ±120ms window around center
    win_lo = max(0, c_idx - int(round(120 / step_ms)))
    win_hi = min(len(db), c_idx + int(round(120 / step_ms)) + 1)
    quiet = db < thr
    if not quiet[win_lo:win_hi].any():
        return 0, round(seam_db, 1)
    # Find the longest contiguous quiet run intersecting [win_lo, win_hi)
    best = 0
    i = 0
    while i < len(quiet):
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < len(quiet) and quiet[j]:
            j += 1
        if j > win_lo and i < win_hi:
            best = max(best, (j - i) * step_ms)
        i = j
    return int(best), round(seam_db, 1)


def _export_seam_clip(master: Path, seam_s: float, label: str, out_mp4: Path, half_win: float = 2.2) -> None:
    ss = max(0.0, seam_s - half_win)
    dur = half_win * 2.0
    safe_lbl = label.replace(':', r'\:').replace("'", '')
    # Draw clean top banner + red border flash right at t=half_win (±0.08s) so the seam is obvious visually & audibly
    vf = (
        f"drawbox=x=0:y=0:w=iw:h=46:color=black@0.72:t=fill,"
        f"drawtext=text='{safe_lbl}':x=14:y=14:fontsize=20:fontcolor=yellow,"
        f"drawbox=x=0:y=0:w=iw:h=ih:color=red@0.9:t=10:enable='between(t,{half_win-0.06:.3f},{half_win+0.06:.3f})'"
    )
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        media.binary('ffmpeg'), '-v', 'error', '-y',
        '-ss', f'{ss:.3f}', '-t', f'{dur:.3f}', '-i', str(master),
        '-vf', vf,
        '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart',
        str(out_mp4),
    ], check=True)


def audit(run: Path, master: Path | None = None, out_dir: Path | None = None, export_all: bool = False) -> dict:
    run = Path(run).resolve()
    state = json.loads((run / 'state.json').read_text(encoding='utf-8'))
    if master is None:
        master = Path(state['stages']['recut']['master']['path'])
        brand_m = (state.get('stages') or {}).get('brand', {}).get('master', {}).get('path')
        if brand_m and Path(brand_m).is_file():
            master = Path(brand_m)
    master = Path(master).resolve()
    src_master = Path(state['stages']['prepare']['working_master']['path']).resolve()
    tl_path = Path(str(master) + '.timeline.json')
    if not tl_path.is_file():
        tl_path = Path(state['stages']['recut']['timeline'])
    tl = json.loads(tl_path.read_text(encoding='utf-8'))
    fps = float(tl.get('output_fps') or 30.0)
    segs = tl.get('segments') or []

    if out_dir is None:
        msha = media.file_sha256(str(master))[:16]
        out_dir = run / 'final' / msha / 'seams'
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = words_mod.load_model()
    all_seams = []
    flagged = []

    for i in range(len(segs) - 1):
        a, b = segs[i], segs[i + 1]
        pa, pb = a.get('picture_id') or 'ORIG', b.get('picture_id') or 'ORIG'
        if pa == 'ORIG' and pb == 'ORIG':
            continue
        mt = float(a['out_out']) / fps
        st = float(a['source_out']) / fps
        left_src_dur = (float(a['source_out']) - float(a['source_in'])) / fps
        left_out_dur = float(a.get('output_seconds') or ((float(a['out_out']) - float(a['out_in'])) / fps))
        overshoot_s = round(left_out_dur - left_src_dur, 3) if pa != 'ORIG' else 0.0

        win = 1.8
        m_start = max(0.0, mt - win)
        s_start = max(0.0, st - win)
        mw = words_mod.transcribe(model, master, m_start, win * 2.0)
        ow = words_mod.transcribe(model, src_master, s_start, win * 2.0)

        # Independent left-tail and right-head transcription catches duplicated words even when merged Whisper swallows them!
        left_len = min(1.2, max(0.3, mt - float(a['out_in']) / fps))
        right_len = min(1.2, max(0.3, float(b['out_out']) / fps - mt))
        lw = words_mod.transcribe(model, master, max(0.0, mt - left_len), left_len)
        rw = words_mod.transcribe(model, master, mt, right_len)

        # Relative timestamps to seam t=0
        m_rel = [{'w': w['w'], 'a': round(w['a'] + m_start - mt, 3), 'b': round(w['b'] + m_start - mt, 3)} for w in mw]
        o_rel = [{'w': w['w'], 'a': round(w['a'] + s_start - st, 3), 'b': round(w['b'] + s_start - st, 3)} for w in ow]

        issues = []

        # 1. Duplicate word check (concatenated window near t=0)
        m_near = [w for w in m_rel if -0.85 <= w['b'] <= 0.85]
        o_near = [w for w in o_rel if -0.85 <= w['b'] <= 0.85]
        o_dup_pairs = {(_norm_w(o_near[k]['w']), _norm_w(o_near[k + 1]['w'])) for k in range(len(o_near) - 1) if _same_word(o_near[k]['w'], o_near[k + 1]['w'])}
        for k in range(len(m_near) - 1):
            w1, w2 = m_near[k], m_near[k + 1]
            if _same_word(w1['w'], w2['w']) and (_norm_w(w1['w']), _norm_w(w2['w'])) not in o_dup_pairs:
                if w1['a'] <= 0.15 and w2['b'] >= -0.15:
                    issues.append(f"duplicate_word:{w1['w']}/{w2['w']}")

        # 2. Independent left-tail vs right-head duplicate word check (catches 'anything. anything.'!)
        if lw and rw:
            tail_w = lw[-1]
            head_w = rw[0]
            tail_dist = left_len - float(tail_w['b'])
            head_dist = float(head_w['a'])
            if tail_dist <= 0.45 and head_dist <= 0.45 and _same_word(tail_w['w'], head_w['w']):
                tag = f"cross_edge_duplicate:{tail_w['w']}/{head_w['w']}"
                if not any(x.startswith('duplicate_word:') for x in issues) and (_norm_w(tail_w['w']), _norm_w(head_w['w'])) not in o_dup_pairs:
                    issues.append(tag)

        # 3. Duration overshoot past a speech-crossing boundary
        orig_crosses = any(w['a'] < 0.05 and w['b'] > -0.05 for w in o_rel)
        if overshoot_s > 0.10 and orig_crosses:
            issues.append(f"overshoot_mid_speech:+{overshoot_s:.2f}s")

        # 4. Breath-gap ("气口") compression check via RMS envelope
        m_pcm = words_mod.pcm(master, m_start, win * 2.0)
        o_pcm = words_mod.pcm(src_master, s_start, win * 2.0)
        m_gap_ms, m_seam_db = _boundary_gap_ms(m_pcm, mt - m_start)
        o_gap_ms, o_seam_db = _boundary_gap_ms(o_pcm, st - s_start)
        if o_gap_ms >= 90 and m_gap_ms < o_gap_ms * 0.50 and (o_gap_ms - m_gap_ms) >= 60:
            issues.append(f"breath_crushed:orig={o_gap_ms}ms->master={m_gap_ms}ms")
        elif o_seam_db <= -34.0 and m_seam_db >= o_seam_db + 9.0 and m_gap_ms < 60:
            issues.append(f"tight_audio_cut:orig={o_seam_db}dB->master={m_seam_db}dB")

        seam_id = f"{i:02d}_{pa}_to_{pb}"
        rec = {
            'seam_id': seam_id,
            'left': pa,
            'right': pb,
            'master_s': round(mt, 3),
            'source_s': round(st, 3),
            'overshoot_s': overshoot_s,
            'orig_gap_ms': o_gap_ms,
            'master_gap_ms': m_gap_ms,
            'orig_seam_db': o_seam_db,
            'master_seam_db': m_seam_db,
            'left_tail_word': lw[-1]['w'] if lw else None,
            'right_head_word': rw[0]['w'] if rw else None,
            'orig_words': ' '.join(w['w'] for w in o_near),
            'master_words': ' '.join(w['w'] for w in m_near),
            'issues': issues,
            'clip': None,
        }
        if issues or export_all:
            clip_p = out_dir / f"seam_{seam_id}.mp4"
            lbl = f"{pa}->{pb} @{mt:.2f}s | {','.join(issues) if issues else 'OK'}"
            _export_seam_clip(master, mt, lbl, clip_p)
            rec['clip'] = str(clip_p)
        all_seams.append(rec)
        if issues:
            flagged.append(rec)

    report = {
        'type': 'garlic_seam_audit',
        'master': str(master),
        'master_sha256': media.file_sha256(str(master)),
        'seams_checked': len(all_seams),
        'flagged_count': len(flagged),
        'status': 'clean' if not flagged else 'needs_fix',
        'flagged': flagged,
        'seams': all_seams,
        'dir': str(out_dir),
    }
    (out_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--master')
    p.add_argument('--out')
    p.add_argument('--export-all', action='store_true')
    a = p.parse_args()
    rep = audit(Path(a.run), Path(a.master) if a.master else None, Path(a.out) if a.out else None, export_all=a.export_all)
    print(json.dumps({
        'status': rep['status'],
        'seams_checked': rep['seams_checked'],
        'flagged_count': rep['flagged_count'],
        'flagged': [{'seam': x['seam_id'], 'master_s': x['master_s'], 'issues': x['issues'], 'clip': x['clip']} for x in rep['flagged']],
        'report': str(Path(rep['dir']) / 'report.json'),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
