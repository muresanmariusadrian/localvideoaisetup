"""AI-friendly local workflow helpers for Local AI Video Studio.

Offloads repetitive timestamp arithmetic, silence/retake cutting, focal-length
crop alternation, and ripple subtitle remapping onto the local CPU so any LLM
spends minimal tokens directing creative intent.
"""

import json
import os
import re
import unicodedata


_RO_ASCII_MAP = str.maketrans({
    "ă": "a", "â": "a", "î": "i", "ș": "s", "ş": "s", "ț": "t", "ţ": "t",
    "Ă": "a", "Â": "a", "Î": "i", "Ș": "s", "Ş": "s", "Ț": "t", "Ţ": "t",
})
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize_phrase_tokens(text):
    """Lowercases, strips Romanian diacritics/punctuation, and returns word tokens for fast retake matching."""
    if not text:
        return []
    s = str(text).translate(_RO_ASCII_MAP).lower()
    if not s.isascii():
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return _WORD_TOKEN_RE.findall(s)


def parse_cut_ranges(ranges_spec):
    """Parses 'start-end,start-end' or list of (start, end) tuples into sorted, merged [(s, e), ...]."""
    if not ranges_spec:
        return []
    raw = []
    if isinstance(ranges_spec, str):
        for part in ranges_spec.split(","):
            part = part.strip()
            if not part or "-" not in part:
                continue
            a_str, b_str = part.split("-", 1)
            a, b = float(a_str.strip()), float(b_str.strip())
            if b > a:
                raw.append((max(0.0, a), b))
    elif isinstance(ranges_spec, (list, tuple)):
        for item in ranges_spec:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                a, b = float(item[0]), float(item[1])
                if b > a:
                    raw.append((max(0.0, a), b))
            elif isinstance(item, dict):
                a = float(item.get("start_sec", 0.0))
                b = float(item.get("end_sec", 0.0))
                if b > a:
                    raw.append((max(0.0, a), b))
    return _merge_intervals(raw)


def _merge_intervals(intervals, gap_tol=0.0):
    """Merges overlapping or near-adjacent (start, end) intervals in O(N log N) time."""
    valid = [(float(a), float(b)) for a, b in intervals if float(b) > float(a)]
    if not valid:
        return []
    valid.sort(key=lambda x: x[0])
    merged = [valid[0]]
    for a, b in valid[1:]:
        pa, pb = merged[-1]
        if a <= pb + gap_tol:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _subtract_intervals(base_segments, cut_intervals, min_segment_sec=0.25):
    """Subtracts sorted `cut_intervals` from `base_segments` in O(N + M) linear time."""
    if not cut_intervals:
        return [(a, b) for a, b in base_segments if (b - a) >= min_segment_sec]
    out = []
    ci = 0
    n_cuts = len(cut_intervals)
    for seg_a, seg_b in base_segments:
        cur = seg_a
        while ci < n_cuts and cut_intervals[ci][1] <= cur:
            ci += 1
        j = ci
        while j < n_cuts and cut_intervals[j][0] < seg_b:
            ca, cb = cut_intervals[j]
            if ca > cur:
                if (ca - cur) >= min_segment_sec:
                    out.append((cur, ca))
            cur = max(cur, cb)
            if cur >= seg_b:
                break
            j += 1
        if cur < seg_b and (seg_b - cur) >= min_segment_sec:
            out.append((cur, seg_b))
    return out


def compute_speech_segments(
    total_duration_sec,
    silences=None,
    cues=None,
    min_pause_sec=0.90,
    pad_sec=0.18,
    merge_gap_sec=0.35,
    min_segment_sec=0.45,
    exclude_ranges=None,
):
    """Computes clean kept speech segments [(start_sec, end_sec), ...] from FFmpeg silences
    (and/or Whisper cues) in O(N log N) time with zero media decoding.

    - Trims leading & trailing silence automatically.
    - Cuts internal pauses >= `min_pause_sec`, preserving `pad_sec` breath padding on both sides.
    - Merges micro-gaps < `merge_gap_sec` and drops noise blips < `min_segment_sec`.
    """
    dur = max(float(total_duration_sec or 0.0), 0.0)
    if dur <= 0.05:
        return []

    pad = max(0.0, float(pad_sec or 0.0))
    min_pause = max(0.10, float(min_pause_sec or 0.90))
    merge_gap = max(0.0, float(merge_gap_sec or 0.0))
    min_seg = max(0.10, float(min_segment_sec or 0.45))

    cut_spans = []
    for s in (silences or []):
        if not isinstance(s, dict):
            continue
        sa = max(0.0, float(s.get("start_sec", 0.0)))
        sb = min(dur, float(s.get("end_sec", 0.0)))
        sdur = sb - sa
        if sdur <= 0.0:
            continue
        is_leading = sa <= 0.12
        is_trailing = sb >= (dur - 0.15)
        if is_leading:
            cut_end = max(0.0, sb - pad)
            if cut_end > 0.05:
                cut_spans.append((0.0, cut_end))
        elif is_trailing:
            cut_start = min(dur, sa + pad)
            if (dur - cut_start) > 0.05:
                cut_spans.append((cut_start, dur))
        elif sdur >= min_pause:
            ca = sa + pad
            cb = sb - pad
            if cb > ca + 0.05:
                cut_spans.append((ca, cb))

    if not cut_spans and cues:
        # Fallback when silences weren't detected (e.g. noisy room): derive spans from Whisper cues
        cue_spans = [
            (max(0.0, float(c["start_sec"]) - pad), min(dur, float(c["end_sec"]) + pad))
            for c in cues
            if isinstance(c, dict) and float(c.get("end_sec", 0.0)) > float(c.get("start_sec", 0.0))
        ]
        segments = _merge_intervals(cue_spans, gap_tol=max(merge_gap, min_pause - 2.0 * pad))
        segments = [(a, b) for a, b in segments if (b - a) >= min_seg]
    else:
        merged_cuts = _merge_intervals(cut_spans, gap_tol=0.02)
        segments = _subtract_intervals([(0.0, dur)], merged_cuts, min_segment_sec=min_seg)
        segments = _merge_intervals(segments, gap_tol=merge_gap)

    if exclude_ranges:
        excl = parse_cut_ranges(exclude_ranges)
        if excl:
            segments = _subtract_intervals(segments, excl, min_segment_sec=min_seg)

    if not segments:
        segments = [(0.0, dur)]

    return [(round(a, 3), round(b, 3)) for a, b in segments]


def detect_retake_candidates(segments, cues, window_sec=45.0, min_prefix_words=3, similarity_thresh=0.65):
    """Detects likely false-start / retake segments by comparing opening spoken phrases
    of consecutive kept segments in O(K) time (lightweight token-set similarity).

    Returns list of dicts: {earlier_index, later_index, earlier_range, later_range,
    earlier_text, later_text, similarity}.
    """
    if not segments or not cues or len(segments) < 2:
        return []

    # Collect opening words for each segment in a single linear pass over sorted cues
    cue_tuples = []
    prev_s = -1.0
    is_sorted = True
    for c in cues:
        if isinstance(c, dict) and c.get("text"):
            cs = float(c.get("start_sec", 0.0))
            ce = float(c.get("end_sec", 0.0))
            if cs < prev_s:
                is_sorted = False
            prev_s = cs
            cue_tuples.append((cs, ce, str(c["text"]).strip()))
    if not is_sorted:
        cue_tuples.sort(key=lambda x: x[0])
    seg_openings = []
    ci = 0
    n_cues = len(cue_tuples)
    for seg_a, seg_b in segments:
        while ci < n_cues and cue_tuples[ci][1] <= seg_a:
            ci += 1
        words = []
        raw_parts = []
        j = ci
        while j < n_cues and cue_tuples[j][0] < seg_b and len(words) < 7:
            txt = cue_tuples[j][2]
            if txt:
                raw_parts.append(txt)
                words.extend(_normalize_phrase_tokens(txt))
            j += 1
        seg_openings.append((words[:6], " ".join(raw_parts)))

    candidates = []
    for i in range(len(segments)):
        w_i, txt_i = seg_openings[i]
        if len(w_i) < min_prefix_words:
            continue
        set_i = set(w_i[:5])
        # Look ahead to nearby later segments within window_sec
        for k in range(i + 1, min(len(segments), i + 5)):
            if (segments[k][0] - segments[i][1]) > window_sec:
                break
            w_k, txt_k = seg_openings[k]
            if len(w_k) < min_prefix_words:
                continue
            set_k = set(w_k[:5])
            inter = len(set_i & set_k)
            union = max(len(set_i | set_k), 1)
            sim = inter / float(union)
            if sim >= similarity_thresh:
                candidates.append({
                    "earlier_index": i,
                    "later_index": k,
                    "earlier_range": f"{segments[i][0]:.2f}-{segments[i][1]:.2f}",
                    "later_range": f"{segments[k][0]:.2f}-{segments[k][1]:.2f}",
                    "earlier_text": txt_i[:60],
                    "later_text": txt_k[:60],
                    "similarity": round(sim, 2),
                })
                break
    return candidates


_BLOOPER_PHRASES = (
    "inca o data",
    "doi trei",
    "stai ca",
    "e ok",
    "nu esti bun",
    "hai inca",
    "one more time",
    "try again",
)


def detect_blooper_candidates(segments, cues):
    """Detects Romanian/English setup & wrap-up blooper chatter segments in O(N + M) linear time.

    Matches diacritic-insensitive whole-word phrases (e.g. 'încă o dată', 'doi, trei',
    'stai că', 'e ok?', 'nu ești bun', 'hai încă', 'one more time', 'try again').
    """
    if not segments or not cues:
        return []

    cue_tuples = []
    prev_s = -1.0
    is_sorted = True
    for c in cues:
        if isinstance(c, dict) and c.get("text"):
            cs = float(c.get("start_sec", 0.0))
            ce = float(c.get("end_sec", 0.0))
            if cs < prev_s:
                is_sorted = False
            prev_s = cs
            cue_tuples.append((cs, ce, str(c["text"]).strip()))
    if not is_sorted:
        cue_tuples.sort(key=lambda x: x[0])

    candidates = []
    ci = 0
    n_cues = len(cue_tuples)
    for idx, (seg_a, seg_b) in enumerate(segments):
        while ci < n_cues and cue_tuples[ci][1] <= seg_a:
            ci += 1
        words = []
        raw_parts = []
        j = ci
        while j < n_cues and cue_tuples[j][0] < seg_b:
            txt = cue_tuples[j][2]
            if txt:
                raw_parts.append(txt)
                words.extend(_normalize_phrase_tokens(txt))
            j += 1
        if not words:
            continue
        padded = f" {' '.join(words)} "
        matched = [p for p in _BLOOPER_PHRASES if f" {p} " in padded]
        if matched:
            candidates.append({
                "segment_index": idx,
                "range": f"{seg_a:.2f}-{seg_b:.2f}",
                "matched_phrases": matched,
                "text": " ".join(raw_parts)[:80],
            })
    return candidates


def remap_cues_to_segments(cues, segments, transition_overlaps=None):
    """Maps source-timestamp subtitle cues onto kept timeline segments in O(N + M) linear time.

    Drops cues inside cut-out silences/retakes, shifts surviving cues cleanly into master
    timeline timestamps, and preserves cue text & optional styling metadata.
    """
    if not cues or not segments:
        return []

    overlaps = transition_overlaps or [0.0] * len(segments)
    # Precompute timeline start offset of each kept segment
    seg_tl_starts = []
    cursor = 0.0
    for idx, (sa, sb) in enumerate(segments):
        ov_in = float(overlaps[idx - 1]) if idx > 0 and (idx - 1) < len(overlaps) else 0.0
        tl_s = max(0.0, cursor - ov_in)
        seg_tl_starts.append(tl_s)
        cursor = tl_s + (sb - sa)

    sorted_cues = sorted(
        [c for c in cues if isinstance(c, dict) and c.get("text")],
        key=lambda c: float(c.get("start_sec", 0.0)),
    )

    remapped = []
    si = 0
    n_segs = len(segments)
    for cue in sorted_cues:
        ca = float(cue.get("start_sec", 0.0))
        cb = float(cue.get("end_sec", ca))
        if cb <= ca:
            continue
        while si < n_segs and segments[si][1] <= ca:
            si += 1
        j = si
        while j < n_segs and segments[j][0] < cb:
            sa, sb = segments[j]
            oa = max(ca, sa)
            ob = min(cb, sb)
            # Require at least 0.12s (or >=40% of short cue) inside kept segment
            if (ob - oa) >= min(0.12, (cb - ca) * 0.4):
                tl_a = seg_tl_starts[j] + (oa - sa)
                tl_b = seg_tl_starts[j] + (ob - sa)
                new_cue = {
                    "start_sec": round(tl_a, 3),
                    "end_sec": round(tl_b, 3),
                    "text": cue["text"],
                }
                if isinstance(cue.get("words"), list) and cue["words"]:
                    remapped_words = []
                    for w_obj in cue["words"]:
                        if not isinstance(w_obj, dict):
                            continue
                        wa = float(w_obj.get("start_sec", ca))
                        wb = float(w_obj.get("end_sec", cb))
                        if wb <= sa or wa >= sb:
                            continue
                        nw = dict(w_obj)
                        nw["start_sec"] = round(seg_tl_starts[j] + max(wa, sa) - sa, 3)
                        nw["end_sec"] = round(max(nw["start_sec"] + 0.02, seg_tl_starts[j] + min(wb, sb) - sa), 3)
                        remapped_words.append(nw)
                    if remapped_words:
                        new_cue["words"] = remapped_words
                if len(cue) > 3:
                    for opt_k in ("style", "font", "color", "size", "y_pct", "max_lines", "animation", "highlight_words"):
                        if opt_k in cue and cue[opt_k] is not None:
                            new_cue[opt_k] = cue[opt_k]
                remapped.append(new_cue)
            j += 1

    return remapped


def build_auto_draft_timeline(
    source_path,
    duration_sec,
    silences=None,
    cues=None,
    preset="alexandra_golden_slate",
    auto_cut=True,
    alternate_crops=True,
    crop_cycle=(1.0, 1.16, 1.28, 1.16),
    focus_xy=None,
    min_pause_sec=0.90,
    pad_sec=0.18,
    merge_gap_sec=0.35,
    min_segment_sec=0.45,
    exclude_ranges=None,
    detect_retakes=True,
    drop_retakes=False,
    detect_bloopers=True,
    drop_bloopers=False,
):
    """Builds a minimal, preset-driven draft Timeline JSON + compact LLM summary locally.

    Returns (timeline_dict, summary_dict).
    """
    dur = max(float(duration_sec or 0.0), 0.1)
    if auto_cut:
        segments = compute_speech_segments(
            dur,
            silences=silences,
            cues=cues,
            min_pause_sec=min_pause_sec,
            pad_sec=pad_sec,
            merge_gap_sec=merge_gap_sec,
            min_segment_sec=min_segment_sec,
            exclude_ranges=exclude_ranges,
        )
    else:
        segments = [(0.0, round(dur, 3))]
        if exclude_ranges:
            excl = parse_cut_ranges(exclude_ranges)
            if excl:
                segments = _subtract_intervals(segments, excl, min_segment_sec=min_segment_sec)
                segments = [(round(a, 3), round(b, 3)) for a, b in segments] or [(0.0, round(dur, 3))]

    retakes = detect_retake_candidates(segments, cues) if detect_retakes else []
    dropped_retakes = []
    if drop_retakes and retakes:
        drop_indices = {r["earlier_index"] for r in retakes}
        kept = [seg for idx, seg in enumerate(segments) if idx not in drop_indices]
        if kept:
            dropped_retakes = [r for r in retakes if r["earlier_index"] in drop_indices]
            segments = kept
            retakes = []

    bloopers = detect_blooper_candidates(segments, cues) if detect_bloopers else []
    dropped_bloopers = []
    if drop_bloopers and bloopers:
        blooper_indices = {b["segment_index"] for b in bloopers}
        kept = [seg for idx, seg in enumerate(segments) if idx not in blooper_indices]
        if kept:
            dropped_bloopers = [b for b in bloopers if b["segment_index"] in blooper_indices]
            segments = kept
            bloopers = []

    cycle = [float(x) for x in (crop_cycle or (1.0, 1.16, 1.28, 1.16)) if float(x) >= 1.0]
    if not cycle:
        cycle = [1.0]

    norm_src = os.path.abspath(source_path).replace("\\", "/")
    clips = []
    clips_summary = []
    tl_cursor = 0.0
    prev_crop = None

    for idx, (sa, sb) in enumerate(segments):
        seg_dur = round(sb - sa, 3)
        if alternate_crops and len(segments) > 1:
            crop = cycle[idx % len(cycle)]
            # Guarantee consecutive cuts never share the exact same crop_scale (zero jump cuts)
            if prev_crop is not None and abs(crop - prev_crop) < 0.02 and len(cycle) > 1:
                crop = cycle[(idx + 1) % len(cycle)]
        else:
            crop = 1.0
        prev_crop = crop

        c_obj = {
            "path": norm_src,
            "start_sec": round(sa, 3),
            "duration_sec": seg_dur,
            "crop_scale": round(crop, 2),
        }
        if focus_xy and isinstance(focus_xy, (list, tuple)) and len(focus_xy) == 2:
            c_obj["focus_xy"] = [round(float(focus_xy[0]), 3), round(float(focus_xy[1]), 3)]
        clips.append(c_obj)

        tl_end = round(tl_cursor + seg_dur, 3)
        clips_summary.append(f"#{idx} {sa:.2f}-{sb:.2f}s @{crop:.2f}x -> {tl_cursor:.2f}-{tl_end:.2f}s")
        tl_cursor = tl_end

    remapped_subs = remap_cues_to_segments(cues, segments)

    timeline = {}
    if preset and str(preset).strip().lower() not in ("none", "off", ""):
        timeline["preset"] = str(preset).strip()
    if remapped_subs:
        timeline["subtitles"] = remapped_subs
    timeline["clips"] = clips

    draft_dur = round(tl_cursor, 3)
    summary = {
        "status": "ok",
        "preset": timeline.get("preset"),
        "source_path": norm_src,
        "source_duration_sec": round(dur, 3),
        "draft_duration_sec": draft_dur,
        "time_saved_sec": round(max(0.0, dur - draft_dur), 3),
        "clip_count": len(clips),
        "subtitle_count": len(remapped_subs),
        "clips_summary": clips_summary[:30],
        "retake_candidates": retakes[:10],
        "dropped_retakes_count": len(dropped_retakes),
        "blooper_candidates": bloopers[:10],
        "dropped_bloopers_count": len(dropped_bloopers),
    }
    return timeline, summary


# ==============================================================================
# ITEM 2: LOCAL VISUAL SCENE & FOLDER INDEXER (LOW-RAM KEYFRAME SEEKING)
# ==============================================================================

def _classify_visual_tags(thumb_bgr, luma, motion_val=0.0):
    """Classifies compact B-roll mood tags: tone (warm/neutral/cool), brightness (dark/balanced/bright), motion (static/moving)."""
    b_m, _g_m, r_m = thumb_bgr.mean(axis=(0, 1))
    warmth = float(r_m - b_m)
    tone = "warm" if warmth >= 12.0 else ("cool" if warmth <= -12.0 else "neutral")
    brightness = "dark" if float(luma) < 75.0 else ("bright" if float(luma) > 170.0 else "balanced")
    motion = "moving" if float(motion_val) >= 7.0 else "static"
    return tone, brightness, motion


def _analyze_thumb_metrics(thumb_bgr, prev_gray=None):
    """Computes fast local CV metrics on a small thumbnail (luma, sharpness, motion, face_xy)."""
    import cv2
    import numpy as np
    from media_ingest import detect_subject_focus_xy

    gray = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2GRAY)
    luma = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    motion = 0.0
    if prev_gray is not None and prev_gray.shape == gray.shape:
        motion = float(cv2.absdiff(gray, prev_gray).mean())

    focus_xy, bbox = detect_subject_focus_xy(thumb_bgr)
    # detect_subject_focus_xy returns fallback bbox [0.2, 0.15, 0.8, 0.85] when no face is found
    has_face = (bbox != [0.2, 0.15, 0.8, 0.85])
    return {
        "luma": round(luma, 1),
        "sharpness": round(sharpness, 1),
        "motion": round(motion, 1),
        "has_face": has_face,
        "focus_xy": focus_xy,
    }, gray


def _draw_index_tile_header(thumb_bgr, label, has_face=False, is_best_cover=False):
    """Draws a crisp, lightweight status bar across the top of an index thumbnail."""
    import cv2

    th = thumb_bgr.copy()
    h, w = th.shape[:2]
    bg = (22, 68, 42) if is_best_cover else (18, 18, 20)
    fg = (110, 255, 175) if is_best_cover else ((110, 220, 255) if has_face else (220, 220, 220))
    border = (90, 235, 150) if is_best_cover else (65, 65, 70)
    cv2.rectangle(th, (0, 0), (w, 28), bg, -1)
    cv2.putText(th, label[:32], (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, fg, 1, cv2.LINE_AA)
    cv2.rectangle(th, (0, 0), (w - 1, h - 1), border, 2 if is_best_cover else 1)
    return th


def build_visual_clip_index(
    video_path,
    contact_sheet_path,
    num_samples=12,
    fps_hint=25.0,
    has_audio=True,
):
    """Samples `num_samples` evenly spaced keyframes via random-access seeks (zero full-video decode),
    computes fast per-shot CV metrics on tiny thumbnails, recommends focus_xy & cover timestamps,
    and writes one compact JPEG contact sheet."""
    import cv2
    import numpy as np

    abs_path = os.path.abspath(video_path)
    n_req = max(2, min(int(num_samples or 12), 24))
    cap = cv2.VideoCapture(abs_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for visual indexing: {abs_path}")

    samples = []
    thumbs = []
    prev_gray = None
    thumb_w = thumb_h = 0

    try:
        total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or fps_hint or 25.0)
        if fps <= 0.1 or fps > 240.0:
            fps = float(fps_hint or 25.0)

        # Avoid exact frame 0 / very last frame black fade edges when possible
        start_f = min(max(1, int(total_frames * 0.02)), max(total_frames - 1, 0))
        end_f = max(start_f, int(total_frames * 0.98))
        n_eff = min(n_req, max(end_f - start_f + 1, 1))
        indices = np.linspace(start_f, end_f, n_eff, dtype=int).tolist()

        for f_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fh, fw = frame.shape[:2]
            if thumb_w == 0:
                is_vert = fh >= fw
                thumb_w = 240 if is_vert else 320
                thumb_h = max(64, int(round(thumb_w * (fh / float(max(fw, 1))))))
            th = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
            del frame  # Immediately release full-res frame memory

            metrics, prev_gray = _analyze_thumb_metrics(th, prev_gray=prev_gray)
            t_sec = round(f_idx / fps, 2)
            samples.append({"time_sec": t_sec, **metrics})
            thumbs.append(th)
    finally:
        cap.release()

    if not samples or not thumbs:
        return {
            "contact_sheet_path": None,
            "samples_count": 0,
            "scene_type": "unknown",
            "recommended_focus_xy": [0.5, 0.42],
            "best_cover_timestamps": [],
            "hints": ["could_not_decode_frames"],
        }

    # Aggregate clip-level metrics & cover recommendations
    face_samples = [s for s in samples if s["has_face"]]
    face_ratio = len(face_samples) / float(len(samples))
    mean_luma = float(np.mean([s["luma"] for s in samples]))
    mean_sharp = float(np.mean([s["sharpness"] for s in samples]))
    motions = [s["motion"] for s in samples[1:]] if len(samples) > 1 else [0.0]
    mean_motion = float(np.mean(motions))

    if face_samples:
        med_fx = round(float(np.median([s["focus_xy"][0] for s in face_samples])), 3)
        med_fy = round(float(np.median([s["focus_xy"][1] for s in face_samples])), 3)
        rec_focus = [med_fx, med_fy]
    else:
        rec_focus = [0.5, 0.42]

    max_sharp = max(max(s["sharpness"] for s in samples), 1.0)
    scored = []
    for i, s in enumerate(samples):
        exp_bonus = 20.0 if (70.0 <= s["luma"] <= 195.0) else 0.0
        score = (100.0 if s["has_face"] else 0.0) + (s["sharpness"] / max_sharp) * 50.0 + exp_bonus
        scored.append((score, i, s["time_sec"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_cover_indices = {idx for _, idx, _ in scored[:3]}
    best_cover_times = [ts for _, _, ts in scored[:3]]

    if face_ratio >= 0.45:
        scene_type = "talking_head"
    elif mean_motion >= 10.0:
        scene_type = "b_roll_dynamic"
    else:
        scene_type = "b_roll_static"

    hints = []
    if not has_audio:
        hints.append("silent_b_roll: skip subtitles, ready for music")
    if mean_luma < 58.0:
        hints.append("underexposed: consider lifting shadows/brightness")
    elif mean_luma > 215.0:
        hints.append("overexposed: tame highlights (-25..-40)")
    if mean_motion >= 16.0 and scene_type != "talking_head":
        hints.append("high_motion: consider stabilize='cinema' for handheld B-roll")

    # Assemble single compact contact sheet (popping thumbnails as we go to keep peak RAM minimal)
    cols = min(4, len(thumbs))
    rows = int(np.ceil(len(thumbs) / float(cols)))
    sheet = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)
    for i, s in enumerate(samples):
        th = thumbs[i]
        thumbs[i] = None
        tag = "* " if i in best_cover_indices else ""
        face_tag = " [F]" if s["has_face"] else ""
        label = f"{tag}{s['time_sec']:.1f}s L:{int(s['luma'])}{face_tag}"
        tile = _draw_index_tile_header(th, label, has_face=s["has_face"], is_best_cover=(i in best_cover_indices))
        r, c = i // cols, i % cols
        sheet[r * thumb_h:(r + 1) * thumb_h, c * thumb_w:(c + 1) * thumb_w] = tile
    del thumbs

    out_abs = os.path.abspath(contact_sheet_path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    cv2.imwrite(out_abs, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

    return {
        "contact_sheet_path": out_abs.replace("\\", "/"),
        "samples_count": len(samples),
        "scene_type": scene_type,
        "face_ratio": round(face_ratio, 2),
        "mean_luma": round(mean_luma, 1),
        "mean_sharpness": round(mean_sharp, 1),
        "mean_motion": round(mean_motion, 1),
        "recommended_focus_xy": rec_focus,
        "best_cover_timestamps": best_cover_times,
        "hints": hints,
    }


def build_folder_visual_index(folder_path, contact_sheet_path, max_clips=32):
    """Scans a directory of raw video clips locally, extracts hero + motion probe frames
    and lightweight mood tags (tone, brightness, motion) into a single folder contact sheet."""
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    import numpy as np
    from media_ingest import VIDEO_EXTS, inspect_media

    abs_dir = os.path.abspath(folder_path)
    if not os.path.isdir(abs_dir):
        raise FileNotFoundError(f"Folder not found: {abs_dir}")

    files = [
        os.path.join(abs_dir, fn)
        for fn in sorted(os.listdir(abs_dir))
        if os.path.splitext(fn)[1].lower() in VIDEO_EXTS and not fn.startswith(".")
    ][:max_clips]

    if not files:
        return {
            "status": "ok",
            "folder": abs_dir.replace("\\", "/"),
            "clip_count": 0,
            "contact_sheet_path": None,
            "clips": [],
        }

    tile_w, tile_h = 300, 300  # Uniform square letterboxed tiles handle mixed 9:16 + 16:9 folders cleanly

    def _index_one(item):
        idx, fpath = item
        try:
            meta = inspect_media(fpath, detect_focus=False)
        except Exception:
            return None

        cap = cv2.VideoCapture(fpath)
        hero_tile = np.full((tile_h, tile_w, 3), 18, dtype=np.uint8)
        metrics = {"luma": 0.0, "sharpness": 0.0, "motion": 0.0, "has_face": False, "focus_xy": [0.5, 0.42]}
        tone, brightness, motion_tag = "neutral", "balanced", "static"
        try:
            if cap.isOpened():
                total_f = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
                f0 = int(total_f * 0.25)
                cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    f0 = 0
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if ok and frame is not None:
                    fh, fw = frame.shape[:2]
                    sc = min(tile_w / float(max(fw, 1)), (tile_h - 28) / float(max(fh, 1)))
                    rw = max(2, int(round(fw * sc)))
                    rh = max(2, int(round(fh * sc)))
                    small = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
                    del frame
                    metrics, gray0 = _analyze_thumb_metrics(small)
                    ox = (tile_w - rw) // 2
                    oy = 28 + ((tile_h - 28) - rh) // 2
                    hero_tile[oy:oy + rh, ox:ox + rw] = small

                    # Probe a second keyframe (~55% into clip) to distinguish static vs moving B-roll
                    motion_val = 0.0
                    f1 = int(total_f * 0.55)
                    if f1 > f0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, f1)
                        ok2, frame2 = cap.read()
                        if ok2 and frame2 is not None:
                            small2 = cv2.resize(frame2, (rw, rh), interpolation=cv2.INTER_AREA)
                            del frame2
                            gray1 = cv2.cvtColor(small2, cv2.COLOR_BGR2GRAY)
                            motion_val = float(cv2.absdiff(gray1, gray0).mean())
                    metrics["motion"] = round(motion_val, 1)
                    tone, brightness, motion_tag = _classify_visual_tags(small, metrics["luma"], motion_val)
        finally:
            cap.release()

        fn = meta.get("filename", os.path.basename(fpath))
        dur = float(meta.get("duration_sec") or 0.0)
        fps = float(meta.get("fps") or 25.0)
        ori = "V" if meta.get("orientation") == "vertical" else "H"
        aud = "A" if meta.get("has_audio") else "S"
        face = "F" if metrics["has_face"] else "-"
        mood_code = f"{tone[0].upper()}/{brightness[0].upper()}/{motion_tag[0].upper()}"
        label = f"#{idx} {fn[:11]} {dur:.1f}s {ori}{aud}{face} {mood_code}"
        tile = _draw_index_tile_header(hero_tile, label, has_face=metrics["has_face"], is_best_cover=False)

        row = {
            "index": idx,
            "filename": fn,
            "path": os.path.abspath(fpath).replace("\\", "/"),
            "duration_sec": round(dur, 2),
            "resolution": f"{meta.get('width')}x{meta.get('height')}",
            "fps": round(fps, 1),
            "has_audio": bool(meta.get("has_audio", False)),
            "has_face": bool(metrics["has_face"]),
            "luma": metrics["luma"],
            "sharpness": metrics["sharpness"],
            "motion_score": metrics["motion"],
            "tone": tone,
            "brightness": brightness,
            "motion": motion_tag,
            "focus_xy": metrics["focus_xy"],
        }
        line = (
            f"#{idx} {fn} ({dur:.1f}s, {meta.get('width')}x{meta.get('height')}@{fps:.0f}p, "
            f"{'audio' if meta.get('has_audio') else 'silent'}, {'face' if metrics['has_face'] else 'broll'}, "
            f"{tone}/{brightness}/{motion_tag})"
        )
        return (idx, tile, row, line)

    workers = min(4, max(1, len(files)))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            indexed = [r for r in ex.map(_index_one, enumerate(files)) if r is not None]
    else:
        indexed = [r for r in (_index_one(x) for x in enumerate(files)) if r is not None]
    indexed.sort(key=lambda x: x[0])

    tiles = [x[1] for x in indexed]
    clip_rows = [x[2] for x in indexed]
    compact_lines = [x[3] for x in indexed]

    sheet_out = None
    if tiles:
        cols = min(4, len(tiles))
        rows = int(np.ceil(len(tiles) / float(cols)))
        sheet = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
        for i, tile in enumerate(tiles):
            r, c = i // cols, i % cols
            sheet[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = tile
        sheet_out = os.path.abspath(contact_sheet_path)
        os.makedirs(os.path.dirname(sheet_out), exist_ok=True)
        cv2.imwrite(sheet_out, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        sheet_out = sheet_out.replace("\\", "/")

    return {
        "status": "ok",
        "mode": "folder_visual_index",
        "folder": abs_dir.replace("\\", "/"),
        "clip_count": len(clip_rows),
        "contact_sheet_path": sheet_out,
        "clips_summary": compact_lines,
        "clips": clip_rows,
    }


# ==============================================================================
# ITEM 3: ZERO-COST TIMELINE LINTER (`check`) & 2-SECOND STORYBOARD (`storyboard`)
# ==============================================================================

KNOWN_TOP_LEVEL_KEYS = {
    "preset", "studio_preset", "_resolved_preset", "_unknown_preset", "question_defaults",
    "resolution", "fps",
    "export_quality", "encoder", "crf", "x264_preset", "color_grade",
    "color_adjust", "fade_in_sec", "fade_out_sec", "bw_fade_in_sec",
    "bw_fade_out_sec", "bw_style", "color_fades", "pictures", "image_overlays",
    "b_roll", "video_overlays",
    "loudnorm", "voice_enhance", "stabilize", "motion_blur", "auto_reframe", "audio",
    "beat_sync", "enable_transition_sfx", "sfx_volume", "questions", "subtitle_style",
    "subtitle_position", "subtitle_y_pct", "subtitle_font", "subtitle_color",
    "subtitle_size", "subtitle_max_lines", "subtitle_language",
    "auto_subtitles_ro", "subtitles_from", "subtitles_srt", "subtitles",
    "audio_mutes", "sfx_events", "zoom_moments", "clips", "export_cover",
    "cover_time_sec", "cover_title",
}

KNOWN_CLIP_KEYS = {
    "path", "start_sec", "duration_sec", "speed", "speed_ramp", "crop_scale",
    "eased_zoom", "effect", "volume", "mute", "fit_mode", "focus_xy",
    "transition_to_next", "color_grade", "color_adjust", "bw_fade",
    "stabilize", "motion_blur", "auto_reframe", "layers", "title_overlay", "subtitles",
    "subtitle", "subtitle_style", "j_cut_sec", "l_cut_sec",
}


def check_timeline(raw_tl, resolve_fn=None, strict=False):
    """Zero-cost pre-flight timeline linter & text storyboard generator (<50ms, zero video decode).

    Validates schema keys (with 'did you mean?' hints), file paths, trim bounds,
    transitions, pictures[], color_fades[], and subtitles[], returning a compact report.
    """
    import difflib
    from media_ingest import inspect_media
    from transitions_and_fx import BW_STYLES, PICTURE_LAYOUT_PRESETS, PRO_TRANSITION_TYPES

    errors = []
    warnings = []

    if not isinstance(raw_tl, dict):
        return {"passed": False, "errors": ["Timeline root must be a JSON object."], "warnings": []}

    # 1. Check unknown top-level keys on raw input (catches typos like 'fade_in' vs 'fade_in_sec')
    for k in raw_tl.keys():
        if k not in KNOWN_TOP_LEVEL_KEYS:
            hint = difflib.get_close_matches(k, sorted(KNOWN_TOP_LEVEL_KEYS), n=1, cutoff=0.6)
            msg = f"Unknown top-level key '{k}'" + (f" (did you mean '{hint[0]}'?)" if hint else "")
            warnings.append(msg)

    tl = resolve_fn(raw_tl) if resolve_fn else dict(raw_tl)
    if tl.get("_unknown_preset"):
        errors.append(f"Unknown preset '{tl['_unknown_preset']}'. Run `studio schema --text` to see valid presets.")
    clips = tl.get("clips") or []
    if not clips or not isinstance(clips, list):
        errors.append("Timeline must contain a non-empty 'clips' list.")
        return {"passed": False, "errors": errors, "warnings": warnings}

    # Optional auxiliary paths
    for aux_key in ("subtitles_from", "subtitles_srt"):
        p = tl.get(aux_key)
        if p and not os.path.exists(str(p)):
            errors.append(f"{aux_key} file not found: {p}")
    audio_cfg = tl.get("audio")
    if isinstance(audio_cfg, dict) and audio_cfg.get("path") and not os.path.exists(str(audio_cfg["path"])):
        errors.append(f"audio.path file not found: {audio_cfg['path']}")
    ca = tl.get("color_adjust")
    if isinstance(ca, dict) and ca.get("lut_path") and not os.path.exists(str(ca["lut_path"])):
        errors.append(f"color_adjust.lut_path not found: {ca['lut_path']}")

    # Cache media metadata per unique path so multi-cut timelines inspect each source file only ONCE
    meta_cache = {}
    clip_spans = []
    cursor = 0.0
    prev_ov = 0.0

    for idx, c in enumerate(clips):
        if not isinstance(c, dict):
            errors.append(f"clips[{idx}] must be an object.")
            continue
        for ck in c.keys():
            if ck not in KNOWN_CLIP_KEYS:
                hint = difflib.get_close_matches(ck, sorted(KNOWN_CLIP_KEYS), n=1, cutoff=0.6)
                warnings.append(f"clips[{idx}]: unknown key '{ck}'" + (f" (did you mean '{hint[0]}'?)" if hint else ""))

        c_path = c.get("path")
        if not c_path:
            errors.append(f"clips[{idx}] missing required 'path'.")
            continue
        if not os.path.exists(str(c_path)):
            errors.append(f"clips[{idx}].path not found: {c_path}")
            continue

        abs_p = os.path.abspath(str(c_path))
        if abs_p not in meta_cache:
            try:
                meta_cache[abs_p] = inspect_media(abs_p, detect_focus=False)
            except Exception as e:
                errors.append(f"clips[{idx}] inspect failed: {e}")
                continue
        meta = meta_cache[abs_p]

        speed = max(float(c.get("speed", 1.0) or 1.0), 0.1)
        start_s = max(0.0, float(c.get("start_sec", 0.0) or 0.0))
        if meta.get("media_type") == "photo":
            eff_dur = max(float(c.get("duration_sec", 2.5) or 2.5), 0.1)
        else:
            src_dur = float(meta.get("duration_sec") or 0.0)
            if src_dur > 0 and start_s >= src_dur:
                errors.append(f"clips[{idx}].start_sec ({start_s}s) >= source duration ({src_dur}s).")
            raw_dur = c.get("duration_sec", None)
            if raw_dur is not None:
                req_dur = float(raw_dur)
                if req_dur <= 0.0:
                    errors.append(f"clips[{idx}].duration_sec must be > 0.")
                elif src_dur > 0 and (start_s + req_dur) > (src_dur + 0.5):
                    warnings.append(
                        f"clips[{idx}] trim ({start_s:.2f}+{req_dur:.2f}s) exceeds source duration ({src_dur:.2f}s)."
                    )
                eff_dur = max(min(req_dur, max(src_dur - start_s, 0.1)) if src_dur > 0 else req_dur, 0.1) / speed
            else:
                eff_dur = max(src_dur - start_s, 0.2) / speed

        trans = c.get("transition_to_next")
        t_type = "none"
        t_dur = 0.0
        if trans and idx < len(clips) - 1:
            if isinstance(trans, str):
                t_type = trans.strip().lower()
                t_dur = 0.65 if t_type == "bw_fade" else 0.50
            elif isinstance(trans, dict):
                t_type = str(trans.get("type", "none") or "none").strip().lower()
                t_dur = float(trans.get("duration_sec", 0.65 if t_type == "bw_fade" else 0.50) or 0.0)
            _allowed_trans = set(PRO_TRANSITION_TYPES) | {"bw_dissolve", "color_to_bw", "smooth_zoom_in", "iris_blur_in"}
            if t_type not in ("none", "cut", "hard_cut", "") and t_type not in _allowed_trans:
                hint = difflib.get_close_matches(t_type, PRO_TRANSITION_TYPES, n=1, cutoff=0.5)
                errors.append(
                    f"clips[{idx}].transition_to_next unknown type '{t_type}'"
                    + (f" (did you mean '{hint[0]}'?)" if hint else f" (allowed: {PRO_TRANSITION_TYPES})")
                )
            if t_dur > 0 and t_dur >= eff_dur * 0.5:
                warnings.append(f"clips[{idx}] transition ({t_dur:.2f}s) >= half of clip duration ({eff_dur:.2f}s); will clamp.")

        tl_start = max(0.0, cursor - prev_ov)
        tl_end = tl_start + eff_dur
        clip_spans.append({
            "idx": idx,
            "path": abs_p,
            "filename": os.path.basename(abs_p),
            "media_type": meta.get("media_type", "video"),
            "tl_start": round(tl_start, 3),
            "tl_end": round(tl_end, 3),
            "crop_scale": float(c.get("crop_scale", 1.0) or 1.0),
            "bw_fade": bool(c.get("bw_fade")),
            "trans_out": t_type if t_type not in ("none", "cut", "hard_cut", "") else None,
            "trans_dur": round(t_dur, 2),
        })
        cursor = tl_end
        prev_ov = min(t_dur, eff_dur * 0.45) if t_type not in ("none", "cut", "hard_cut", "") else 0.0

    total_dur = round(cursor, 3)

    # Validate pictures[]
    pictures = list(tl.get("pictures") or []) + list(tl.get("image_overlays") or [])
    for pi, pic in enumerate(pictures):
        if not isinstance(pic, dict):
            errors.append(f"pictures[{pi}] must be an object.")
            continue
        pp = pic.get("path") or pic.get("image_path")
        if not pp or not os.path.exists(str(pp)):
            errors.append(f"pictures[{pi}].path not found: {pp}")
        ps0 = float(pic.get("start_sec", 0.0) or 0.0)
        ps1 = float(pic.get("end_sec", 0.0) or 0.0)
        if ps1 <= ps0:
            errors.append(f"pictures[{pi}] end_sec ({ps1}) must be > start_sec ({ps0}).")
        elif total_dur > 0 and ps0 > total_dur:
            warnings.append(f"pictures[{pi}] starts at {ps0:.2f}s after timeline ends ({total_dur:.2f}s).")
        lay = str(pic.get("layout") or pic.get("preset") or "").strip().lower()
        if lay and lay not in PICTURE_LAYOUT_PRESETS:
            hint = difflib.get_close_matches(lay, sorted(PICTURE_LAYOUT_PRESETS.keys()), n=1, cutoff=0.5)
            warnings.append(f"pictures[{pi}] unknown layout '{lay}'" + (f" (did you mean '{hint[0]}'?)" if hint else ""))

    # Validate b_roll[] / video_overlays[]
    from broll_engine import BROLL_LAYOUTS
    broll_items = list(tl.get("b_roll") or []) + list(tl.get("video_overlays") or [])
    for bi, br in enumerate(broll_items):
        if not isinstance(br, dict):
            errors.append(f"b_roll[{bi}] must be an object.")
            continue
        bp = br.get("path")
        if not bp or not os.path.exists(str(bp)):
            errors.append(f"b_roll[{bi}].path not found: {bp}")
        bs0 = float(br.get("start_sec", 0.0) or 0.0)
        bs1 = float(br.get("end_sec", 0.0) or 0.0)
        if bs1 <= bs0:
            errors.append(f"b_roll[{bi}] end_sec ({bs1}) must be > start_sec ({bs0}).")
        elif total_dur > 0 and bs0 > total_dur:
            warnings.append(f"b_roll[{bi}] starts at {bs0:.2f}s after timeline ends ({total_dur:.2f}s).")
        blay = str(br.get("layout", "fullscreen") or "fullscreen").strip().lower()
        if blay not in BROLL_LAYOUTS:
            hint = difflib.get_close_matches(blay, list(BROLL_LAYOUTS), n=1, cutoff=0.5)
            warnings.append(f"b_roll[{bi}] unknown layout '{blay}'" + (f" (did you mean '{hint[0]}'?)" if hint else ""))

    # Validate color_fades[]
    color_fades = tl.get("color_fades") or []
    for fi, cf in enumerate(color_fades):
        if not isinstance(cf, dict):
            continue
        st = str(cf.get("bw_style", "cinema") or "cinema").strip().lower()
        if st not in BW_STYLES:
            warnings.append(f"color_fades[{fi}] unknown bw_style '{st}' (allowed: {list(BW_STYLES)}).")
        cs0 = float(cf.get("start_sec", 0.0) or 0.0)
        cs1 = cf.get("end_sec", None)
        if cs1 is not None and float(cs1) <= cs0:
            errors.append(f"color_fades[{fi}] end_sec ({cs1}) must be > start_sec ({cs0}).")

    # Validate subtitles[]
    subs = tl.get("subtitles") or []
    for si, sc in enumerate(subs):
        if not isinstance(sc, dict):
            continue
        ss0 = float(sc.get("start_sec", 0.0) or 0.0)
        ss1 = float(sc.get("end_sec", 0.0) or 0.0)
        if ss1 <= ss0:
            errors.append(f"subtitles[{si}] end_sec ({ss1}) must be > start_sec ({ss0}).")
        elif total_dur > 0 and ss0 > total_dur + 0.25:
            warnings.append(f"subtitles[{si}] starts at {ss0:.2f}s after timeline ends ({total_dur:.2f}s).")

    # Build compact text storyboard (1 line per clip)
    storyboard_lines = []
    for cs in clip_spans:
        a, b = cs["tl_start"], cs["tl_end"]
        n_pics = sum(1 for p in pictures if isinstance(p, dict) and float(p.get("start_sec", 0)) < b and float(p.get("end_sec", 0)) > a)
        n_subs = sum(1 for s in subs if isinstance(s, dict) and float(s.get("start_sec", 0)) < b and float(s.get("end_sec", 0)) > a)
        has_bw = cs["bw_fade"] or any(
            isinstance(cf, dict) and float(cf.get("start_sec", 0)) < b and (cf.get("end_sec") is None or float(cf.get("end_sec", 0)) > a)
            for cf in color_fades
        )
        tags = []
        if cs["media_type"] == "photo":
            tags.append("PHOTO")
        if cs["crop_scale"] > 1.01:
            tags.append(f"{cs['crop_scale']:.2f}x")
        if has_bw:
            tags.append("BW")
        if n_pics:
            tags.append(f"{n_pics}pic")
        if n_subs:
            tags.append(f"{n_subs}sub")
        if cs["trans_out"]:
            tags.append(f"->{cs['trans_out']}({cs['trans_dur']}s)")
        tag_str = (" [" + ", ".join(tags) + "]") if tags else ""
        storyboard_lines.append(f"#{cs['idx']} {a:.2f}-{b:.2f}s {cs['filename']}{tag_str}")

    return {
        "passed": (len(errors) == 0 and len(warnings) == 0) if strict else (len(errors) == 0),
        "strict": bool(strict),
        "preset": tl.get("_resolved_preset") or tl.get("preset"),
        "resolution": str(tl.get("resolution", "source")),
        "fps": tl.get("fps", "source"),
        "total_duration_sec": total_dur,
        "clip_count": len(clip_spans),
        "picture_count": len(pictures),
        "color_fade_count": len(color_fades),
        "subtitle_count": len(subs),
        "errors": errors,
        "warnings": warnings,
        "storyboard": storyboard_lines[:30],
    }


def _fit_preview_frame(frame_bgr, target_w, target_h, fit_mode="smart_crop", focus_xy=None, crop_scale=1.0):
    """Fast proxy frame fitter for instant storyboard previews (mirrors FFmpeg smart_crop/blur_pad/contain)."""
    import cv2
    import numpy as np

    sh, sw = frame_bgr.shape[:2]
    mode = str(fit_mode or "smart_crop").strip().lower()
    cs = max(float(crop_scale or 1.0), 1.0)

    if mode == "smart_crop":
        # Crop source ROI BEFORE resizing so crop_scale > 1.0 never allocates an oversized intermediate image
        target_ar = target_w / float(max(target_h, 1))
        src_ar = sw / float(max(sh, 1))
        if src_ar > target_ar:
            base_h = float(sh)
            base_w = base_h * target_ar
        else:
            base_w = float(sw)
            base_h = base_w / target_ar
        crop_w = max(2, min(sw, int(round(base_w / cs))))
        crop_h = max(2, min(sh, int(round(base_h / cs))))
        fx, fy = (float(focus_xy[0]), float(focus_xy[1])) if (isinstance(focus_xy, (list, tuple)) and len(focus_xy) == 2) else (0.5, 0.42)
        cx = int(round(np.clip(fx, 0.0, 1.0) * sw))
        cy = int(round(np.clip(fy, 0.0, 1.0) * sh))
        x0 = max(0, min(sw - crop_w, cx - crop_w // 2))
        y0 = max(0, min(sh - crop_h, cy - crop_h // 2))
        roi = frame_bgr[y0:y0 + crop_h, x0:x0 + crop_w]
        interp = cv2.INTER_AREA if (crop_w > target_w or crop_h > target_h) else cv2.INTER_LINEAR
        return np.ascontiguousarray(cv2.resize(roi, (target_w, target_h), interpolation=interp))

    scale = min(target_w / float(max(sw, 1)), target_h / float(max(sh, 1)))
    fw = max(2, min(target_w, int(round(sw * scale))))
    fh = max(2, min(target_h, int(round(sh * scale))))
    fg = cv2.resize(frame_bgr, (fw, fh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), 14, dtype=np.uint8)
    ox, oy = (target_w - fw) // 2, (target_h - fh) // 2
    canvas[oy:oy + fh, ox:ox + fw] = fg
    return canvas


def _select_storyboard_times(total_dur, n_req, priority_windows=None):
    """Selects `n_req` sorted sample timestamps across [3%..97%] of `total_dur`,
    guaranteeing at least one frame inside each active B-roll/picture/zoom window."""
    import numpy as np

    times = np.linspace(total_dur * 0.03, total_dur * 0.97, n_req).tolist()
    if not priority_windows:
        return times

    pinned = [False] * len(times)
    t_min = total_dur * 0.02
    t_max = total_dur * 0.98
    for w0, w1 in priority_windows:
        lo = max(t_min, min(t_max, float(w0)))
        hi = max(lo, min(t_max, float(w1)))
        if hi <= lo + 0.02:
            continue
        # Already covered by an existing sample? Pin that slot and move on.
        covered_idx = next((idx for idx, tv in enumerate(times) if lo <= tv <= hi), None)
        if covered_idx is not None:
            pinned[covered_idx] = True
            continue
        mid = 0.5 * (lo + hi)
        unpinned = [idx for idx, is_p in enumerate(pinned) if not is_p]
        if not unpinned:
            break
        nearest = min(unpinned, key=lambda idx: abs(times[idx] - mid))
        times[nearest] = mid
        pinned[nearest] = True

    times.sort()
    return times


def render_timeline_storyboard(
    raw_tl,
    output_jpg_path,
    num_frames=8,
    resolve_fn=None,
    resolve_res_fn=None,
):
    """Renders `num_frames` WYSIWYG proxy keyframes directly from a Timeline JSON in ~1-2s
    (zero MP4 encode, zero full-video decode) with full color grading, B&W fades, auto_reframe,
    zoom_moments, b_roll[], pictures[], and Romanian subtitles composited for pre-render QC."""
    import cv2
    import numpy as np
    from auto_reframe import compute_smooth_reframe_trajectory, parse_auto_reframe_config
    from media_ingest import inspect_media
    from transitions_and_fx import (
        apply_bw_blend,
        apply_clip_bw_fade,
        apply_color_adjust,
        apply_color_grade,
        apply_color_fades,
        apply_zoom_moments,
        composite_pictures_on_frame,
        composite_subtitle_on_frame,
        has_active_color_adjust,
        merge_color_adjust,
        render_photo_clip_base_frame,
    )

    tl = resolve_fn(raw_tl) if resolve_fn else dict(raw_tl)
    if tl.get("_unknown_preset"):
        raise ValueError(f"Unknown preset '{tl['_unknown_preset']}'. Run `studio schema --text` to see valid presets.")
    clips = tl.get("clips") or []
    if not clips:
        raise ValueError("Timeline JSON must contain a non-empty 'clips' list.")

    # Resolve proxy resolution (50% of target resolution, max 540w for vertical / 960w for landscape)
    first_meta = inspect_media(clips[0]["path"], detect_focus=False)
    full_w, full_h = resolve_res_fn(tl.get("resolution", "source"), first_meta) if resolve_res_fn else (1080, 1920)
    scale_proxy = 0.5 if max(full_w, full_h) >= 960 else 1.0
    pw = max((int(round(full_w * scale_proxy)) // 2) * 2, 240)
    ph = max((int(round(full_h * scale_proxy)) // 2) * 2, 240)
    target_fps = float(tl.get("fps") if isinstance(tl.get("fps"), (int, float)) else (first_meta.get("fps") or 25.0))

    # Build clip span lookup (inspect each unique file only once)
    meta_cache = {os.path.abspath(clips[0]["path"]): first_meta}
    spans = []
    cursor = 0.0
    prev_ov = 0.0
    for idx, c in enumerate(clips):
        abs_p = os.path.abspath(c["path"])
        if abs_p not in meta_cache:
            meta_cache[abs_p] = inspect_media(abs_p, detect_focus=False)
        meta = meta_cache[abs_p]
        speed = max(float(c.get("speed", 1.0) or 1.0), 0.1)
        start_s = max(0.0, float(c.get("start_sec", 0.0) or 0.0))
        if meta.get("media_type") == "photo":
            eff_dur = max(float(c.get("duration_sec", 2.5) or 2.5), 0.1)
        else:
            src_dur = float(meta.get("duration_sec") or 2.5)
            raw_d = c.get("duration_sec", None)
            eff_dur = (max(min(float(raw_d), max(src_dur - start_s, 0.1)), 0.1) if raw_d is not None else max(src_dur - start_s, 0.2)) / speed

        trans = c.get("transition_to_next")
        t_dur = 0.0
        if trans and idx < len(clips) - 1:
            t_type = trans.strip().lower() if isinstance(trans, str) else str(trans.get("type", "none") or "none").strip().lower()
            if t_type not in ("none", "cut", "hard_cut", ""):
                t_dur = float(trans.get("duration_sec", 0.5) if isinstance(trans, dict) else 0.5)
                t_dur = min(t_dur, eff_dur * 0.45)

        tl_start = max(0.0, cursor - prev_ov)
        tl_end = tl_start + eff_dur
        spans.append({
            "cfg": c,
            "meta": meta,
            "abs_p": abs_p,
            "tl_start": tl_start,
            "tl_end": tl_end,
            "eff_dur": eff_dur,
            "start_s": start_s,
            "raw_dur": float(raw_d) if (meta.get("media_type") != "photo" and raw_d is not None) else None,
            "speed": speed,
        })
        cursor = tl_end
        prev_ov = t_dur

    total_dur = max(cursor, 0.1)
    n_req = max(2, min(int(num_frames or 8), 16))

    global_cg = tl.get("color_grade")
    global_ca = tl.get("color_adjust")
    global_auto_reframe = tl.get("auto_reframe", None)
    bw_in_sec = max(0.0, float(tl.get("bw_fade_in_sec", 0.0) or 0.0))
    bw_out_sec = max(0.0, float(tl.get("bw_fade_out_sec", 0.0) or 0.0))
    global_bw_style = str(tl.get("bw_style", "cinema") or "cinema").strip().lower()
    color_fades = tl.get("color_fades") or []
    pre_cf = [cf for cf in color_fades if isinstance(cf, dict) and not cf.get("after_subtitles")]
    post_cf = [cf for cf in color_fades if isinstance(cf, dict) and cf.get("after_subtitles")]
    zoom_moments = [z for z in (tl.get("zoom_moments") or []) if isinstance(z, dict)]
    pre_zooms = [z for z in zoom_moments if not z.get("after_subtitles")]
    post_zooms = [z for z in zoom_moments if z.get("after_subtitles")]
    pictures = list(tl.get("pictures") or []) + list(tl.get("image_overlays") or [])
    below_pics = [p for p in pictures if isinstance(p, dict) and str(p.get("z_order", "below_subtitles")).lower() != "above_subtitles"]
    above_pics = [p for p in pictures if isinstance(p, dict) and str(p.get("z_order", "")).lower() == "above_subtitles"]
    broll_items = list(tl.get("b_roll") or []) + list(tl.get("video_overlays") or [])

    # Guarantee at least one storyboard frame lands inside each B-roll, picture, and zoom window
    priority_windows = []
    for item in broll_items + pictures + zoom_moments:
        if isinstance(item, dict) and "start_sec" in item and "end_sec" in item:
            ws, we = float(item.get("start_sec", 0.0) or 0.0), float(item.get("end_sec", 0.0) or 0.0)
            if we > ws and ws < total_dur:
                priority_windows.append((ws, we))
    sample_times = _select_storyboard_times(total_dur, n_req, priority_windows=priority_windows)

    from broll_engine import BRollOverlayManager
    from audio_engine import parse_srt_file
    from studio_platform import MODEL_CACHE_DIR
    below_broll_mgr = BRollOverlayManager(broll_items, pw, ph, global_color_adjust=global_ca, z_filter="below_subtitles")
    above_broll_mgr = BRollOverlayManager(broll_items, pw, ph, global_color_adjust=global_ca, z_filter="above_subtitles")
    subtitle_cues = []
    if tl.get("subtitles_srt") and os.path.exists(str(tl.get("subtitles_srt"))):
        subtitle_cues.extend(parse_srt_file(tl["subtitles_srt"]))
    if tl.get("subtitles_from") and os.path.exists(str(tl.get("subtitles_from"))):
        with open(str(tl["subtitles_from"]), "r", encoding="utf-8-sig") as sf:
            sf_data = json.load(sf)
        sf_cues = sf_data.get("cues", sf_data.get("subtitles", sf_data if isinstance(sf_data, list) else []))
        for sc in sf_cues:
            if isinstance(sc, dict) and sc.get("text"):
                subtitle_cues.append(dict(sc))
    subtitle_cues.extend(list(tl.get("subtitles") or []))

    fade_in_tl_sec = max(0.0, float(tl.get("fade_in_sec", 0.0) or 0.0))
    fade_out_tl_sec = max(0.0, float(tl.get("fade_out_sec", 0.0) or 0.0))

    # Optional pinned Golden Reference tile for Alexandra presets when models/golden_reference_alexandra.jpg exists
    golden_ref_path = os.path.join(MODEL_CACHE_DIR, "golden_reference_alexandra.jpg")
    resolved_preset = str(tl.get("_resolved_preset") or tl.get("preset") or "").lower()
    include_ref_tile = ("alexandra" in resolved_preset) and os.path.isfile(golden_ref_path)

    # Open VideoCapture handles lazily (capped at 2 concurrent decoders to bound 4K RAM)
    caps = {}
    photo_cache = {}
    reframe_traj_cache = {}
    tile_w = 270 if ph >= pw else 360
    tile_h = max(64, int(round(tile_w * (ph / float(max(pw, 1))))))
    total_tiles = n_req + (1 if include_ref_tile else 0)
    cols = min(4, total_tiles)
    rows = int(np.ceil(total_tiles / float(cols)))
    sheet = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    rendered_times = []

    try:
        for i, t_now in enumerate(sample_times):
            # Locate covering clip span
            sp_idx = len(spans) - 1
            sp = spans[sp_idx]
            for cand_i, cand in enumerate(spans):
                if cand["tl_start"] <= t_now <= cand["tl_end"]:
                    sp_idx = cand_i
                    sp = cand
                    break

            c = sp["cfg"]
            meta = sp["meta"]
            local_t = max(0.0, t_now - sp["tl_start"])

            if meta.get("media_type") == "photo":
                pk = (sp["abs_p"], c.get("fit_mode", "smart_crop"))
                if pk not in photo_cache:
                    photo_cache[pk] = render_photo_clip_base_frame(
                        sp["abs_p"], pw, ph, fit_mode=c.get("fit_mode", "smart_crop"), focus_xy=c.get("focus_xy")
                    )
                frm = photo_cache[pk].copy()
            else:
                if sp["abs_p"] not in caps:
                    if len(caps) >= 2:
                        old_k = next(iter(caps))
                        caps.pop(old_k).release()
                    caps[sp["abs_p"]] = cv2.VideoCapture(sp["abs_p"])
                cap = caps[sp["abs_p"]]
                src_fps = float(cap.get(cv2.CAP_PROP_FPS) or meta.get("fps") or 25.0)
                src_total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
                src_t = sp["start_s"] + local_t * sp["speed"]
                f_idx = max(0, min(src_total - 1, int(round(src_t * src_fps))))
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, raw_frm = cap.read()
                if not ok or raw_frm is None:
                    frm = np.zeros((ph, pw, 3), dtype=np.uint8)
                else:
                    eff_focus_xy = c.get("focus_xy")
                    if eff_focus_xy in (None, "auto"):
                        eff_focus_xy = meta.get("auto_focus_xy")
                    rf_cfg = parse_auto_reframe_config(c.get("auto_reframe", global_auto_reframe))
                    if rf_cfg is not None:
                        if sp_idx not in reframe_traj_cache:
                            try:
                                traj, _ = compute_smooth_reframe_trajectory(
                                    sp["abs_p"],
                                    start_sec=sp["start_s"],
                                    duration_sec=sp["raw_dur"],
                                    speed_factor=sp["speed"],
                                    target_fps=target_fps,
                                    cfg=rf_cfg,
                                    use_cache=True,
                                )
                                reframe_traj_cache[sp_idx] = traj
                            except Exception:
                                reframe_traj_cache[sp_idx] = None
                        traj = reframe_traj_cache.get(sp_idx)
                        if traj is not None and len(traj) > 0:
                            t_idx = max(0, min(len(traj) - 1, int(round(local_t * target_fps))))
                            eff_focus_xy = [float(traj[t_idx][0]), float(traj[t_idx][1])]
                    frm = _fit_preview_frame(
                        raw_frm,
                        pw,
                        ph,
                        fit_mode=c.get("fit_mode", "smart_crop"),
                        focus_xy=eff_focus_xy,
                        crop_scale=float(c.get("crop_scale", 1.0) or 1.0),
                    )
                    del raw_frm

            # Per-clip look & B&W fade (inherits global color_adjust and merges per-clip overrides)
            cg = c.get("color_grade", global_cg)
            ca = merge_color_adjust(global_ca, c.get("color_adjust"))
            if cg:
                frm = apply_color_grade(frm, cg)
            if has_active_color_adjust(ca):
                frm = apply_color_adjust(frm, ca, frame_idx=i)
            if c.get("bw_fade"):
                tot_c = max(int(round(sp["eff_dur"] * target_fps)), 2)
                cur_c = min(tot_c - 1, int(round(local_t * target_fps)))
                frm = apply_clip_bw_fade(frm, cur_c, tot_c, target_fps, c.get("bw_fade"))

            # Timeline-level compositing order matched 1:1 with cmd_render:
            # pre_zooms -> pre_cf -> tl_bw -> below_broll -> below_pics -> subtitles -> above_pics -> above_broll -> post_cf -> post_zooms -> black fades
            if pre_zooms:
                frm = apply_zoom_moments(frm, t_now, pre_zooms, default_focus_xy=(0.5, 0.42))
            if pre_cf:
                frm = apply_color_fades(frm, t_now, pre_cf)
            tl_bw = 0.0
            if bw_in_sec > 0.0 and t_now < bw_in_sec:
                u = t_now / bw_in_sec
                tl_bw = max(tl_bw, 1.0 - (u * u * u * (u * (u * 6.0 - 15.0) + 10.0)))
            if bw_out_sec > 0.0 and (total_dur - t_now) < bw_out_sec:
                u = max(0.0, 1.0 - ((total_dur - t_now) / bw_out_sec))
                tl_bw = max(tl_bw, u * u * u * (u * (u * 6.0 - 15.0) + 10.0))
            if tl_bw > 0.002:
                frm = apply_bw_blend(frm, tl_bw, bw_style=global_bw_style)
            if below_broll_mgr:
                frm = below_broll_mgr.composite(frm, t_now, frame_idx=i)

            if below_pics:
                frm = composite_pictures_on_frame(frm, t_now, below_pics)
            if subtitle_cues:
                frm = composite_subtitle_on_frame(
                    frm,
                    t_now,
                    subtitle_cues,
                    default_style=tl.get("subtitle_style", "clean_minimal"),
                    default_position=tl.get("subtitle_position", "bottom"),
                    default_y_pct=tl.get("subtitle_y_pct"),
                    default_font=tl.get("subtitle_font"),
                    default_color=tl.get("subtitle_color"),
                    default_size=tl.get("subtitle_size"),
                    default_max_lines=tl.get("subtitle_max_lines"),
                )
            if above_pics:
                frm = composite_pictures_on_frame(frm, t_now, above_pics)
            if above_broll_mgr:
                frm = above_broll_mgr.composite(frm, t_now, frame_idx=i)
            if post_cf:
                frm = apply_color_fades(frm, t_now, post_cf)
            if post_zooms:
                frm = apply_zoom_moments(frm, t_now, post_zooms, default_focus_xy=(0.5, 0.48))

            fade_gain = 1.0
            if fade_in_tl_sec > 0.0 and t_now < fade_in_tl_sec:
                u = max(0.0, t_now / fade_in_tl_sec)
                fade_gain = min(fade_gain, u * u * u * (u * (u * 6.0 - 15.0) + 10.0))
            if fade_out_tl_sec > 0.0 and (total_dur - t_now) < fade_out_tl_sec:
                u = max(0.0, (total_dur - t_now) / fade_out_tl_sec)
                fade_gain = min(fade_gain, u * u * u * (u * (u * 6.0 - 15.0) + 10.0))
            if fade_gain < 0.999:
                frm = cv2.convertScaleAbs(frm, alpha=float(fade_gain), beta=0)

            th = cv2.resize(frm, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            del frm
            label = f"{t_now:.2f}s | C{sp_idx}"
            tile = _draw_index_tile_header(th, label, has_face=False, is_best_cover=False)
            r, col = i // cols, i % cols
            sheet[r * tile_h:(r + 1) * tile_h, col * tile_w:(col + 1) * tile_w] = tile
            rendered_times.append(round(t_now, 2))

        if include_ref_tile:
            ref_im = cv2.imread(golden_ref_path, cv2.IMREAD_COLOR)
            if ref_im is not None:
                ref_fit = _fit_preview_frame(ref_im, tile_w, tile_h, fit_mode="smart_crop")
                ref_tile = _draw_index_tile_header(ref_fit, "GOLDEN REF", has_face=False, is_best_cover=True)
                idx_ref = len(rendered_times)
                r, col = idx_ref // cols, idx_ref % cols
                sheet[r * tile_h:(r + 1) * tile_h, col * tile_w:(col + 1) * tile_w] = ref_tile
    finally:
        for cap in caps.values():
            cap.release()
        below_broll_mgr.close_all()
        above_broll_mgr.close_all()
        photo_cache.clear()

    out_abs = os.path.abspath(output_jpg_path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    cv2.imwrite(out_abs, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    return {
        "status": "ok",
        "storyboard_path": out_abs.replace("\\", "/"),
        "proxy_resolution": f"{pw}x{ph}",
        "total_duration_sec": round(total_dur, 3),
        "frames_rendered": len(rendered_times),
        "sampled_times_sec": rendered_times,
        "reference_tile_included": include_ref_tile,
    }


# ==============================================================================
# ITEM 4: NATURAL-LANGUAGE-FRIENDLY ATOMIC TIMELINE EDITS (`./studio edit`)
# ==============================================================================

COLOR_QUICK_PRESETS = {
    "warm": {"temperature": 14, "highlights": -10, "shadows": 8, "saturation": 4},
    "cool": {"temperature": -16, "tint": -4, "contrast": 6, "saturation": 0},
    "bright": {"brightness": 10, "shadows": 14, "highlights": -12, "contrast": 4},
    "moody": {"brightness": -6, "contrast": 14, "shadows": -8, "vignette": 24, "saturation": -8},
    "cinema": {"contrast": 10, "highlights": -18, "shadows": 8, "bloom": 14, "vignette": 18, "film_grain": 10},
}


def edit_add_picture(
    tl,
    path,
    start_sec,
    end_sec,
    layout=None,
    x_pct=None,
    y_pct=None,
    width_pct=None,
    max_height_pct=None,
    caption=None,
    animation=None,
    frame_style=None,
    tilt_deg=None,
    dim_background=None,
    ken_burns=None,
    z_order=None,
):
    """Atomically appends a picture overlay to `tl['pictures']` in O(1) time."""
    s0 = max(0.0, float(start_sec))
    s1 = float(end_sec)
    if s1 <= s0:
        raise ValueError(f"end_sec ({s1}) must be > start_sec ({s0}).")

    entry = {
        "path": os.path.abspath(path).replace("\\", "/") if os.path.exists(str(path)) else str(path).replace("\\", "/"),
        "start_sec": round(s0, 3),
        "end_sec": round(s1, 3),
    }
    optional = {
        "layout": layout,
        "x_pct": x_pct,
        "y_pct": y_pct,
        "width_pct": width_pct,
        "max_height_pct": max_height_pct,
        "caption": caption,
        "animation": animation,
        "frame_style": frame_style,
        "tilt_deg": tilt_deg,
        "dim_background": dim_background,
        "ken_burns": ken_burns,
        "z_order": z_order,
    }
    for k, v in optional.items():
        if v is not None:
            entry[k] = v

    pics = list(tl.get("pictures") or [])
    pics.append(entry)
    pics.sort(key=lambda p: float(p.get("start_sec", 0.0)))
    tl["pictures"] = pics
    return {"status": "ok", "action": "add_picture", "picture_count": len(pics), "added": entry}


def edit_add_bw_fade(
    tl,
    start_sec=None,
    end_sec=None,
    mode="to_bw_and_back",
    bw_style="cinema",
    fade_in_sec=None,
    fade_out_sec=None,
    intensity=1.0,
    contrast=None,
    vignette=None,
    hold_after=None,
    after_subtitles=False,
    intro_sec=None,
    outro_sec=None,
):
    """Atomically adds a timed B&W color fade to `tl['color_fades']` or sets intro/outro B&W fades."""
    changes = []
    if intro_sec is not None:
        tl["bw_fade_in_sec"] = round(max(0.0, float(intro_sec)), 3)
        tl["bw_style"] = str(bw_style or "cinema").strip().lower()
        changes.append(f"bw_fade_in_sec={tl['bw_fade_in_sec']}")
    if outro_sec is not None:
        tl["bw_fade_out_sec"] = round(max(0.0, float(outro_sec)), 3)
        tl["bw_style"] = str(bw_style or "cinema").strip().lower()
        changes.append(f"bw_fade_out_sec={tl['bw_fade_out_sec']}")

    added = None
    if start_sec is not None:
        s0 = max(0.0, float(start_sec))
        entry = {
            "start_sec": round(s0, 3),
            "mode": str(mode or "to_bw_and_back").strip().lower(),
            "bw_style": str(bw_style or "cinema").strip().lower(),
        }
        if end_sec is not None:
            s1 = float(end_sec)
            if s1 <= s0:
                raise ValueError(f"end_sec ({s1}) must be > start_sec ({s0}).")
            entry["end_sec"] = round(s1, 3)
        if fade_in_sec is not None:
            entry["fade_in_sec"] = round(max(0.04, float(fade_in_sec)), 3)
        if fade_out_sec is not None:
            entry["fade_out_sec"] = round(max(0.0, float(fade_out_sec)), 3)
        if intensity is not None and abs(float(intensity) - 1.0) > 1e-3:
            entry["intensity"] = round(float(intensity), 3)
        if contrast is not None:
            entry["contrast"] = float(contrast)
        if vignette is not None:
            entry["vignette"] = float(vignette)
        if hold_after is not None:
            entry["hold_after"] = bool(hold_after)
        if after_subtitles:
            entry["after_subtitles"] = True

        fades = list(tl.get("color_fades") or [])
        fades.append(entry)
        fades.sort(key=lambda c: float(c.get("start_sec", 0.0)))
        tl["color_fades"] = fades
        added = entry
        changes.append(f"color_fades[{len(fades)-1}]")

    if not changes:
        raise ValueError("Provide --start (with optional --end) and/or --intro / --outro.")
    return {"status": "ok", "action": "add_bw_fade", "changes": changes, "added": added}


def edit_add_broll(
    tl,
    path,
    start_sec,
    end_sec,
    source_start_sec=0.0,
    speed=1.0,
    layout="fullscreen",
    fit_mode="smart_crop",
    fade_in_sec=0.20,
    fade_out_sec=0.20,
    volume=0.0,
    z_order="below_subtitles",
):
    """Atomically appends a moving video B-roll overlay to `tl['b_roll']` (keeps A-roll audio uninterrupted)."""
    s0 = max(0.0, float(start_sec))
    s1 = float(end_sec)
    if s1 <= s0:
        raise ValueError(f"end_sec ({s1}) must be > start_sec ({s0}).")
    entry = {
        "path": os.path.abspath(path).replace("\\", "/") if os.path.exists(str(path)) else str(path),
        "start_sec": round(s0, 3),
        "end_sec": round(s1, 3),
        "layout": str(layout or "fullscreen").strip().lower(),
    }
    if source_start_sec and float(source_start_sec) > 0.0:
        entry["source_start_sec"] = round(float(source_start_sec), 3)
    if speed is not None and abs(float(speed) - 1.0) > 1e-3:
        entry["speed"] = round(float(speed), 3)
    if fit_mode and str(fit_mode).strip().lower() != "smart_crop":
        entry["fit_mode"] = str(fit_mode).strip().lower()
    if fade_in_sec is not None and abs(float(fade_in_sec) - 0.20) > 1e-3:
        entry["fade_in_sec"] = round(max(0.0, float(fade_in_sec)), 3)
    if fade_out_sec is not None and abs(float(fade_out_sec) - 0.20) > 1e-3:
        entry["fade_out_sec"] = round(max(0.0, float(fade_out_sec)), 3)
    if volume is not None and float(volume) > 0.001:
        entry["volume"] = round(float(volume), 3)
    if z_order and str(z_order).strip().lower() != "below_subtitles":
        entry["z_order"] = str(z_order).strip().lower()

    brolls = list(tl.get("b_roll") or [])
    brolls.append(entry)
    brolls.sort(key=lambda b: float(b.get("start_sec", 0.0)))
    tl["b_roll"] = brolls
    return {"status": "ok", "action": "add_broll", "b_roll_count": len(brolls), "added": entry}


def edit_add_question(tl, start_sec, end_sec, text, y_pct=None, font=None, size=None, mute_voice=None, sfx=None):
    """Atomically adds an on-screen interviewer question to `tl['questions']`."""
    s0 = max(0.0, float(start_sec))
    s1 = float(end_sec)
    if s1 <= s0:
        raise ValueError(f"end_sec ({s1}) must be > start_sec ({s0}).")
    entry = {"start_sec": round(s0, 3), "end_sec": round(s1, 3), "text": str(text).strip()}
    for k, v in (("y_pct", y_pct), ("font", font), ("size", size), ("mute_voice", mute_voice), ("sfx", sfx)):
        if v is not None:
            entry[k] = v
    qs = list(tl.get("questions") or [])
    qs.append(entry)
    qs.sort(key=lambda q: float(q.get("start_sec", 0.0)))
    tl["questions"] = qs
    return {"status": "ok", "action": "add_question", "question_count": len(qs), "added": entry}


def _ripple_shift_words(words, cut_start, cut_end):
    """Shifts and prunes per-word timestamps in sync with a ripple cut [cut_start, cut_end]."""
    if not isinstance(words, list) or not words:
        return words
    cut_dur = cut_end - cut_start
    out = []
    for w in words:
        if not isinstance(w, dict):
            continue
        wa = float(w.get("start_sec", 0.0))
        wb = float(w.get("end_sec", wa))
        if wb <= cut_start:
            out.append(dict(w))
        elif wa >= cut_end:
            nw = dict(w)
            nw["start_sec"] = round(max(0.0, wa - cut_dur), 3)
            nw["end_sec"] = round(max(nw["start_sec"] + 0.02, wb - cut_dur), 3)
            out.append(nw)
        elif wa >= cut_start and wb <= cut_end:
            continue
        elif wa < cut_start and wb > cut_end:
            nw = dict(w)
            nw["end_sec"] = round(max(wa + 0.02, wb - cut_dur), 3)
            out.append(nw)
        elif wa < cut_start:
            if (cut_start - wa) >= 0.03:
                nw = dict(w)
                nw["end_sec"] = round(cut_start, 3)
                out.append(nw)
        else:
            rem = wb - cut_end
            if rem >= 0.03:
                nw = dict(w)
                nw["start_sec"] = round(cut_start, 3)
                nw["end_sec"] = round(cut_start + rem, 3)
                out.append(nw)
    return out


def _ripple_shift_timed_list(items, cut_start, cut_end):
    """Shifts or trims timed overlay/cue dicts (including word-level timestamps) in O(N) when [cut_start, cut_end] is ripple-removed."""
    if not items:
        return items
    cut_dur = cut_end - cut_start
    out = []
    for item in items:
        if not isinstance(item, dict) or "start_sec" not in item:
            out.append(item)
            continue
        a = float(item["start_sec"])
        has_end = ("end_sec" in item and item["end_sec"] is not None)
        b = float(item["end_sec"]) if has_end else (a + float(item.get("duration_sec", 0.0) or 0.0))

        # Completely before cut -> unchanged
        if has_end and b <= cut_start:
            out.append(item)
            continue
        if not has_end and a < cut_start:
            out.append(item)
            continue
        # Completely inside cut -> drop
        if has_end and a >= cut_start and b <= cut_end:
            continue
        # Completely after cut -> shift left by cut_dur
        if a >= cut_end:
            ni = dict(item)
            ni["start_sec"] = round(max(0.0, a - cut_dur), 3)
            if has_end:
                ni["end_sec"] = round(max(ni["start_sec"] + 0.05, b - cut_dur), 3)
            if isinstance(ni.get("words"), list):
                ni["words"] = _ripple_shift_words(ni["words"], cut_start, cut_end)
            out.append(ni)
            continue
        # Partially overlapping cut -> trim cleanly
        ni = dict(item)
        if a < cut_start and has_end and b > cut_end:
            ni["end_sec"] = round(max(a + 0.05, b - cut_dur), 3)
        elif a < cut_start and has_end:
            if (cut_start - a) < 0.08:
                continue
            ni["end_sec"] = round(cut_start, 3)
        else:
            # Starts inside cut, ends after cut
            rem = b - cut_end
            if rem < 0.08:
                continue
            ni["start_sec"] = round(cut_start, 3)
            if has_end:
                ni["end_sec"] = round(cut_start + rem, 3)
        if isinstance(ni.get("words"), list):
            ni["words"] = _ripple_shift_words(ni["words"], cut_start, cut_end)
        out.append(ni)
    return out


def _clip_transition_overlap(clip_cfg, clip_idx, total_clips, tl_dur, prev_ov=0.0):
    if clip_idx >= total_clips - 1:
        return 0.0
    tr = clip_cfg.get("transition_to_next")
    if isinstance(tr, str):
        tr = {"type": tr}
    elif not isinstance(tr, dict):
        return 0.0
    raw_t = str(tr.get("type", "none") or "none").strip().lower()
    if raw_t in ("none", "cut", "hard_cut", ""):
        return 0.0
    def_d = 0.60 if raw_t == "dip_to_black" else (0.65 if raw_t in ("bw_fade", "bw_dissolve") else (0.30 if raw_t.startswith("whip_pan") else 0.50))
    ov = max(0.0, float(tr.get("duration_sec", def_d)))
    return min(ov, max(tl_dur * 0.45, 0.1), max(tl_dur - prev_ov - 0.1, 0.0)) if ov > 0 else 0.0


def edit_ripple_cut_range(tl, cut_start_sec, cut_end_sec, inspect_fn=None):
    """Ripple-removes timeline range [cut_start_sec, cut_end_sec] in O(N) time:
    splits/trims affected clips[] and automatically shifts all downstream subtitles[],
    pictures[], color_fades[], questions[], zoom_moments[], audio_mutes[], and sfx_events[]."""
    c0 = max(0.0, float(cut_start_sec))
    c1 = float(cut_end_sec)
    if c1 <= c0:
        raise ValueError(f"cut_end_sec ({c1}) must be > cut_start_sec ({c0}).")

    clips = tl.get("clips") or []
    if not clips:
        raise ValueError("Timeline has no clips to cut.")

    new_clips = []
    cursor = 0.0
    prev_ov = 0.0
    removed_sec = 0.0

    for idx_c, c in enumerate(clips):
        speed = max(float(c.get("speed", 1.0) or 1.0), 0.1)
        src_start = max(0.0, float(c.get("start_sec", 0.0) or 0.0))
        raw_dur = c.get("duration_sec", None)
        if raw_dur is not None:
            src_dur = float(raw_dur)
        elif inspect_fn and c.get("path") and os.path.exists(str(c["path"])):
            meta = inspect_fn(str(c["path"]), detect_focus=False)
            src_dur = max(float(meta.get("duration_sec", 2.5)) - src_start, 0.2)
        else:
            src_dur = 2.5

        tl_dur = src_dur / speed
        tl_a = max(0.0, cursor - prev_ov)
        tl_b = tl_a + tl_dur
        ov_out = _clip_transition_overlap(c, idx_c, len(clips), tl_dur, prev_ov=prev_ov)
        cursor = tl_b
        prev_ov = ov_out

        # Case 1: completely outside cut
        if tl_b <= c0 or tl_a >= c1:
            new_clips.append(dict(c))
            continue

        # Case 2: completely inside cut -> drop entire clip
        if tl_a >= c0 and tl_b <= c1:
            removed_sec += tl_dur
            continue

        # Case 3: cut is strictly inside this clip -> split into left + right parts
        if tl_a < c0 and tl_b > c1:
            left_tl = c0 - tl_a
            right_tl = tl_b - c1
            removed_sec += (c1 - c0)
            if left_tl >= 0.08:
                left_c = dict(c)
                left_c["duration_sec"] = round(left_tl * speed, 3)
                left_c.pop("transition_to_next", None)
                new_clips.append(left_c)
            if right_tl >= 0.08:
                right_c = dict(c)
                right_c["start_sec"] = round(src_start + (c1 - tl_a) * speed, 3)
                right_c["duration_sec"] = round(right_tl * speed, 3)
                new_clips.append(right_c)
            continue

        # Case 4: cut trims tail of this clip
        if tl_a < c0 < tl_b:
            keep_tl = c0 - tl_a
            removed_sec += (tl_b - c0)
            if keep_tl >= 0.08:
                nc = dict(c)
                nc["duration_sec"] = round(keep_tl * speed, 3)
                new_clips.append(nc)
            continue

        # Case 5: cut trims head of this clip
        if tl_a < c1 < tl_b:
            trim_tl = c1 - tl_a
            keep_tl = tl_b - c1
            removed_sec += trim_tl
            if keep_tl >= 0.08:
                nc = dict(c)
                nc["start_sec"] = round(src_start + trim_tl * speed, 3)
                nc["duration_sec"] = round(keep_tl * speed, 3)
                new_clips.append(nc)

    if not new_clips:
        raise ValueError("Cut range would remove every clip in the timeline.")

    tl["clips"] = new_clips
    for track_key in ("subtitles", "pictures", "image_overlays", "b_roll", "video_overlays", "color_fades", "questions", "zoom_moments", "audio_mutes", "sfx_events"):
        if isinstance(tl.get(track_key), list):
            tl[track_key] = _ripple_shift_timed_list(tl[track_key], c0, c1)

    return {
        "status": "ok",
        "action": "cut_range",
        "cut_range": [round(c0, 3), round(c1, 3)],
        "removed_sec": round(removed_sec, 3),
        "clip_count": len(new_clips),
        "subtitle_count": len(tl.get("subtitles") or []),
    }


def edit_color_adjust(tl, set_pairs=None, quick_preset=None, clip_index=None, reset=False):
    """Atomically updates global or per-clip `color_adjust` sliders without rewriting the whole JSON."""
    target = tl
    scope = "global"
    if clip_index is not None:
        clips = tl.get("clips") or []
        idx = int(clip_index)
        if idx < 0 or idx >= len(clips):
            raise IndexError(f"clip_index {idx} out of range (0..{len(clips)-1}).")
        target = clips[idx]
        scope = f"clips[{idx}]"

    if reset:
        target["color_adjust"] = {}
        return {"status": "ok", "action": "color", "scope": scope, "color_adjust": {}}

    ca = dict(target.get("color_adjust") or {})
    if quick_preset:
        qp = str(quick_preset).strip().lower()
        if qp not in COLOR_QUICK_PRESETS:
            raise ValueError(f"Unknown color preset '{qp}'. Allowed: {sorted(COLOR_QUICK_PRESETS.keys())}")
        ca.update(COLOR_QUICK_PRESETS[qp])

    for pair in (set_pairs or []):
        if "=" not in str(pair):
            continue
        k, v_str = str(pair).split("=", 1)
        k, v_str = k.strip(), v_str.strip()
        try:
            v = float(v_str)
            if v.is_integer():
                v = int(v)
        except ValueError:
            v = v_str
        ca[k] = v

    target["color_adjust"] = ca
    return {"status": "ok", "action": "color", "scope": scope, "color_adjust": ca}


def edit_audio_settings(tl, voice_enhance=None, loudnorm=None, music_path=None, music_volume=None, duck=None):
    """Atomically updates timeline audio settings (voice_enhance, loudnorm, background music)."""
    changes = []
    if voice_enhance is not None:
        ve = str(voice_enhance).strip().lower()
        tl["voice_enhance"] = False if ve in ("false", "none", "off", "0") else ("dji_studio" if ve == "true" else ve)
        changes.append(f"voice_enhance={tl['voice_enhance']}")
    if loudnorm is not None:
        tl["loudnorm"] = str(loudnorm).strip().lower() not in ("false", "0", "off", "no")
        changes.append(f"loudnorm={tl['loudnorm']}")
    if music_path is not None or music_volume is not None or duck is not None:
        acfg = dict(tl.get("audio") or {})
        if music_path is not None:
            acfg["path"] = os.path.abspath(music_path).replace("\\", "/") if os.path.exists(str(music_path)) else str(music_path)
            changes.append("audio.path")
        if music_volume is not None:
            acfg["volume"] = round(float(music_volume), 3)
            changes.append(f"audio.volume={acfg['volume']}")
        if duck is not None:
            acfg["duck_under_video_audio"] = str(duck).strip().lower() not in ("false", "0", "off", "no")
            changes.append(f"audio.duck={acfg['duck_under_video_audio']}")
        tl["audio"] = acfg
    return {"status": "ok", "action": "audio", "changes": changes}


def edit_reframe_settings(tl, mode="track_face", clip_index=None, sample_stride=None):
    """Updates global or per-clip `auto_reframe` setting cleanly via CLI."""
    m = str(mode or "track_face").strip().lower()
    valid = ("track_face", "gentle", "dynamic", "off", "false", "none")
    if m not in valid:
        raise ValueError(f"Unknown reframe mode '{m}'. Allowed: {', '.join(valid)}")

    disable = m in ("off", "false", "none")
    if disable:
        val = False
    elif sample_stride is not None:
        val = {"mode": m, "sample_stride": max(1, min(15, int(sample_stride)))}
    else:
        val = m

    if clip_index is not None:
        clips = tl.get("clips") or []
        idx = int(clip_index)
        if idx < 0 or idx >= len(clips):
            raise IndexError(f"Clip index {idx} out of range (0..{max(len(clips) - 1, 0)})")
        if disable:
            clips[idx].pop("auto_reframe", None)
        else:
            clips[idx]["auto_reframe"] = val
        target = f"clips[{idx}].auto_reframe"
    else:
        if disable:
            tl.pop("auto_reframe", None)
        else:
            tl["auto_reframe"] = val
        target = "auto_reframe"

    return {"status": "ok", "action": "reframe", "target": target, "value": val}


def edit_clip_settings(
    tl,
    clip_index,
    j_cut_sec=None,
    l_cut_sec=None,
    crop_scale=None,
    transition=None,
    transition_dur=None,
    speed=None,
):
    """Atomically updates per-clip timing/framing/transition fields (e.g. j_cut_sec, l_cut_sec, crop_scale)."""
    clips = tl.get("clips") or []
    idx = int(clip_index)
    if idx < 0 or idx >= len(clips):
        raise IndexError(f"Clip index {idx} out of range (0..{max(len(clips) - 1, 0)})")
    clip = clips[idx]
    changes = []

    if j_cut_sec is not None:
        v = max(0.0, float(j_cut_sec))
        if v == 0.0:
            clip.pop("j_cut_sec", None)
        else:
            clip["j_cut_sec"] = round(v, 3)
        changes.append(f"j_cut_sec={round(v, 3)}")
    if l_cut_sec is not None:
        v = max(0.0, float(l_cut_sec))
        if v == 0.0:
            clip.pop("l_cut_sec", None)
        else:
            clip["l_cut_sec"] = round(v, 3)
        changes.append(f"l_cut_sec={round(v, 3)}")
    if crop_scale is not None:
        v = max(1.0, float(crop_scale))
        clip["crop_scale"] = round(v, 3)
        changes.append(f"crop_scale={round(v, 3)}")
    if speed is not None:
        v = max(0.1, float(speed))
        clip["speed"] = round(v, 3)
        changes.append(f"speed={round(v, 3)}")
    if transition is not None:
        t_low = str(transition).strip().lower()
        if t_low in ("none", "cut", "hard_cut", "off"):
            clip.pop("transition_to_next", None)
            changes.append("transition_to_next=none")
        else:
            t_obj = {"type": t_low}
            if transition_dur is not None:
                t_obj["duration_sec"] = round(max(0.1, float(transition_dur)), 2)
            clip["transition_to_next"] = t_obj
            changes.append(f"transition_to_next={t_low}")

    return {"status": "ok", "action": "clip", "clip_index": idx, "changes": changes}


# ==============================================================================
# PHASE 4: TRANSCRIPT-NATIVE EDITING (`cut-phrase`, `zoom-phrase`, `broll-phrase`, `hook-phrase`)
# ==============================================================================

def _norm_ascii_tokens(text):
    """Diacritic-insensitive lowercase word tokenization (NFKD + Romanian folding)."""
    return _normalize_phrase_tokens(text)


def _flatten_timeline_words(tl):
    """Extracts a flat chronological list of {'tok', 'raw', 'start_sec', 'end_sec'} from timeline subtitles[]."""
    cues = tl.get("subtitles") or []
    words = []
    for c in cues:
        if not isinstance(c, dict):
            continue
        c_words = c.get("words")
        if isinstance(c_words, list) and c_words:
            for w in c_words:
                raw = str(w.get("word", "") or "").strip()
                toks = _norm_ascii_tokens(raw)
                if not toks:
                    continue
                ws = float(w.get("start_sec", c.get("start_sec", 0.0)) or 0.0)
                we = float(w.get("end_sec", max(ws + 0.1, float(c.get("end_sec", ws + 0.1) or ws + 0.1))) or (ws + 0.1))
                step = max(we - ws, 0.05) / float(len(toks))
                for ti, tok in enumerate(toks):
                    words.append({
                        "tok": tok,
                        "raw": raw if ti == 0 else "",
                        "start_sec": ws + ti * step,
                        "end_sec": ws + (ti + 1) * step,
                    })
        else:
            raw_txt = str(c.get("text", "") or "").strip()
            flat_pairs = []
            for part in raw_txt.split():
                sub_toks = _norm_ascii_tokens(part)
                for si, tok in enumerate(sub_toks):
                    flat_pairs.append((tok, part if si == 0 else ""))
            if not flat_pairs:
                continue
            cs = float(c.get("start_sec", 0.0) or 0.0)
            ce = float(c.get("end_sec", cs + 0.5) or (cs + 0.5))
            step = max(ce - cs, 0.1) / float(len(flat_pairs))
            for ti, (tok, raw_val) in enumerate(flat_pairs):
                words.append({
                    "tok": tok,
                    "raw": raw_val,
                    "start_sec": cs + ti * step,
                    "end_sec": cs + (ti + 1) * step,
                })
    words.sort(key=lambda w: w["start_sec"])
    return words


def find_phrase_in_timeline(tl, phrase, min_score=0.55, occurrence=1, after_sec=None, before_sec=None):
    """Fuzzy-matches a natural-language spoken phrase against timeline `subtitles[]`
    (diacritic-insensitive Romanian/English), returning exact {'start_sec', 'end_sec', 'matched_text', 'score'}.
    Supports optional `occurrence` (1-based) and `after_sec`/`before_sec` bounds."""
    import difflib
    q_toks = _norm_ascii_tokens(phrase)
    if not q_toks:
        raise ValueError("Phrase must contain at least one word.")
    words = _flatten_timeline_words(tl)
    if after_sec is not None:
        words = [w for w in words if w["end_sec"] >= float(after_sec)]
    if before_sec is not None:
        words = [w for w in words if w["start_sec"] <= float(before_sec)]
    if not words:
        raise ValueError("Timeline contains no subtitles[] in range to search. Run analyze/draft/transcribe first.")

    q_str = " ".join(q_toks)
    q_set = set(q_toks)
    qn = len(q_toks)
    occ_target = max(1, int(occurrence or 1))
    best = None
    best_score = -1.0

    min_w = max(1, qn - 1)
    max_w = min(len(words), qn + 2)
    word_toks = [w["tok"] for w in words]

    # Ultra-fast O(N) exact token-sequence pass (<1ms on 1,000+ words)
    exact_hits = []
    for i in range(0, len(word_toks) - qn + 1):
        if word_toks[i:i + qn] == q_toks:
            exact_hits.append((i, i + qn))
    if exact_hits:
        best = exact_hits[min(occ_target - 1, len(exact_hits) - 1)]
        best_score = 1.03

    # Fuzzy fallback pass: only run SequenceMatcher on windows sharing at least 1 exact token
    def _scan(require_token_hit):
        nonlocal best, best_score
        for i in range(len(words)):
            if require_token_hit and q_set.isdisjoint(word_toks[i:min(len(words), i + max_w)]):
                continue
            for wlen in range(min_w, max_w + 1):
                j = i + wlen
                if j > len(words):
                    break
                cand_toks = word_toks[i:j]
                if require_token_hit and q_set.isdisjoint(cand_toks):
                    continue
                cand_str = " ".join(cand_toks)
                if cand_str == q_str:
                    best_score = 1.03
                    best = (i, j)
                    return
                sm = difflib.SequenceMatcher(None, q_str, cand_str)
                if sm.quick_ratio() * 0.65 + 0.38 <= best_score:
                    continue
                seq_r = sm.ratio()
                overlap = sum(1 for t in q_toks if t in cand_toks) / float(qn)
                score = 0.65 * seq_r + 0.35 * overlap
                if wlen == qn:
                    score += 0.03
                if score > best_score:
                    best_score = score
                    best = (i, j)

    if best is None:
        _scan(require_token_hit=True)
    if best_score < float(min_score):
        _scan(require_token_hit=False)

    if best is None or best_score < float(min_score):
        sample = " | ".join(str(c.get("text", "")) for c in (tl.get("subtitles") or [])[:6])
        raise ValueError(
            f"Phrase '{phrase}' not found in timeline subtitles (best score {best_score:.2f} < {min_score}). "
            f"First cues: {sample}"
        )

    i0, i1 = best
    span = words[i0:i1]
    matched_parts = []
    for idx_w, w in enumerate(span):
        if w["raw"]:
            matched_parts.append(w["raw"])
        elif idx_w == 0:
            matched_parts.append(w["tok"])
    return {
        "start_sec": round(float(span[0]["start_sec"]), 3),
        "end_sec": round(float(span[-1]["end_sec"]), 3),
        "matched_text": " ".join(matched_parts),
        "score": round(min(1.0, float(best_score)), 3),
    }


def _clamp_overlapping_subtitles(cues, min_gap=0.01):
    """Prevents consecutive subtitle cues on the same vertical track from overlapping in time."""
    if not cues or len(cues) < 2:
        return cues
    ordered = [dict(c) if isinstance(c, dict) else c for c in cues]
    ordered.sort(key=lambda c: float(c.get("start_sec", 0.0)) if isinstance(c, dict) else 0.0)
    last_by_track = {}
    for c in ordered:
        if not isinstance(c, dict) or "start_sec" not in c or "end_sec" not in c:
            continue
        track_key = c.get("y_pct")
        prev = last_by_track.get(track_key)
        cur_s = float(c["start_sec"])
        if prev is not None:
            prev_s = float(prev["start_sec"])
            prev_e = float(prev["end_sec"])
            limit = cur_s - float(min_gap)
            if prev_e > limit:
                prev["end_sec"] = round(max(prev_s + 0.05, limit), 3)
                if prev["end_sec"] > cur_s:
                    c["start_sec"] = round(prev["end_sec"] + float(min_gap), 3)
                    if float(c["end_sec"]) <= float(c["start_sec"]):
                        c["end_sec"] = round(float(c["start_sec"]) + 0.05, 3)
        last_by_track[track_key] = c
    return ordered


def _shift_timed_list_forward(items, delta_sec):
    """Shifts all timed overlay/cue dicts forward by +delta_sec."""
    if not items or delta_sec <= 0.0:
        return items
    out = []
    for item in items:
        if not isinstance(item, dict) or "start_sec" not in item:
            out.append(item)
            continue
        ni = dict(item)
        ni["start_sec"] = round(float(ni["start_sec"]) + delta_sec, 3)
        if "end_sec" in ni and ni["end_sec"] is not None:
            ni["end_sec"] = round(float(ni["end_sec"]) + delta_sec, 3)
        if isinstance(ni.get("words"), list):
            ni["words"] = [
                {
                    **w,
                    "start_sec": round(float(w.get("start_sec", 0.0)) + delta_sec, 3),
                    "end_sec": round(float(w.get("end_sec", 0.0)) + delta_sec, 3),
                }
                for w in ni["words"]
            ]
        out.append(ni)
    return out


def edit_cut_phrase(tl, phrase, pad_sec=0.05, inspect_fn=None):
    """Transcript-native ripple cut: finds spoken `phrase` in subtitles[] and ripple-removes it."""
    m = find_phrase_in_timeline(tl, phrase)
    c0 = max(0.0, round(m["start_sec"] - max(0.0, float(pad_sec or 0.0)), 3))
    c1 = round(m["end_sec"] + max(0.0, float(pad_sec or 0.0)), 3)
    res = edit_ripple_cut_range(tl, c0, c1, inspect_fn=inspect_fn)
    res["action"] = "cut_phrase"
    res["matched_phrase"] = m
    return res


def edit_zoom_phrase(tl, phrase, scale=1.28, mode="smooth"):
    """Transcript-native punch-in zoom: attaches a `zoom_moments` entry over the exact spoken phrase."""
    m = find_phrase_in_timeline(tl, phrase)
    entry = {
        "start_sec": m["start_sec"],
        "end_sec": max(m["end_sec"], round(m["start_sec"] + 0.35, 3)),
        "scale": round(max(1.05, min(2.0, float(scale or 1.28))), 3),
        "mode": str(mode or "smooth").strip().lower(),
    }
    zm = list(tl.get("zoom_moments") or [])
    zm.append(entry)
    zm.sort(key=lambda z: float(z.get("start_sec", 0.0)))
    tl["zoom_moments"] = zm
    return {"status": "ok", "action": "zoom_phrase", "matched_phrase": m, "added": entry, "zoom_count": len(zm)}


def edit_broll_phrase(
    tl,
    phrase,
    path,
    layout="fullscreen",
    source_start_sec=0.0,
    speed=1.0,
    volume=0.0,
    fade_in_sec=0.20,
    fade_out_sec=0.20,
):
    """Transcript-native B-roll cutaway: overlays moving video B-roll synced to the exact spoken phrase."""
    m = find_phrase_in_timeline(tl, phrase)
    end_s = max(m["end_sec"], round(m["start_sec"] + 0.50, 3))
    res = edit_add_broll(
        tl,
        path=path,
        start_sec=m["start_sec"],
        end_sec=end_s,
        source_start_sec=source_start_sec,
        speed=speed,
        layout=layout,
        fade_in_sec=fade_in_sec,
        fade_out_sec=fade_out_sec,
        volume=volume,
    )
    res["action"] = "broll_phrase"
    res["matched_phrase"] = m
    return res


def edit_hook_phrase(tl, phrase, pad_sec=0.12, transition="dip_to_black", inspect_fn=None):
    """Transcript-native viral Reel hook: copies the clip segment speaking `phrase` to the very start
    of the timeline (t=0.0) and cleanly shifts all downstream overlays & subtitles forward."""
    m = find_phrase_in_timeline(tl, phrase)
    h0 = max(0.0, m["start_sec"] - max(0.0, float(pad_sec or 0.0)))
    h1 = m["end_sec"] + max(0.0, float(pad_sec or 0.0))
    clips = tl.get("clips") or []
    if not clips:
        raise ValueError("Timeline has no clips.")

    # Locate the clip covering the midpoint of [h0, h1] (accounting for transition overlaps)
    mid = 0.5 * (h0 + h1)
    cursor = 0.0
    prev_ov = 0.0
    target_clip = None
    target_tl_a = 0.0
    target_tl_b = 0.0
    for idx_c, c in enumerate(clips):
        speed = max(float(c.get("speed", 1.0) or 1.0), 0.1)
        src_start = max(0.0, float(c.get("start_sec", 0.0) or 0.0))
        raw_dur = c.get("duration_sec", None)
        if raw_dur is not None:
            src_dur = float(raw_dur)
        elif inspect_fn and c.get("path") and os.path.exists(str(c["path"])):
            meta = inspect_fn(str(c["path"]), detect_focus=False)
            src_dur = max(float(meta.get("duration_sec", 2.5)) - src_start, 0.2)
        else:
            src_dur = 2.5
        tl_dur = src_dur / speed
        tl_a = max(0.0, cursor - prev_ov)
        tl_b = tl_a + tl_dur
        ov_out = _clip_transition_overlap(c, idx_c, len(clips), tl_dur, prev_ov=prev_ov)
        cursor = tl_b
        prev_ov = ov_out
        if tl_a <= mid <= tl_b:
            target_clip = c
            target_tl_a, target_tl_b = tl_a, tl_b
            break

    if target_clip is None:
        target_clip = clips[0]
        target_tl_a, target_tl_b = 0.0, max(h1, 1.0)

    speed = max(float(target_clip.get("speed", 1.0) or 1.0), 0.1)
    clamped_a = max(target_tl_a, h0)
    clamped_b = min(target_tl_b, max(clamped_a + 0.4, h1))
    hook_tl_dur = max(0.4, clamped_b - clamped_a)

    hook_clip = dict(target_clip)
    hook_clip["start_sec"] = round(float(target_clip.get("start_sec", 0.0) or 0.0) + (clamped_a - target_tl_a) * speed, 3)
    hook_clip["duration_sec"] = round(hook_tl_dur * speed, 3)
    hook_clip["crop_scale"] = max(float(target_clip.get("crop_scale", 1.0) or 1.0), 1.18)
    if transition and str(transition).lower() not in ("none", "cut"):
        trans_dur = min(0.32, hook_tl_dur * 0.35)
        hook_clip["transition_to_next"] = {"type": str(transition).lower(), "duration_sec": round(trans_dur, 2)}
        shift_delta = max(0.2, hook_tl_dur - trans_dur)
    else:
        hook_clip.pop("transition_to_next", None)
        shift_delta = hook_tl_dur

    # Clone subtitles that fall inside the hook window onto [0.0 .. hook_tl_dur]
    hook_subs = []
    for sc in (tl.get("subtitles") or []):
        if not isinstance(sc, dict):
            continue
        sa = float(sc.get("start_sec", 0.0) or 0.0)
        sb = float(sc.get("end_sec", 0.0) or 0.0)
        if sb > clamped_a and sa < clamped_b:
            ns = dict(sc)
            ns["start_sec"] = round(max(0.0, sa - clamped_a), 3)
            ns["end_sec"] = round(min(hook_tl_dur, sb - clamped_a), 3)
            if isinstance(sc.get("words"), list):
                hw = []
                for w_obj in sc["words"]:
                    if not isinstance(w_obj, dict):
                        continue
                    wa = float(w_obj.get("start_sec", sa))
                    wb = float(w_obj.get("end_sec", sb))
                    if wb <= clamped_a or wa >= clamped_b:
                        continue
                    nw = dict(w_obj)
                    nw["start_sec"] = round(max(0.0, wa - clamped_a), 3)
                    nw["end_sec"] = round(min(hook_tl_dur, max(nw["start_sec"] + 0.02, wb - clamped_a)), 3)
                    hw.append(nw)
                ns["words"] = hw
            if ns["end_sec"] > ns["start_sec"] + 0.05:
                hook_subs.append(ns)

    # Shift all existing timed tracks forward by shift_delta
    for track_key in ("subtitles", "pictures", "image_overlays", "b_roll", "video_overlays", "color_fades", "questions", "zoom_moments", "audio_mutes", "sfx_events"):
        if isinstance(tl.get(track_key), list):
            tl[track_key] = _shift_timed_list_forward(tl[track_key], shift_delta)

    if hook_subs:
        tl["subtitles"] = _clamp_overlapping_subtitles(hook_subs + list(tl.get("subtitles") or []))
    elif isinstance(tl.get("subtitles"), list):
        tl["subtitles"] = _clamp_overlapping_subtitles(tl["subtitles"])
    tl["clips"] = [hook_clip] + list(clips)

    return {
        "status": "ok",
        "action": "hook_phrase",
        "matched_phrase": m,
        "hook_duration_sec": round(hook_tl_dur, 3),
        "shifted_downstream_sec": round(shift_delta, 3),
        "clip_count": len(tl["clips"]),
    }


def _op_get(op, *keys, default=None):
    """Returns the first present non-None key from `op` (supports CLI kebab/snake aliases)."""
    for k in keys:
        if k in op and op[k] is not None:
            return op[k]
    return default


def edit_batch(tl, ops, inspect_fn=None):
    """Applies a list of `{action, ...}` edit operations in one Python process.

    Executes atomically on a deep copy of `tl` and commits changes back to `tl`
    only if every operation succeeds.
    """
    import copy

    if not isinstance(ops, (list, tuple)) or len(ops) == 0:
        raise ValueError("ops must be a non-empty list of {action, ...} objects.")

    working = copy.deepcopy(tl)
    results = []

    for idx, raw_op in enumerate(ops):
        if not isinstance(raw_op, dict) or not raw_op.get("action"):
            raise ValueError(f"batch op[{idx}] must be an object with an 'action' field.")
        action = str(raw_op["action"]).strip().lower().replace("_", "-")
        try:
            if action == "add-picture":
                r = edit_add_picture(
                    working,
                    path=_op_get(raw_op, "path"),
                    start_sec=_op_get(raw_op, "start_sec", "start"),
                    end_sec=_op_get(raw_op, "end_sec", "end"),
                    layout=_op_get(raw_op, "layout"),
                    x_pct=_op_get(raw_op, "x_pct"),
                    y_pct=_op_get(raw_op, "y_pct"),
                    width_pct=_op_get(raw_op, "width_pct"),
                    max_height_pct=_op_get(raw_op, "max_height_pct"),
                    caption=_op_get(raw_op, "caption"),
                    animation=_op_get(raw_op, "animation"),
                    frame_style=_op_get(raw_op, "frame_style"),
                    tilt_deg=_op_get(raw_op, "tilt_deg", "tilt"),
                    dim_background=_op_get(raw_op, "dim_background"),
                    ken_burns=_op_get(raw_op, "ken_burns"),
                    z_order=_op_get(raw_op, "z_order"),
                )
            elif action == "add-broll":
                r = edit_add_broll(
                    working,
                    path=_op_get(raw_op, "path"),
                    start_sec=_op_get(raw_op, "start_sec", "start"),
                    end_sec=_op_get(raw_op, "end_sec", "end"),
                    source_start_sec=_op_get(raw_op, "source_start_sec", "source_start", default=0.0),
                    speed=_op_get(raw_op, "speed", default=1.0),
                    layout=_op_get(raw_op, "layout", default="fullscreen"),
                    fit_mode=_op_get(raw_op, "fit_mode", default="smart_crop"),
                    fade_in_sec=_op_get(raw_op, "fade_in_sec", "fade_in", default=0.20),
                    fade_out_sec=_op_get(raw_op, "fade_out_sec", "fade_out", default=0.20),
                    volume=_op_get(raw_op, "volume", default=0.0),
                    z_order=_op_get(raw_op, "z_order", default="below_subtitles"),
                )
            elif action == "add-bw-fade":
                r = edit_add_bw_fade(
                    working,
                    start_sec=_op_get(raw_op, "start_sec", "start"),
                    end_sec=_op_get(raw_op, "end_sec", "end"),
                    mode=_op_get(raw_op, "mode", default="to_bw_and_back"),
                    bw_style=_op_get(raw_op, "bw_style", "style", default="cinema"),
                    fade_in_sec=_op_get(raw_op, "fade_in_sec", "fade_in"),
                    fade_out_sec=_op_get(raw_op, "fade_out_sec", "fade_out"),
                    intensity=_op_get(raw_op, "intensity", default=1.0),
                    contrast=_op_get(raw_op, "contrast"),
                    vignette=_op_get(raw_op, "vignette"),
                    hold_after=_op_get(raw_op, "hold_after"),
                    after_subtitles=bool(_op_get(raw_op, "after_subtitles", default=False)),
                    intro_sec=_op_get(raw_op, "intro_sec", "intro"),
                    outro_sec=_op_get(raw_op, "outro_sec", "outro"),
                )
            elif action == "add-question":
                r = edit_add_question(
                    working,
                    start_sec=_op_get(raw_op, "start_sec", "start"),
                    end_sec=_op_get(raw_op, "end_sec", "end"),
                    text=_op_get(raw_op, "text"),
                    y_pct=_op_get(raw_op, "y_pct"),
                    font=_op_get(raw_op, "font"),
                    size=_op_get(raw_op, "size"),
                    mute_voice=_op_get(raw_op, "mute_voice"),
                    sfx=_op_get(raw_op, "sfx"),
                )
            elif action == "cut-range":
                r = edit_ripple_cut_range(
                    working,
                    cut_start_sec=_op_get(raw_op, "cut_start_sec", "start_sec", "start"),
                    cut_end_sec=_op_get(raw_op, "cut_end_sec", "end_sec", "end"),
                    inspect_fn=inspect_fn,
                )
            elif action == "cut-phrase":
                r = edit_cut_phrase(
                    working,
                    phrase=_op_get(raw_op, "phrase"),
                    pad_sec=_op_get(raw_op, "pad_sec", "pad", default=0.05),
                    inspect_fn=inspect_fn,
                )
            elif action == "zoom-phrase":
                r = edit_zoom_phrase(
                    working,
                    phrase=_op_get(raw_op, "phrase"),
                    scale=_op_get(raw_op, "scale", default=1.28),
                    mode=_op_get(raw_op, "mode", default="smooth"),
                )
            elif action == "broll-phrase":
                r = edit_broll_phrase(
                    working,
                    phrase=_op_get(raw_op, "phrase"),
                    path=_op_get(raw_op, "path"),
                    layout=_op_get(raw_op, "layout", default="fullscreen"),
                    source_start_sec=_op_get(raw_op, "source_start_sec", "source_start", default=0.0),
                    speed=_op_get(raw_op, "speed", default=1.0),
                    volume=_op_get(raw_op, "volume", default=0.0),
                    fade_in_sec=_op_get(raw_op, "fade_in_sec", "fade_in", default=0.20),
                    fade_out_sec=_op_get(raw_op, "fade_out_sec", "fade_out", default=0.20),
                )
            elif action == "hook-phrase":
                r = edit_hook_phrase(
                    working,
                    phrase=_op_get(raw_op, "phrase"),
                    pad_sec=_op_get(raw_op, "pad_sec", "pad", default=0.12),
                    transition=_op_get(raw_op, "transition", default="dip_to_black"),
                    inspect_fn=inspect_fn,
                )
            elif action == "color":
                raw_set = _op_get(raw_op, "set_pairs", "set")
                if isinstance(raw_set, dict):
                    raw_set = [f"{k}={v}" for k, v in raw_set.items()]
                r = edit_color_adjust(
                    working,
                    set_pairs=raw_set,
                    quick_preset=_op_get(raw_op, "quick_preset"),
                    clip_index=_op_get(raw_op, "clip_index", "clip"),
                    reset=bool(_op_get(raw_op, "reset", default=False)),
                )
            elif action == "reframe":
                r = edit_reframe_settings(
                    working,
                    mode=_op_get(raw_op, "mode", default="track_face"),
                    clip_index=_op_get(raw_op, "clip_index", "clip"),
                    sample_stride=_op_get(raw_op, "sample_stride", "stride"),
                )
            elif action == "clip":
                clip_idx = _op_get(raw_op, "clip_index", "index")
                if clip_idx is None:
                    raise ValueError("clip action requires 'clip_index' (or 'index').")
                r = edit_clip_settings(
                    working,
                    clip_index=clip_idx,
                    j_cut_sec=_op_get(raw_op, "j_cut_sec", "j_cut"),
                    l_cut_sec=_op_get(raw_op, "l_cut_sec", "l_cut"),
                    crop_scale=_op_get(raw_op, "crop_scale"),
                    transition=_op_get(raw_op, "transition"),
                    transition_dur=_op_get(raw_op, "transition_dur", "transition_duration"),
                    speed=_op_get(raw_op, "speed"),
                )
            elif action == "audio":
                r = edit_audio_settings(
                    working,
                    voice_enhance=_op_get(raw_op, "voice_enhance", "voice"),
                    loudnorm=_op_get(raw_op, "loudnorm"),
                    music_path=_op_get(raw_op, "music_path", "music"),
                    music_volume=_op_get(raw_op, "music_volume"),
                    duck=_op_get(raw_op, "duck"),
                )
            else:
                raise ValueError(f"Unknown edit action '{action}'")
        except Exception as exc:
            raise type(exc)(f"batch op[{idx}] ({action}) failed: {exc}") from exc
        results.append(r)

    tl.clear()
    tl.update(working)
    return {
        "status": "ok",
        "action": "batch",
        "ops_count": len(results),
        "results": results,
    }


# ==============================================================================
# ITEM 5: UNIVERSAL SELF-DESCRIBING SCHEMA (`./studio schema`)
# ==============================================================================

def build_studio_schema(presets_dict=None, as_text=False):
    """Generates a single ~350-token self-describing cheat sheet of the entire studio
    for any LLM (Gemini, Claude, GPT, Ollama/Qwen) without reading multiple docs."""
    from transitions_and_fx import (
        BW_STYLES,
        PICTURE_LAYOUT_PRESETS,
        PRO_TRANSITION_TYPES,
        SUBTITLE_STYLES,
    )

    presets = sorted(presets_dict.keys()) if isinstance(presets_dict, dict) else [
        "alexandra_golden_slate", "alexandra_reel", "alexandra_cinema_window", "sony_cinema_reel", "sony_4k_master"
    ]
    schema = {
        "studio": "local-ai-video-studio",
        "workflow": [
            "0. reel -i <clip> [--stop-at storyboard]",
            "1. analyze -i <path> --visual -o an.json",
            "2. draft -a an.json -p <preset> -o tl.json",
            "3. edit <batch|add-*|cut-range|*-phrase|reframe|clip|color|audio> -t tl.json",
            "4. check -t tl.json --strict && storyboard -t tl.json",
            "5. render -t tl.json [--preview|--cover] | export-otio",
        ],
        "presets": presets,
        "resolutions": ["9:16", "9:16_4k", "4:5", "1:1", "16:9", "4k", "source"],
        "transitions": list(PRO_TRANSITION_TYPES),
        "bw_styles": list(BW_STYLES),
        "bw_modes": ["color_to_bw", "bw_to_color", "to_bw_and_back", "full"],
        "picture_layouts": sorted(PICTURE_LAYOUT_PRESETS.keys()),
        "picture_anims": ["pop_in", "fade", "slide_down", "slide_up", "slide_left", "slide_right", "zoom_in"],
        "color_presets": sorted(COLOR_QUICK_PRESETS.keys()),
        "subtitle_styles": list(SUBTITLE_STYLES),
        "voice_enhance": ["ai_studio", "voice_isolation", "dji_studio", "subtle"],
        "extras": "batch, b_roll, j_cut, l_cut, auto_reframe",
    }
    if not as_text:
        return schema

    lines = [
        "LOCAL AI VIDEO STUDIO — CHEAT SHEET",
        "Workflow:",
        *[f"  {w}" for w in schema["workflow"]],
        f"Presets: {', '.join(schema['presets'])}",
        f"Transitions: {', '.join(schema['transitions'])}",
        f"B&W: {', '.join(schema['bw_styles'])} | Modes: {', '.join(schema['bw_modes'])}",
        f"Layouts: {', '.join(schema['picture_layouts'])}",
        f"Anims: {', '.join(schema['picture_anims'])}",
        f"Color: {', '.join(schema['color_presets'])} | Voice: {', '.join(schema['voice_enhance'])}",
        "Flags: batch --ops <json|file|-> | *-phrase --phrase | reframe -m <mode> | clip -i <n> [--j-cut]",
    ]
    return "\n".join(lines)
