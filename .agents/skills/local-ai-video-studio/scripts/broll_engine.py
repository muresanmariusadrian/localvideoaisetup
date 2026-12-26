"""
Multi-Track Video B-Roll Overlay Engine (Streaming O(1)-Frame Memory)
=====================================================================
Composites moving video B-roll cutaways (fullscreen, split_top, top_card, PiP corners)
on top of A-roll talking-head clips while keeping A-roll dialogue uninterrupted.

Memory & Performance Design:
- Strictly streaming: opens each B-roll clip lazily when `t_sec` enters [start_sec, end_sec]
  and immediately releases its VideoCapture when `t_sec > end_sec`.
- Peak extra RAM: 1 active decoded frame (~6 MB at 1080p) + cached small ROI alpha mask.
- ROI-only blending for non-fullscreen layouts (avoids full-frame copies/blends).
"""

import os
import cv2
import numpy as np

from media_ingest import inspect_media
from transitions_and_fx import (
    apply_color_adjust,
    fast_blend_bgr,
    has_active_color_adjust,
    smootherstep,
)

BROLL_LAYOUTS = (
    "fullscreen",
    "pip_top_right",
    "pip_top_left",
    "pip_bottom_right",
    "pip_bottom_left",
    "split_top",
    "top_card",
)


def _fit_broll_frame(frame_bgr, box_w, box_h, fit_mode="smart_crop", focus_xy=None):
    """Fits a decoded B-roll frame into (box_w, box_h) cleanly with Lanczos/Area scaling."""
    fh, fw = frame_bgr.shape[:2]
    if fh == box_h and fw == box_w:
        return frame_bgr

    fm = str(fit_mode or "smart_crop").strip().lower()
    if fm == "contain":
        scale = min(box_w / float(max(fw, 1)), box_h / float(max(fh, 1)))
        nw = max(2, int(round(fw * scale)))
        nh = max(2, int(round(fh * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=interp)
        canvas = np.zeros((box_h, box_w, 3), dtype=np.uint8)
        x0 = (box_w - nw) // 2
        y0 = (box_h - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = resized
        return canvas

    # Default: smart_crop (fill box preserving aspect ratio, centered on focus_xy)
    fx, fy = (0.5, 0.45)
    if isinstance(focus_xy, (list, tuple)) and len(focus_xy) == 2:
        fx = float(np.clip(focus_xy[0], 0.05, 0.95))
        fy = float(np.clip(focus_xy[1], 0.05, 0.95))

    target_ar = box_w / float(max(box_h, 1))
    src_ar = fw / float(max(fh, 1))
    if src_ar > target_ar:
        crop_h = fh
        crop_w = max(2, int(round(fh * target_ar)))
    else:
        crop_w = fw
        crop_h = max(2, int(round(fw / max(target_ar, 1e-6))))

    cx = int(round(fx * fw))
    cy = int(round(fy * fh))
    x0 = max(0, min(fw - crop_w, cx - crop_w // 2))
    y0 = max(0, min(fh - crop_h, cy - crop_h // 2))
    cropped = frame_bgr[y0:y0 + crop_h, x0:x0 + crop_w]
    interp = cv2.INTER_AREA if (box_w < crop_w or box_h < crop_h) else cv2.INTER_LINEAR
    return cv2.resize(cropped, (box_w, box_h), interpolation=interp)


def compute_broll_box(layout, frame_w, frame_h, cfg=None):
    """Computes (x0, y0, box_w, box_h, corner_radius_px, border_px) for a B-roll layout."""
    cfg = cfg or {}
    ly = str(layout or "fullscreen").strip().lower()
    margin_x = max(16, int(round(frame_w * 0.045)))
    margin_y = max(16, int(round(frame_h * 0.045)))

    if ly == "fullscreen":
        return 0, 0, frame_w, frame_h, 0, 0
    if ly == "split_top":
        bh = max(4, (frame_h // 2) & ~1)
        return 0, 0, frame_w, bh, 0, int(cfg.get("border_px", 0) or 0)
    if ly == "top_card":
        bw = max(64, int(round(frame_w * float(cfg.get("width_pct", 84) or 84) / 100.0)))
        bh = max(64, int(round(frame_h * float(cfg.get("max_height_pct", 38) or 38) / 100.0)))
        x0 = (frame_w - bw) // 2
        y0 = max(margin_y, int(round(frame_h * float(cfg.get("y_pct", 24) or 24) / 100.0)) - bh // 2)
        y0 = max(0, min(frame_h - bh, y0))
        cr = int(cfg.get("corner_radius", max(14, int(round(min(bw, bh) * 0.05)))))
        bp = int(cfg.get("border_px", 3))
        return x0, y0, bw, bh, cr, bp

    # PiP corner presets
    w_pct = float(cfg.get("width_pct", 36) or 36) / 100.0
    bw = max(64, min(frame_w - 2 * margin_x, int(round(frame_w * w_pct))))
    bh = max(64, min(frame_h - 2 * margin_y, int(round(bw * (16.0 / 9.0) if frame_h > frame_w else bw * (9.0 / 16.0)))))
    bh = min(bh, int(round(frame_h * 0.42)))
    if ly == "pip_top_left":
        x0, y0 = margin_x, int(round(frame_h * 0.08))
    elif ly == "pip_bottom_left":
        x0, y0 = margin_x, frame_h - bh - int(round(frame_h * 0.12))
    elif ly == "pip_bottom_right":
        x0, y0 = frame_w - bw - margin_x, frame_h - bh - int(round(frame_h * 0.12))
    else:  # pip_top_right (default PiP)
        x0, y0 = frame_w - bw - margin_x, int(round(frame_h * 0.08))

    x0 = max(0, min(frame_w - bw, x0))
    y0 = max(0, min(frame_h - bh, y0))
    cr = int(cfg.get("corner_radius", max(12, int(round(min(bw, bh) * 0.06)))))
    bp = int(cfg.get("border_px", 3))
    return x0, y0, bw, bh, cr, bp


def _build_rounded_mask_f32(w, h, radius):
    """Builds a smooth anti-aliased float32 [0..1] rounded-rectangle alpha mask."""
    if radius <= 1:
        return np.ones((h, w), dtype=np.float32)
    r = min(int(radius), min(w, h) // 2)
    # 2x supersampled mask for crisp corners
    sw, sh, sr = w * 2, h * 2, r * 2
    m = np.zeros((sh, sw), dtype=np.uint8)
    cv2.rectangle(m, (sr, 0), (sw - sr, sh), 255, -1)
    cv2.rectangle(m, (0, sr), (sw, sh - sr), 255, -1)
    cv2.circle(m, (sr, sr), sr, 255, -1)
    cv2.circle(m, (sw - sr - 1, sr), sr, 255, -1)
    cv2.circle(m, (sr, sh - sr - 1), sr, 255, -1)
    cv2.circle(m, (sw - sr - 1, sh - sr - 1), sr, 255, -1)
    down = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    return (down.astype(np.float32) * (1.0 / 255.0))


def compute_broll_audio_segments(broll_items):
    """Extracts audio segment specs for any B-roll overlay with volume > 0.001."""
    segs = []
    for idx, item in enumerate(broll_items or []):
        if not isinstance(item, dict):
            continue
        vol = float(item.get("volume", 0.0) or 0.0)
        if vol <= 0.001 or bool(item.get("mute", False)):
            continue
        path = str(item.get("path", "") or "").strip()
        if not path or not os.path.exists(path):
            continue
        s0 = max(0.0, float(item.get("start_sec", 0.0) or 0.0))
        s1 = float(item.get("end_sec", s0) or s0)
        dur = s1 - s0
        if dur <= 0.05:
            continue
        spd = max(0.5, min(2.0, float(item.get("speed", 1.0) or 1.0)))
        src_start = max(0.0, float(item.get("source_start_sec", 0.0) or 0.0))
        meta = inspect_media(path, detect_focus=False)
        if not meta.get("has_audio"):
            continue
        segs.append({
            "clip_index": f"broll_{idx + 1}",
            "source_path": path,
            "source_start_sec": src_start,
            "source_duration_sec": dur * spd,
            "speed_factor": spd,
            "timeline_start_sec": s0,
            "timeline_dur_sec": dur,
            "fade_in_sec": max(0.04, float(item.get("fade_in_sec", 0.20) or 0.20)),
            "fade_out_sec": max(0.04, float(item.get("fade_out_sec", 0.20) or 0.20)),
            "volume": vol,
            "mute": False,
            "is_broll": True,
        })
    return segs


class _ActiveBRollStream:
    """Lazy single-item video stream that holds at most 1 decoded frame in RAM."""

    def __init__(self, cfg, frame_w, frame_h, global_color_adjust=None):
        self.cfg = cfg
        self.path = str(cfg.get("path", "")).strip()
        self.start_sec = max(0.0, float(cfg.get("start_sec", 0.0) or 0.0))
        self.end_sec = float(cfg.get("end_sec", self.start_sec) or self.start_sec)
        self.source_start_sec = max(0.0, float(cfg.get("source_start_sec", 0.0) or 0.0))
        self.speed = max(0.1, float(cfg.get("speed", 1.0) or 1.0))
        self.layout = str(cfg.get("layout", "fullscreen") or "fullscreen").strip().lower()
        self.fit_mode = str(cfg.get("fit_mode", "smart_crop") or "smart_crop").strip().lower()
        self.focus_xy = cfg.get("focus_xy", None)
        self.fade_in_sec = max(0.0, float(cfg.get("fade_in_sec", 0.20) if cfg.get("fade_in_sec") is not None else 0.20))
        self.fade_out_sec = max(0.0, float(cfg.get("fade_out_sec", 0.20) if cfg.get("fade_out_sec") is not None else 0.20))
        self.color_adjust = cfg.get("color_adjust", global_color_adjust)
        self.z_order = str(cfg.get("z_order", "below_subtitles") or "below_subtitles").strip().lower()

        self.x0, self.y0, self.box_w, self.box_h, self.corner_radius, self.border_px = compute_broll_box(
            self.layout, frame_w, frame_h, cfg
        )
        self.base_mask = None
        if self.layout != "fullscreen" or self.corner_radius > 0:
            self.base_mask = _build_rounded_mask_f32(self.box_w, self.box_h, self.corner_radius)

        self._cap = None
        self._src_fps = 25.0
        self._src_total = 1
        self._last_src_idx = -1
        self._last_fitted = None
        self._closed_permanently = False

    def _open(self):
        if self._cap is not None or self._closed_permanently:
            return
        if not self.path or not os.path.exists(self.path):
            self._closed_permanently = True
            return
        open_path = self.path
        try:
            meta = inspect_media(self.path, detect_focus=False)
            if meta.get("is_hdr"):
                import hashlib
                from media_ingest import normalize_video_clip
                from studio_platform import MODEL_CACHE_DIR
                st = os.stat(self.path)
                target_fps = int(round(meta.get("fps") or 25))
                sig = (
                    f"broll_hdr|{os.path.abspath(self.path)}|{st.st_size}|{int(st.st_mtime)}|"
                    f"{self.box_w}x{self.box_h}|{self.fit_mode}|{self.focus_xy}|{target_fps}"
                )
                h_key = hashlib.md5(sig.encode("utf-8")).hexdigest()[:16]
                norm_dir = os.path.join(MODEL_CACHE_DIR, "norm_clips")
                os.makedirs(norm_dir, exist_ok=True)
                sdr_path = os.path.join(norm_dir, f"broll_sdr_{h_key}.mp4")
                open_path = normalize_video_clip(
                    self.path,
                    sdr_path,
                    self.box_w,
                    self.box_h,
                    target_fps=target_fps,
                    fit_mode=self.fit_mode,
                    focus_xy=self.focus_xy,
                )
        except Exception:
            open_path = self.path
        cap = cv2.VideoCapture(open_path)
        if not cap.isOpened():
            self._closed_permanently = True
            return
        self._cap = cap
        self._src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if self._src_fps <= 1.0:
            self._src_fps = 25.0
        self._src_total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1), 1)
        self._last_src_idx = -1

    def close(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._last_fitted = None

    def read_frame_at(self, t_sec, frame_idx=0):
        """Returns (fitted_bgr, opacity_0_1) or (None, 0.0) if inactive."""
        if t_sec < self.start_sec or t_sec > self.end_sec:
            if t_sec > self.end_sec and self._cap is not None:
                self.close()
                self._closed_permanently = True
            return None, 0.0

        self._open()
        if self._cap is None:
            return None, 0.0

        local_t = max(0.0, t_sec - self.start_sec)
        dur = max(self.end_sec - self.start_sec, 1e-3)
        src_t = self.source_start_sec + local_t * self.speed
        target_idx = int(round(src_t * self._src_fps))
        # Loop gracefully if B-roll clip is shorter than requested window
        if self._src_total > 1:
            target_idx = target_idx % self._src_total
        else:
            target_idx = 0

        if target_idx == self._last_src_idx and self._last_fitted is not None:
            fitted = self._last_fitted
        else:
            # Avoid expensive GOP random seeks when advancing sequentially (e.g. 50fps B-roll on 25fps timeline)
            delta = target_idx - self._last_src_idx
            if self._last_src_idx >= 0 and 1 <= delta <= 12:
                for _ in range(delta - 1):
                    if not self._cap.grab():
                        break
            elif target_idx != self._last_src_idx + 1:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            ok, raw = self._cap.read()
            if not ok or raw is None:
                if self._last_fitted is not None:
                    fitted = self._last_fitted
                else:
                    return None, 0.0
            else:
                fitted = _fit_broll_frame(
                    raw, self.box_w, self.box_h, fit_mode=self.fit_mode, focus_xy=self.focus_xy
                )
                if has_active_color_adjust(self.color_adjust):
                    fitted = apply_color_adjust(fitted, self.color_adjust, frame_idx=frame_idx)
                if self.border_px > 0 and self.layout != "fullscreen":
                    cv2.rectangle(
                        fitted,
                        (0, 0),
                        (self.box_w - 1, self.box_h - 1),
                        (245, 245, 245),
                        thickness=max(1, self.border_px),
                    )
                self._last_src_idx = target_idx
                self._last_fitted = fitted

        opacity = 1.0
        if self.fade_in_sec > 1e-3 and local_t < self.fade_in_sec:
            opacity = min(opacity, float(smootherstep(local_t / self.fade_in_sec)))
        rem = self.end_sec - t_sec
        if self.fade_out_sec > 1e-3 and rem < self.fade_out_sec:
            opacity = min(opacity, float(smootherstep(rem / self.fade_out_sec)))
        return fitted, float(np.clip(opacity, 0.0, 1.0))


class BRollOverlayManager:
    """Manages streaming B-roll video overlays for a timeline render."""

    def __init__(self, broll_items, frame_w, frame_h, global_color_adjust=None, z_filter=None):
        self.streams = []
        for item in (broll_items or []):
            if not isinstance(item, dict) or not item.get("path"):
                continue
            z = str(item.get("z_order", "below_subtitles") or "below_subtitles").strip().lower()
            if z_filter == "below_subtitles" and z == "above_subtitles":
                continue
            if z_filter == "above_subtitles" and z != "above_subtitles":
                continue
            self.streams.append(_ActiveBRollStream(item, frame_w, frame_h, global_color_adjust=global_color_adjust))

    def __bool__(self):
        return bool(self.streams)

    def composite(self, frame_bgr, t_sec, frame_idx=0):
        if not self.streams:
            return frame_bgr
        out = frame_bgr
        copied = False
        for st in self.streams:
            b_frm, opacity = st.read_frame_at(t_sec, frame_idx=frame_idx)
            if b_frm is None or opacity <= 0.002:
                continue
            if st.layout == "fullscreen" and st.base_mask is None:
                if opacity >= 0.998:
                    out = b_frm.copy()
                    copied = True
                else:
                    out = cv2.addWeighted(b_frm, opacity, out, 1.0 - opacity, 0.0)
                    copied = True
            else:
                if not copied:
                    out = out.copy()
                    copied = True
                roi = out[st.y0:st.y0 + st.box_h, st.x0:st.x0 + st.box_w]
                if st.base_mask is not None:
                    alpha = st.base_mask if opacity >= 0.998 else (st.base_mask * opacity)
                    out[st.y0:st.y0 + st.box_h, st.x0:st.x0 + st.box_w] = fast_blend_bgr(b_frm, roi, alpha)
                elif opacity >= 0.998:
                    out[st.y0:st.y0 + st.box_h, st.x0:st.x0 + st.box_w] = b_frm
                else:
                    out[st.y0:st.y0 + st.box_h, st.x0:st.x0 + st.box_w] = cv2.addWeighted(
                        b_frm, opacity, roi, 1.0 - opacity, 0.0
                    )
        return out

    def close_all(self):
        for st in self.streams:
            st.close()
