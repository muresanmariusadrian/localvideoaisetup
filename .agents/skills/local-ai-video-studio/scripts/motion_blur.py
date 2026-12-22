"""
Optical-Flow Cinema Motion Blur Engine for Local AI Video Studio.

Restores natural 180-degree cinema motion blur to high-shutter-speed footage
(e.g. Sony a6700 filmed outdoors at 50fps with 1/500s shutter instead of 1/100s)
without the double-image ghosting of naive frame blending (tmix/tblend).

Algorithm & Performance Design:
- 100% local, cross-platform (Windows & macOS), zero extra dependencies (OpenCV 5 + NumPy).
- Streaming 3-frame sliding window (prev, curr, next) — constant O(1) RAM regardless of
  clip duration (safe on 16 GB MacBook Air & 32 GB Windows laptops even at 4K).
- Fast proxy Bidirectional DIS Optical Flow (`cv2.DISOpticalFlow_create`) with
  forward-backward consistency occlusion gating so static backgrounds stay razor-sharp.
- Preallocated coordinate grids & accumulator buffers + zero-copy `memoryview` FFmpeg piping.
"""

import os
import subprocess
import numpy as np
import cv2

from studio_platform import resolve_ffmpeg_exe


MOTION_BLUR_MODES = {
    "subtle": {"shutter_angle": 90.0, "samples": 7, "quality": "cinema", "occlusion_guard": True},
    "cinema": {"shutter_angle": 180.0, "samples": 9, "quality": "cinema", "occlusion_guard": True},
    "natural": {"shutter_angle": 180.0, "samples": 9, "quality": "cinema", "occlusion_guard": True},
    "strong": {"shutter_angle": 270.0, "samples": 11, "quality": "cinema", "occlusion_guard": True},
    "heavy": {"shutter_angle": 270.0, "samples": 11, "quality": "cinema", "occlusion_guard": True},
    "dreamy": {"shutter_angle": 360.0, "samples": 13, "quality": "high", "occlusion_guard": True},
}

_QUALITY_PROFILES = {
    "fast": {"proxy_max_dim": 480, "dis_preset": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST, "default_samples": 7},
    "cinema": {"proxy_max_dim": 640, "dis_preset": cv2.DISOPTICAL_FLOW_PRESET_FAST, "default_samples": 9},
    "balanced": {"proxy_max_dim": 640, "dis_preset": cv2.DISOPTICAL_FLOW_PRESET_FAST, "default_samples": 9},
    "high": {"proxy_max_dim": 800, "dis_preset": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM, "default_samples": 11},
}


def parse_motion_blur_config(raw_cfg):
    """Normalizes timeline/clip `motion_blur` option into a canonical config dict or None."""
    if raw_cfg is None or raw_cfg is False:
        return None
    if isinstance(raw_cfg, str):
        key = raw_cfg.strip().lower()
        if key in ("", "none", "off", "false", "0"):
            return None
        mode = key if key in MOTION_BLUR_MODES else "cinema"
        cfg = dict(MOTION_BLUR_MODES[mode])
        cfg["mode"] = mode
        cfg["min_motion_px"] = 0.45
        cfg["max_motion_px"] = 48.0
        return cfg
    if raw_cfg is True:
        cfg = dict(MOTION_BLUR_MODES["cinema"])
        cfg["mode"] = "cinema"
        cfg["min_motion_px"] = 0.45
        cfg["max_motion_px"] = 48.0
        return cfg
    if isinstance(raw_cfg, (int, float)):
        angle = float(np.clip(float(raw_cfg), 0.0, 360.0))
        if angle < 5.0:
            return None
        cfg = dict(MOTION_BLUR_MODES["cinema"])
        cfg["mode"] = "custom"
        cfg["shutter_angle"] = angle
        cfg["min_motion_px"] = 0.45
        cfg["max_motion_px"] = 48.0
        return cfg
    if isinstance(raw_cfg, dict):
        if raw_cfg.get("enabled") is False:
            return None
        mode = str(raw_cfg.get("mode", "cinema")).strip().lower()
        if mode in ("none", "off", "false"):
            return None
        base = dict(MOTION_BLUR_MODES.get(mode, MOTION_BLUR_MODES["cinema"]))
        cfg = dict(base)
        cfg["mode"] = mode if mode in MOTION_BLUR_MODES else "custom"
        if raw_cfg.get("shutter_angle") is not None:
            cfg["shutter_angle"] = float(np.clip(float(raw_cfg["shutter_angle"]), 0.0, 360.0))
        if cfg["shutter_angle"] < 5.0:
            return None
        quality = str(raw_cfg.get("quality", cfg.get("quality", "cinema"))).strip().lower()
        if quality not in _QUALITY_PROFILES:
            quality = "cinema"
        cfg["quality"] = quality
        if raw_cfg.get("samples") is not None:
            s_val = int(np.clip(int(raw_cfg["samples"]), 3, 15))
            if s_val % 2 == 0:
                s_val += 1
            cfg["samples"] = s_val
        elif "quality" in raw_cfg and quality in _QUALITY_PROFILES:
            cfg["samples"] = _QUALITY_PROFILES[quality]["default_samples"]
        cfg["occlusion_guard"] = bool(raw_cfg.get("occlusion_guard", True))
        cfg["min_motion_px"] = float(np.clip(float(raw_cfg.get("min_motion_px", 0.45)), 0.0, 5.0))
        cfg["max_motion_px"] = float(np.clip(float(raw_cfg.get("max_motion_px", 48.0)), 4.0, 120.0))
        return cfg
    return None


def motion_blur_cache_tag(mb_cfg):
    """Returns a deterministic short string for NORM_CACHE_DIR hashing."""
    cfg = parse_motion_blur_config(mb_cfg)
    if not cfg:
        return "nomb"
    occ = 1 if cfg.get("occlusion_guard", True) else 0
    return (
        f"mbv2_a{int(round(cfg['shutter_angle']))}_s{int(cfg['samples'])}_"
        f"{cfg['quality'][:3]}_o{occ}_m{int(round(cfg['min_motion_px']*10))}_{int(round(cfg['max_motion_px']))}"
    )


class OpticalFlowMotionBlur:
    """Streaming, memory-reusing directional optical-flow motion blur processor."""

    def __init__(self, width, height, config):
        self.width = int(width)
        self.height = int(height)
        self.cfg = parse_motion_blur_config(config)
        if not self.cfg:
            raise ValueError("Invalid or disabled motion_blur config.")

        q_prof = _QUALITY_PROFILES.get(self.cfg["quality"], _QUALITY_PROFILES["cinema"])
        max_dim = max(self.width, self.height, 1)
        self.proxy_scale = min(1.0, float(q_prof["proxy_max_dim"]) / float(max_dim))
        self.pw = max(64, (int(round(self.width * self.proxy_scale)) // 2) * 2)
        self.ph = max(64, (int(round(self.height * self.proxy_scale)) // 2) * 2)
        self.scale_x = float(self.width) / float(self.pw)
        self.scale_y = float(self.height) / float(self.ph)

        self.dis = cv2.DISOpticalFlow_create(q_prof["dis_preset"])
        self.dis.setUseSpatialPropagation(True)

        self.shutter_span = float(self.cfg["shutter_angle"]) / 360.0
        self.samples = int(self.cfg["samples"])
        self.occlusion_guard = bool(self.cfg["occlusion_guard"])
        self.min_motion_px = float(self.cfg["min_motion_px"])
        self.max_motion_px = float(self.cfg["max_motion_px"])

        # Symmetric sample offsets centered on current frame in [-span/2, +span/2]
        half = 0.5 * self.shutter_span
        self.sample_offsets = np.linspace(-half, half, self.samples, dtype=np.float32)
        # Soft cosine-tapered shutter weights quantized to uint16 summing to exactly 256
        # (max pixel sum = 255 * 256 = 65280 < 65535 -> exact fixed-point with zero overflow, half the RAM of float32!)
        u = np.linspace(-1.0, 1.0, self.samples, dtype=np.float32)
        weights = 0.35 + 0.65 * np.cos(0.5 * np.pi * u)
        w_f = weights / np.sum(weights)
        w_q = np.maximum(1, np.floor(w_f * 256.0).astype(np.int32))
        rem = 256 - int(np.sum(w_q))
        center_idx = self.samples // 2
        w_q[center_idx] += rem
        self.sample_weights_u16 = w_q.astype(np.uint16)

        # Preallocate coordinate grids and reusable work buffers ONCE (tiny steady RAM!)
        xs = np.arange(self.width, dtype=np.float32)
        ys = np.arange(self.height, dtype=np.float32)
        self.base_x, self.base_y = np.meshgrid(xs, ys)
        self._map_x = np.empty((self.height, self.width), dtype=np.float32)
        self._map_y = np.empty((self.height, self.width), dtype=np.float32)
        self._vx = np.empty((self.height, self.width), dtype=np.float32)
        self._vy = np.empty((self.height, self.width), dtype=np.float32)
        self._acc_u16 = np.empty((self.height, self.width, 3), dtype=np.uint16)
        self._tmp_u16 = np.empty((self.height, self.width, 3), dtype=np.uint16)
        self._warped = np.empty((self.height, self.width, 3), dtype=np.uint8)
        self._out_u8 = np.empty((self.height, self.width, 3), dtype=np.uint8)

    def _to_proxy_gray(self, frame_bgr):
        if self.pw != frame_bgr.shape[1] or self.ph != frame_bgr.shape[0]:
            small = cv2.resize(frame_bgr, (self.pw, self.ph), interpolation=cv2.INTER_AREA)
        else:
            small = frame_bgr
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def _estimate_centered_flow(self, g_prev, g_curr, g_next):
        """Computes smooth, occlusion-gated centered velocity (vx, vy) at proxy resolution."""
        flow_fwd = self.dis.calc(g_curr, g_next, None) if g_next is not None else None
        flow_bwd = self.dis.calc(g_curr, g_prev, None) if g_prev is not None else None

        if flow_fwd is not None and flow_bwd is not None:
            # Centered velocity: forward minus backward divided by 2
            vx = 0.5 * (flow_fwd[:, :, 0] - flow_bwd[:, :, 0])
            vy = 0.5 * (flow_fwd[:, :, 1] - flow_bwd[:, :, 1])

            if self.occlusion_guard:
                # Forward-backward consistency: for smooth constant motion, flow_fwd + flow_bwd ~ 0
                err = np.hypot(flow_fwd[:, :, 0] + flow_bwd[:, :, 0], flow_fwd[:, :, 1] + flow_bwd[:, :, 1])
                mag = np.hypot(vx, vy)
                # Scene cut guard: if >45% of pixels have huge inconsistency, skip blur on this frame
                if float(np.median(err)) > max(6.0, 0.03 * max(self.pw, self.ph)):
                    return None, None
                # Softly attenuate flow where occlusion/disocclusion inconsistency is high
                rel_err = err / (mag + 2.5)
                conf = np.clip(1.0 - np.maximum(rel_err - 0.55, 0.0) * 1.1, 0.0, 1.0)
                vx *= conf
                vy *= conf
        elif flow_fwd is not None:
            vx = flow_fwd[:, :, 0]
            vy = flow_fwd[:, :, 1]
        elif flow_bwd is not None:
            vx = -flow_bwd[:, :, 0]
            vy = -flow_bwd[:, :, 1]
        else:
            return None, None

        # Slight spatial smoothing removes blockiness at object boundaries without blurring edges
        vx = cv2.GaussianBlur(vx, (5, 5), 1.0)
        vy = cv2.GaussianBlur(vy, (5, 5), 1.0)
        return vx, vy

    def blur_frame(self, prev_bgr, curr_bgr, next_bgr, g_prev=None, g_curr=None, g_next=None):
        """Applies directional optical-flow motion blur to `curr_bgr` using its immediate neighbors."""
        if g_curr is None:
            g_curr = self._to_proxy_gray(curr_bgr)
        if g_prev is None and prev_bgr is not None:
            g_prev = self._to_proxy_gray(prev_bgr)
        if g_next is None and next_bgr is not None:
            g_next = self._to_proxy_gray(next_bgr)

        vx_p, vy_p = self._estimate_centered_flow(g_prev, g_curr, g_next)
        if vx_p is None:
            return curr_bgr

        # Scale proxy flow to full-res pixels
        vx_p *= np.float32(self.scale_x)
        vy_p *= np.float32(self.scale_y)

        # Quick static-frame bypass + noise floor + spike clamp at proxy res (super fast!)
        mag_p = np.hypot(vx_p, vy_p)
        if float(np.percentile(mag_p, 98)) < self.min_motion_px:
            return curr_bgr

        # Smoothly gate out sub-pixel sensor noise on static backgrounds
        if self.min_motion_px > 0.0:
            gate = np.clip((mag_p - self.min_motion_px * 0.6) / max(self.min_motion_px * 0.8, 0.1), 0.0, 1.0)
            vx_p *= gate
            vy_p *= gate

        # Clamp extreme optical-flow spikes
        over = mag_p > self.max_motion_px
        if np.any(over):
            shrink = self.max_motion_px / np.maximum(mag_p[over], 1e-6)
            vx_p[over] *= shrink
            vy_p[over] *= shrink

        # Upsample flow to full frame resolution (reusing preallocated buffers)
        if self.pw != self.width or self.ph != self.height:
            cv2.resize(vx_p, (self.width, self.height), dst=self._vx, interpolation=cv2.INTER_LINEAR)
            cv2.resize(vy_p, (self.width, self.height), dst=self._vy, interpolation=cv2.INTER_LINEAR)
            vx, vy = self._vx, self._vy
        else:
            vx, vy = vx_p, vy_p

        # Vectorized sub-frame line-integral accumulation in uint16 fixed-point (zero per-sample allocs, half RAM of float32)
        self._acc_u16.fill(128)  # +0.5 rounding offset before >> 8
        for off, w_u16 in zip(self.sample_offsets, self.sample_weights_u16):
            if abs(float(off)) < 1e-4:
                np.multiply(curr_bgr, w_u16, out=self._tmp_u16, casting="unsafe")
                self._acc_u16 += self._tmp_u16
                continue
            np.multiply(vx, off, out=self._map_x)
            np.add(self._map_x, self.base_x, out=self._map_x)
            np.multiply(vy, off, out=self._map_y)
            np.add(self._map_y, self.base_y, out=self._map_y)
            cv2.remap(
                curr_bgr,
                self._map_x,
                self._map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
                dst=self._warped,
            )
            np.multiply(self._warped, w_u16, out=self._tmp_u16, casting="unsafe")
            self._acc_u16 += self._tmp_u16

        self._acc_u16 >>= 8
        np.copyto(self._out_u8, self._acc_u16, casting="unsafe")
        return self._out_u8


def apply_motion_blur_to_video(
    input_path,
    output_path,
    motion_blur_cfg,
    target_w=None,
    target_h=None,
    target_fps=None,
    start_sec=0.0,
    duration_sec=None,
    encoder="libx264",
    compare_split=False,
):
    """Streaming single-pass optical-flow motion blur over a video file via FFmpeg pipes.
    Uses a 3-frame sliding window (constant RAM) and writes directly to `output_path`."""
    cfg = parse_motion_blur_config(motion_blur_cfg)
    if not cfg:
        raise ValueError("motion_blur_cfg is disabled or invalid.")

    from media_ingest import inspect_media, build_hdr_tonemap_filter, build_h264_encoder_args, read_exact_bytes
    meta = inspect_media(input_path, detect_focus=False)
    src_w = int(meta.get("width") or 1920)
    src_h = int(meta.get("height") or 1080)
    src_fps = float(meta.get("fps") or 25.0)

    out_w = int(target_w or src_w)
    out_h = int(target_h or src_h)
    out_fps = float(target_fps or src_fps)

    ffmpeg_exe = resolve_ffmpeg_exe()
    dec_cmd = [ffmpeg_exe, "-hide_banner", "-loglevel", "error"]
    if start_sec and float(start_sec) > 0:
        dec_cmd += ["-ss", f"{float(start_sec):.3f}"]
    if duration_sec is not None and float(duration_sec) > 0:
        dec_cmd += ["-t", f"{float(duration_sec):.3f}"]
    dec_cmd += ["-i", input_path, "-an", "-sn", "-dn"]
    vf_parts = []
    if abs(out_fps - src_fps) > 0.1:
        vf_parts.append(f"fps={out_fps:.6f}")
    if meta.get("is_hdr"):
        vf_parts.append(build_hdr_tonemap_filter(meta))
    if out_w != src_w or out_h != src_h:
        vf_parts.append(f"scale={out_w}:{out_h}:flags=lanczos")
    if vf_parts:
        dec_cmd += ["-vf", ",".join(vf_parts)]
    dec_cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    def _build_enc_cmd(enc, dst_path):
        return [
            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{out_w}x{out_h}", "-pix_fmt", "bgr24",
            "-r", f"{out_fps:.6f}", "-i", "-",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        ] + build_h264_encoder_args(enc, crf=11, amf_qp=13, vt_q=72, preset="fast") + ["-an", dst_path]

    processor = OpticalFlowMotionBlur(out_w, out_h, cfg)
    frame_bytes = out_w * out_h * 3

    def _run_pass(enc):
        import tempfile
        tmp_out = output_path + ".mb_tmp.mp4"
        stderr_file = tempfile.SpooledTemporaryFile(max_size=1024 * 1024)
        dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        enc_proc = subprocess.Popen(_build_enc_cmd(enc, tmp_out), stdin=subprocess.PIPE, stderr=stderr_file)

        frames_written = 0
        try:
            def _read_one():
                raw = read_exact_bytes(dec_proc.stdout, frame_bytes)
                if raw is None:
                    return None
                return np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w, 3))

            f_prev = None
            g_prev = None
            f_curr = _read_one()
            g_curr = processor._to_proxy_gray(f_curr) if f_curr is not None else None
            f_next = _read_one() if f_curr is not None else None
            g_next = processor._to_proxy_gray(f_next) if f_next is not None else None

            while f_curr is not None:
                blurred = processor.blur_frame(f_prev, f_curr, f_next, g_prev=g_prev, g_curr=g_curr, g_next=g_next)
                if compare_split:
                    split_x = out_w // 2
                    comp = blurred.copy()
                    comp[:, :split_x] = f_curr[:, :split_x]
                    cv2.line(comp, (split_x, 0), (split_x, out_h), (255, 255, 255), 2)
                    cv2.rectangle(comp, (14, 14), (210, 52), (18, 18, 18), -1)
                    cv2.putText(comp, "ORIGINAL", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (220, 220, 220), 2, cv2.LINE_AA)
                    lbl_r = f"BLUR {int(round(cfg['shutter_angle']))}deg"
                    cv2.rectangle(comp, (split_x + 14, 14), (split_x + 230, 52), (18, 18, 18), -1)
                    cv2.putText(comp, lbl_r, (split_x + 24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (80, 255, 160), 2, cv2.LINE_AA)
                    out_frame = comp
                else:
                    out_frame = blurred

                enc_proc.stdin.write(memoryview(np.ascontiguousarray(out_frame)))
                frames_written += 1

                f_prev, g_prev = f_curr, g_curr
                f_curr, g_curr = f_next, g_next
                f_next = _read_one()
                g_next = processor._to_proxy_gray(f_next) if f_next is not None else None
        except Exception:
            if dec_proc.poll() is None:
                dec_proc.terminate()
            if enc_proc.poll() is None:
                enc_proc.terminate()
            if os.path.exists(tmp_out):
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass
            raise
        finally:
            if dec_proc.stdout:
                dec_proc.stdout.close()
            dec_proc.wait()
            if enc_proc.stdin and not enc_proc.stdin.closed:
                enc_proc.stdin.close()

        ret = enc_proc.wait()
        try:
            stderr_file.seek(0)
            enc_err = stderr_file.read().decode("utf-8", errors="replace")
        finally:
            stderr_file.close()
        if ret != 0 or frames_written == 0 or not os.path.exists(tmp_out):
            if os.path.exists(tmp_out):
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass
            raise RuntimeError(f"Motion blur encode failed ({enc}, frames={frames_written}): {enc_err}")
        os.replace(tmp_out, output_path)
        return frames_written

    try:
        frames_written = _run_pass(encoder)
    except RuntimeError:
        if encoder in ("h264_amf", "h264_videotoolbox"):
            frames_written = _run_pass("libx264")
        else:
            raise

    return output_path, {
        "mode": cfg["mode"],
        "shutter_angle": cfg["shutter_angle"],
        "samples": cfg["samples"],
        "quality": cfg["quality"],
        "occlusion_guard": cfg["occlusion_guard"],
        "frames": frames_written,
        "resolution": f"{out_w}x{out_h}",
        "fps": out_fps,
        "compare_split": bool(compare_split),
    }
