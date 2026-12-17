#!/usr/bin/env python3
"""Generate 5 original, grayscale-readable, editable SVG + PNG technical diagrams for Splitter Time-Consistent (V3 RC3).

Zero external plotting dependencies required (pure stdlib SVG + Pillow PNG).
"""
from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parent


class DiagramCanvas:
    """Dual SVG + PNG vector-style diagram builder (grayscale-readable palettes)."""

    def __init__(self, width: int, height: int, title: str, subtitle: str = ""):
        self.w = width
        self.h = height
        self.title = title
        self.subtitle = subtitle
        self.svg_elems: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            '<path d="M 0 1 L 10 5 L 0 9 z" fill="#222222"/></marker>'
            '<marker id="arr_dash" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            '<path d="M 0 1 L 10 5 L 0 9 z" fill="#777777"/></marker></defs>',
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
            f'<text x="28" y="34" font-family="DejaVu Sans, Arial, sans-serif" font-size="20" font-weight="bold" fill="#111111">{html.escape(title)}</text>',
        ]
        if subtitle:
            self.svg_elems.append(
                f'<text x="28" y="56" font-family="DejaVu Sans, Arial, sans-serif" font-size="13" fill="#444444">{html.escape(subtitle)}</text>'
            )
        self.img = Image.new("RGB", (width, height), (255, 255, 255))
        self.draw = ImageDraw.Draw(self.img)
        self.draw.text((28, 16), title, fill=(17, 17, 17))
        if subtitle:
            self.draw.text((28, 40), subtitle, fill=(68, 68, 68))

    def _draw_dashed_line_png(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: tuple[int, int, int],
        width: int = 2,
        dash: int = 8,
        gap: int = 5,
    ) -> None:
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash)
            p1 = (int(round(x1 + ux * pos)), int(round(y1 + uy * pos)))
            p2 = (int(round(x1 + ux * end)), int(round(y1 + uy * end)))
            self.draw.line([p1, p2], fill=color, width=width)
            pos += dash + gap

    def box(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        lines: Sequence[str],
        *,
        fill: tuple[int, int, int] = (242, 245, 250),
        stroke: tuple[int, int, int] = (40, 50, 70),
        dashed: bool = False,
    ) -> None:
        fh = f"#{fill[0]:02x}{fill[1]:02x}{fill[2]:02x}"
        sh = f"#{stroke[0]:02x}{stroke[1]:02x}{stroke[2]:02x}"
        dash_attr = ' stroke-dasharray="7,5"' if dashed else ""
        self.svg_elems.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fh}" stroke="{sh}" stroke-width="2"{dash_attr}/>'
        )
        if dashed:
            self.draw.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=fill, outline=fill, width=1)
            self._draw_dashed_line_png(x + 4, y, x + w - 4, y, stroke, width=2)
            self._draw_dashed_line_png(x + 4, y + h, x + w - 4, y + h, stroke, width=2)
            self._draw_dashed_line_png(x, y + 4, x, y + h - 4, stroke, width=2)
            self._draw_dashed_line_png(x + w, y + 4, x + w, y + h - 4, stroke, width=2)
        else:
            self.draw.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=fill, outline=stroke, width=2)
        ty = y + max(10, (h - len(lines) * 18) // 2)
        for idx, ln in enumerate(lines):
            weight = ' font-weight="bold"' if idx == 0 else ""
            fsize = 13 if idx == 0 else 11
            self.svg_elems.append(
                f'<text x="{x + w // 2}" y="{ty + idx * 18 + 12}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="{fsize}"{weight} fill="#111111">{html.escape(ln)}</text>'
            )
            self.draw.text((x + 10, ty + idx * 18), ln, fill=(17, 17, 17))

    def arrow(self, x1: int, y1: int, x2: int, y2: int, label: str = "", *, dashed: bool = False) -> None:
        stroke_hex = "#777777" if dashed else "#222222"
        color = (119, 119, 119) if dashed else (34, 34, 34)
        marker = "url(#arr_dash)" if dashed else "url(#arr)"
        dash_attr = ' stroke-dasharray="6,4"' if dashed else ""
        self.svg_elems.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke_hex}" stroke-width="2"{dash_attr} marker-end="{marker}"/>'
        )
        if dashed:
            self._draw_dashed_line_png(x1, y1, x2, y2, color, width=2, dash=7, gap=5)
        else:
            self.draw.line([(x1, y1), (x2, y2)], fill=color, width=2)
        dx, dy = x2 - x1, y2 - y1
        dist = max(1.0, math.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        p1 = (int(x2 - 9 * ux + 4 * px), int(y2 - 9 * uy + 4 * py))
        p2 = (int(x2 - 9 * ux - 4 * px), int(y2 - 9 * uy - 4 * py))
        self.draw.polygon([(x2, y2), p1, p2], fill=color)
        if label:
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2 - 14
            self.svg_elems.append(
                f'<text x="{mx}" y="{my + 8}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#333333">{html.escape(label)}</text>'
            )
            self.draw.text((mx - len(label) * 3, my - 2), label, fill=(51, 51, 51))

    def polyline_arrow(self, pts: Sequence[tuple[int, int]], label: str = "", label_pos: tuple[int, int] | None = None) -> None:
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            if i == len(pts) - 2:
                self.arrow(x1, y1, x2, y2)
            else:
                self.svg_elems.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#222222" stroke-width="2"/>')
                self.draw.line([(x1, y1), (x2, y2)], fill=(34, 34, 34), width=2)
        if label and label_pos is not None:
            lx, ly = label_pos
            self.svg_elems.append(
                f'<text x="{lx}" y="{ly}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#222222">{html.escape(label)}</text>'
            )
            self.draw.text((lx - len(label) * 3, ly - 10), label, fill=(34, 34, 34))

    def note(self, x: int, y: int, text: str) -> None:
        self.svg_elems.append(
            f'<text x="{x}" y="{y}" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#444444">{html.escape(text)}</text>'
        )
        self.draw.text((x, y - 10), text, fill=(68, 68, 68))

    def save(self, stem: str) -> None:
        self.svg_elems.append("</svg>")
        (OUT_DIR / f"{stem}.svg").write_text("\n".join(self.svg_elems) + "\n", encoding="utf-8")
        self.img.save(OUT_DIR / f"{stem}.png", format="PNG")


def build_all() -> list[str]:
    # D01: Historical Article 2 vs Article 3 V3 Output (PA-V3-02)
    c1 = DiagramCanvas(
        1120, 420,
        "D01 - Historical Article 2 Absolute Output vs Article 3 (Splitter V3c) Explicit Step-Scaled Increment",
        "Architectural lineage comparison (provenance distinction; not a matched comparative superiority claim)",
    )
    c1.box(30, 88, 500, 270, ["Historical Article 2 (DualBranchSpliter / Rotation_T2I_to_T2V)", "", "Input: z_cur [B,1280] + text_h [B,77,1280] + step", "Output: Absolute next state z_hat_{t+1} [B,1280]", "Supervision: Change-supervised loss on (z_hat_{t+1} - z_t)", "No explicit step-size factor h in output parameterization", "No structural zero-step identity guarantee (h = 0 unconstrained)"], fill=(246, 246, 246), stroke=(90, 90, 90))
    c1.box(590, 88, 500, 270, ["Article 3 - Splitter V3c (OFL Explicit Local Increment)", "", "Input: anchor z_0, current z_t, capped history H_t (<=16),", "       text_h [B,77,1280], 5-tuple transition (h, p_dst, p_src, p_dst, |h|)", "Active Head: rate r_t = r_theta(...) [B,1280]", "Explicit Step Scaling: delta_t = h * r_t  (exact 0 when h = 0, finite r_t)", "Update: z_{t+1} = z_t + alpha * delta_t  (alpha = 1.0 canonical)"], fill=(232, 241, 252), stroke=(25, 65, 130))
    c1.arrow(530, 223, 590, 223, "V3 reformulation")
    c1.note(30, 392, "Note: Normalized progress p in [0, 1] is not physical clock time; structural zero-step identity != closed-loop stability.")
    c1.save("D01_historical_vs_v3_output")

    # D02: Splitter V3c Architecture (PA-V3-02)
    c2 = DiagramCanvas(
        1180, 560,
        "D02 - Splitter V3c Architecture (d_model=256, 6,288,129 Total Params: 5,958,912 Active, 329,217 Inactive)",
        "Solid = active local_direction_head (r_t -> delta_local = h * r_t); Dashed = inactive untrained heads (not used in local-only runs)",
    )
    c2.box(28, 86, 235, 72, ["Current & Anchor Latents", "z_t, z_0: [B, 1280]", "Linear -> [B, 256] each"], fill=(236, 243, 252), stroke=(30, 70, 130))
    c2.box(28, 178, 235, 86, ["Capped History Buffer", "H_t: [B, L<=16, 1280]", "+ raw 1st/2nd diffs (not /dt) + Fourier(p)", "2x ConditionalCausalBlock -> [B, 256]"], fill=(236, 243, 252), stroke=(30, 70, 130))
    c2.box(28, 284, 235, 82, ["CLIP Text Hidden States", "text_h: [B, 77, 1280]", "Cross-Attn (q=z_t+step, 8h)", "FiLM(step) -> [B, 256]"], fill=(236, 243, 252), stroke=(30, 70, 130))
    c2.box(28, 386, 235, 72, ["5-Tuple Transition", "(h, p_dst, p_src, p_dst, |h|)", "+ |h|, sign(h) -> [B,7] -> [B,256]"], fill=(246, 242, 230), stroke=(120, 80, 20))

    c2.box(330, 205, 230, 108, ["Concatenation & Fusion", "5 streams -> [B, 1280]", "Linear(1280->512) + GELU", "Linear(512->256) + LN", "Residual Writer MLP -> [B, 256]"], fill=(236, 248, 238), stroke=(25, 100, 50))
    c2.arrow(263, 122, 330, 230)
    c2.arrow(263, 221, 330, 250)
    c2.arrow(263, 325, 330, 275)
    c2.arrow(263, 422, 330, 295)

    c2.box(640, 100, 250, 96, ["ACTIVE: local_direction_head", "Linear(256 -> 1280)", "Predicts rate r_t [B, 1280]", "delta_local = h * r_t"], fill=(225, 245, 232), stroke=(20, 110, 50))
    c2.box(935, 100, 220, 96, ["Explicit State Update", "z_{t+1} = z_t + alpha * delta_local", "alpha=1.0 (T053/T060/T061/B)", "alpha=2.0 (T059-GAIN)"], fill=(232, 241, 252), stroke=(25, 65, 130))
    c2.arrow(560, 240, 640, 148, "writer_state")
    c2.arrow(890, 148, 935, 148, "delta_local")

    c2.box(640, 260, 250, 82, ["INACTIVE / UNTRAINED: anchor_head", "Linear(256 -> 1280) [328,960 params]", "Not used in canonical local-only mode"], fill=(248, 248, 248), stroke=(120, 120, 120), dashed=True)
    c2.box(640, 368, 250, 82, ["INACTIVE / UNTRAINED: hybrid_gate", "Linear(256 -> 1) + sigmoid [257 params]", "Not used in canonical local-only mode"], fill=(248, 248, 248), stroke=(120, 120, 120), dashed=True)
    c2.arrow(560, 270, 640, 301, dashed=True)
    c2.arrow(560, 285, 640, 409, dashed=True)
    c2.note(28, 520, "No RoPE in V3c; raw 1st/2nd differences are unnormalized. Checked 80-key tensor parity = 0.0 vs frozen T032 on tested inputs.")
    c2.save("D02_splitter_v3c_architecture")

    # D03: Teacher-Forced Decoder-Free Training & Gradients (PA-V3-01)
    c3 = DiagramCanvas(
        1160, 470,
        "D03 - Decoder-Free Teacher-Forced Training, CLIP Proxy & Representation Firewall",
        "Gradients flow ONLY from Loss -> Splitter V3c; frozen data preparation (CLIP Vision/Text, K22 Prior) and K22 Decoder receive zero gradients",
    )
    c3.box(28, 92, 240, 98, ["Frozen Data Prep (0 Grad)", "Frames I_0..I_T -> CLIP Vision E_t", "Caption -> K22 Prior z_0 (t=0 only)", "Text -> CLIP Text hidden [77,1280]"], fill=(245, 245, 245), stroke=(90, 90, 90))
    c3.box(318, 92, 272, 98, ["Hybrid Shifted Proxy (Firewall)", "z_tilde_t = z_0 + (E_t - E_0)", "NOT ground-truth per-frame unCLIP", "Target increment: d_t* = E_{t+1} - E_t"], fill=(252, 243, 230), stroke=(140, 80, 20))
    c3.box(640, 92, 210, 98, ["Splitter V3c (Trainable)", "Teacher-forced inputs:", "(z_0, z_tilde_t, H_t, text, c5)", "Outputs delta_local = h * r_t"], fill=(228, 245, 234), stroke=(20, 110, 50))
    c3.box(900, 92, 232, 98, ["T053 Objectives (0 K22 Calls)", "Arm A: SmoothL1(beta=0.05)", "Arm B: +0.25 dir +0.10 sq-log-norm", "(eps=1e-6, target-only mask; 512+3584u)"], fill=(232, 241, 252), stroke=(25, 65, 130))
    c3.arrow(268, 141, 318, 141)
    c3.arrow(590, 141, 640, 141)
    c3.arrow(850, 141, 900, 141)

    # Actual gradient feedback arrow from Loss back to Splitter V3c ONLY
    c3.polyline_arrow(
        [(1016, 190), (1016, 234), (745, 234), (745, 190)],
        label="Backprop gradient updates ONLY Splitter V3c (stops before proxy/CLIP/Prior)",
        label_pos=(880, 252),
    )

    c3.box(28, 286, 1104, 116, ["Representation Firewall & Observed Empirical Boundaries (No Causal Isolation of Individual Loss Terms)", "1. CLIP Vision space E_t != K22 Prior unCLIP manifold z_0 (||z_0 - E_0|| = 38.46 on S3P).", "2. Arm B (+0.25 dir + 0.10 sq-log-norm) was associated in T053 comparison with stronger recursive angular homogenization; Arm C (T057) rejected.", "3. T060-B1 (SL1 beta=1.0, prefix_warm_k30, Probe40): improved Frozen (0.126->0.050), 0/6 beat Hold (0.035); beta=1.0 not comparable to T053 beta=0.05."], fill=(250, 238, 238), stroke=(140, 45, 45))
    c3.note(28, 438, "Protected splits (RESERVE23, HELDOUT50, EXCLUDED13, S3P DEV8/TEST8) are strictly excluded from training and public release.")
    c3.save("D03_teacher_forced_training_and_gradients")

    # D04: Standard K22 T2I vs Modified OFL Pipeline (PA-V3-03)
    c4 = DiagramCanvas(
        1160, 435,
        "D04 - Standard Kandinsky 2.2 T2I vs Modified Operator Field Learning (OFL) Inference Pipeline",
        "Experimental Config (pinned ABI): One-time Prior anchor + text -> Recurrent Splitter V3c -> Per-frame frozen Decoder (zero clipping/renormalization)",
    )
    c4.box(28, 90, 1104, 92, ["Standard Kandinsky 2.2 Text-to-Image (Single Frame; Experimental Config: 25/50 steps, cfg=4.0, seed=8599)", "Text Prompt  --->  K22 Prior (one-time) -> z_0 [1,1280]  --->  K22 Decoder (768x768, FP16) -> Single Image I_0"], fill=(245, 245, 245), stroke=(100, 100, 100))

    c4.box(28, 226, 230, 112, ["1. One-Time Prior & Text", "Prompt -> K22 Prior z_0 [1,1280]", "Prompt -> CLIP text_h [1,77,1280]", "Both executed ONCE per prompt"], fill=(246, 242, 230), stroke=(120, 80, 20))
    c4.box(306, 226, 296, 112, ["2. Recurrent Splitter V3c (N=30)", "Closed-loop on CPU/GPU (0 K22 calls):", "z_{k+1} = z_k + alpha * (h * r_k)", "Outputs conditioning states z_0..z_30"], fill=(228, 245, 234), stroke=(20, 110, 50))
    c4.box(650, 226, 245, 112, ["3. Frozen Per-Frame Decoder", "Decoded independently per state", "Exp. config: seed=8599, 50 steps,", "cfg=4.0; ZERO clipping/renorm"], fill=(232, 241, 252), stroke=(25, 65, 130))
    c4.box(940, 226, 192, 112, ["4. Native Media", "31 PNGs (768x768)", "Native 3100 ms GIF", "(10 fps, 0 interpolation)"], fill=(242, 236, 250), stroke=(80, 45, 130))
    c4.arrow(258, 282, 306, 282)
    c4.arrow(602, 282, 650, 282)
    c4.arrow(895, 282, 940, 282)
    c4.note(28, 398, "Pinned K22 Prior (9fc51ad5732afc5d031724219d22e6c42179c5a8) & Decoder (9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3): frozen upstream weights (not bundled).")
    c4.save("D04_standard_vs_modified_k22_pipeline")

    # D05: Closed-Loop Recursive Rollout & Anchor-Preserving History Cap (PA-V3-03)
    c5 = DiagramCanvas(
        1140, 440,
        "D05 - Closed-Loop Recursive Rollout (p in [0, 1]) & Anchor-Preserving History Cap (L <= 16)",
        "Causal state integration with exact anchor retention at index 0 after step 15 (evicting oldest intermediate state z_1, z_2, ...)",
    )
    c5.box(28, 95, 210, 102, ["State at Step k", "z_k [1, 1280]", "p_cur = k / N", "p_next = (k+1) / N"], fill=(232, 241, 252), stroke=(25, 65, 130))
    c5.box(295, 95, 255, 102, ["Splitter V3c (mode='local')", "Inputs: z_0, z_k, H_k, text_h,", "c5 = (1/N, p_next, p_cur, p_next, 1/N)", "Output: delta_k = (1/N) * r_k"], fill=(228, 245, 234), stroke=(20, 110, 50))
    c5.box(608, 95, 240, 102, ["Integrator (No Clipping/Renorm)", "z_{k+1} = z_k + alpha * delta_k", "FP32/FP16 finite check", "T059-GAIN CPU screen: ||z||_2 < 120"], fill=(246, 242, 230), stroke=(120, 80, 20))
    c5.box(902, 95, 208, 102, ["Next State z_{k+1}", "Appended to H_{k+1}", "Fed back causally", "to step k+1"], fill=(232, 241, 252), stroke=(25, 65, 130))
    c5.arrow(238, 146, 295, 146)
    c5.arrow(550, 146, 608, 146)
    c5.arrow(848, 146, 902, 146)

    c5.box(28, 248, 1082, 112, ["Anchor-Preserving History Cap Buffer (history_cap = 16)", "Steps k = 0..14 (L <= 16):  H_k = [ z_0,  z_1,  z_2,  ...,  z_k ]  (all states retained)", "Steps k >= 15   (L == 16):  H_k = [ z_0,  z_{k-14},  z_{k-13},  ...,  z_k ]  (index 0 ALWAYS preserves anchor z_0; oldest intermediate evicted)", "Empirical T056 eviction control: step-17 eviction alters delta_local by <= 1.50% (Arm A) and <= 0.55% (Arm B)."], fill=(245, 247, 250), stroke=(60, 70, 90))
    c5.arrow(1005, 197, 1005, 248)
    c5.arrow(130, 248, 130, 197, "H_k")
    c5.note(28, 405, "Note: ||z||_2 < 120 is a T059-GAIN pre-decode CPU diagnostic screen, NOT enforced by the integrator. Structural zero-step identity != stability.")
    c5.save("D05_recursive_rollout_and_history_cap")

    return [
        "D01_historical_vs_v3_output",
        "D02_splitter_v3c_architecture",
        "D03_teacher_forced_training_and_gradients",
        "D04_standard_vs_modified_k22_pipeline",
        "D05_recursive_rollout_and_history_cap",
    ]


if __name__ == "__main__":
    stems = build_all()
    print("GENERATED_DIAGRAMS:", len(stems), stems)
