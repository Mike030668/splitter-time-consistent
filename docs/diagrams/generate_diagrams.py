#!/usr/bin/env python3
"""Generate 5 original, grayscale-readable, editable SVG + PNG technical diagrams for Splitter Time-Consistent (V3).

Zero external plotting dependencies required (pure stdlib SVG + Pillow PNG).
"""
from __future__ import annotations

import html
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
            '<path d="M 0 1 L 10 5 L 0 9 z" fill="#222222"/></marker></defs>',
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
        self.draw.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=fill, outline=stroke, width=2)
        if dashed:
            # Visual indicator corner marks for dashed/inactive boxes in PNG
            self.draw.line([(x + 6, y + 6), (x + 20, y + 6)], fill=stroke, width=1)
        ty = y + max(10, (h - len(lines) * 18) // 2)
        for idx, ln in enumerate(lines):
            weight = ' font-weight="bold"' if idx == 0 else ""
            fsize = 13 if idx == 0 else 11
            self.svg_elems.append(
                f'<text x="{x + w // 2}" y="{ty + idx * 18 + 12}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="{fsize}"{weight} fill="#111111">{html.escape(ln)}</text>'
            )
            self.draw.text((x + 10, ty + idx * 18), ln, fill=(17, 17, 17))

    def arrow(self, x1: int, y1: int, x2: int, y2: int, label: str = "") -> None:
        self.svg_elems.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#222222" stroke-width="2" marker-end="url(#arr)"/>'
        )
        self.draw.line([(x1, y1), (x2, y2)], fill=(34, 34, 34), width=2)
        # Simple arrowhead for PNG
        dx, dy = x2 - x1, y2 - y1
        dist = max(1.0, (dx * dx + dy * dy) ** 0.5)
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        p1 = (int(x2 - 9 * ux + 4 * px), int(y2 - 9 * uy + 4 * py))
        p2 = (int(x2 - 9 * ux - 4 * px), int(y2 - 9 * uy - 4 * py))
        self.draw.polygon([(x2, y2), p1, p2], fill=(34, 34, 34))
        if label:
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2 - 14
            self.svg_elems.append(
                f'<text x="{mx}" y="{my + 8}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#333333">{html.escape(label)}</text>'
            )
            self.draw.text((mx - len(label) * 3, my - 2), label, fill=(51, 51, 51))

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
    # D01: Historical Article 2 vs Article 3 V3 Output
    c1 = DiagramCanvas(
        1100, 420,
        "D01 - Historical Article 2 Absolute Output vs Article 3 (Splitter V3c) Explicit Step-Scaled Increment",
        "Architectural lineage comparison (provenance distinction; not a matched comparative superiority claim)",
    )
    c1.box(30, 88, 490, 270, ["Historical Article 2 (DualBranchSpliter / Rotation_T2I_to_T2V)", "", "Input: z_cur [B,1280] + text_h [B,77,1280] + step", "Output: Absolute next state z_hat_{t+1} [B,1280]", "Supervision: Change-supervised loss on (z_hat_{t+1} - z_t)", "No explicit step-size factor h in output parameterization", "No zero-step identity guarantee (delta != 0 when h = 0)"], fill=(246, 246, 246), stroke=(90, 90, 90))
    c1.box(580, 88, 490, 270, ["Article 3 - Splitter V3c (OFL Explicit Local Increment)", "", "Input: anchor z_0, current z_t, capped history H_t (<=16),", "       text_h [B,77,1280], 5-tuple transition (h, p_dst, p_src, p_dst, |h|)", "Active Head: rate v_t = f_theta(...) [B,1280]", "Explicit Step Scaling: delta_t = h * v_t  (exact 0 when h = 0)", "Update: z_{t+1} = z_t + alpha * delta_t  (alpha = 1.0 canonical)"], fill=(232, 241, 252), stroke=(25, 65, 130))
    c1.arrow(520, 223, 580, 223, "V3 reformulation")
    c1.note(30, 392, "Note: Normalized progress p in [0, 1] is not physical clock time; inactive V3c heads (anchor/hybrid) are untrained in canonical local-only runs.")
    c1.save("D01_historical_vs_v3_output")

    # D02: Splitter V3c Architecture with Actual Tensor Dimensions
    c2 = DiagramCanvas(
        1180, 560,
        "D02 - Splitter V3c Architecture (d_model=256, 80-Key State Dict, Actual Tensor Dimensions)",
        "Active local_direction_head (solid) vs untrained inactive anchor_direction_head & hybrid_gate (dashed)",
    )
    c2.box(28, 86, 230, 72, ["Current & Anchor Latents", "z_t, z_0: [B, 1280]", "Linear -> [B, 256] each"], fill=(236, 243, 252), stroke=(30, 70, 130))
    c2.box(28, 178, 230, 86, ["Capped History Buffer", "H_t: [B, L<=16, 1280]", "+ raw 1st/2nd diffs + Fourier(p)", "2x ConditionalCausalBlock -> [B, 256]"], fill=(236, 243, 252), stroke=(30, 70, 130))
    c2.box(28, 284, 230, 82, ["CLIP Text Hidden States", "text_h: [B, 77, 1280]", "Cross-Attn (q=z_t+step, 8h)", "FiLM(step) -> [B, 256]"], fill=(236, 243, 252), stroke=(30, 70, 130))
    c2.box(28, 386, 230, 72, ["5-Tuple Transition", "(h, p_dst, p_src, p_dst, |h|)", "+ |h|, sign(h) -> [B,7] -> [B,256]"], fill=(246, 242, 230), stroke=(120, 80, 20))

    c2.box(325, 205, 230, 108, ["Concatenation & Fusion", "5 streams -> [B, 1280]", "Linear(1280->512) + GELU", "Linear(512->256) + LN", "Residual Writer MLP -> [B, 256]"], fill=(236, 248, 238), stroke=(25, 100, 50))
    c2.arrow(258, 122, 325, 230)
    c2.arrow(258, 221, 325, 250)
    c2.arrow(258, 325, 325, 275)
    c2.arrow(258, 422, 325, 295)

    c2.box(635, 100, 250, 96, ["ACTIVE: local_direction_head", "Linear(256 -> 1280)", "Predicts rate v_t [B, 1280]", "delta_local = h * v_t"], fill=(225, 245, 232), stroke=(20, 110, 50))
    c2.box(930, 100, 220, 96, ["Explicit State Update", "z_{t+1} = z_t + alpha * delta_local", "alpha=1.0 (T053/T060/T061/B)", "alpha=2.0 (T059-GAIN)"], fill=(232, 241, 252), stroke=(25, 65, 130))
    c2.arrow(555, 240, 635, 148, "writer_state")
    c2.arrow(885, 148, 930, 148, "delta_local")

    c2.box(635, 260, 250, 82, ["INACTIVE: anchor_direction_head", "Linear(256 -> 1280)", "Untrained in local-only mode"], fill=(248, 248, 248), stroke=(140, 140, 140), dashed=True)
    c2.box(635, 368, 250, 82, ["INACTIVE: hybrid_gate", "Linear(256 -> 1) + sigmoid", "Untrained in local-only mode"], fill=(248, 248, 248), stroke=(140, 140, 140), dashed=True)
    c2.arrow(555, 270, 635, 301)
    c2.arrow(555, 285, 635, 409)
    c2.note(28, 520, "Params: 6,288,129 total (5,958,912 active local-only; 329,217 inactive untrained). No RoPE. Checked 80-key parity = 0.0 vs frozen T032.")
    c2.save("D02_splitter_v3c_architecture")

    # D03: Teacher-Forced Decoder-Free Training & Representation Firewall
    c3 = DiagramCanvas(
        1140, 440,
        "D03 - Decoder-Free Teacher-Forced Training, CLIP Proxy & Representation Firewall",
        "Gradients update ONLY Splitter V3c; CLIP Vision/Text, K22 Prior, and K22 Decoder remain strictly frozen (0 decoder calls during training)",
    )
    c3.box(28, 95, 240, 96, ["Video Frames & Caption", "Frames I_0..I_T -> CLIP Vision E_t", "Caption -> K22 Prior z_0 (t=0 only)", "Text -> CLIP Text hidden [77,1280]"], fill=(245, 245, 245), stroke=(90, 90, 90))
    c3.box(325, 95, 275, 96, ["Hybrid Shifted Proxy (Firewall)", "z_tilde_t = z_0 + (E_t - E_0)", "NOT ground-truth per-frame unCLIP", "Target increment: d_t* = E_{t+1} - E_t"], fill=(252, 243, 230), stroke=(140, 80, 20))
    c3.box(660, 95, 210, 96, ["Splitter V3c (Trainable)", "Teacher-forced inputs:", "(z_0, z_tilde_t, H_t, text, c5)", "Outputs delta_local [B,1280]"], fill=(228, 245, 234), stroke=(20, 110, 50))
    c3.box(920, 95, 192, 96, ["T053 SmoothL1 (beta=0.05)", "Arm A: SL1(beta=0.05)", "Arm B: +0.25 dir +0.10 sq-log-norm", "512u+reset+3584u; 0 K22 calls"], fill=(232, 241, 252), stroke=(25, 65, 130))
    c3.arrow(268, 143, 325, 143)
    c3.arrow(600, 143, 660, 143)
    c3.arrow(870, 143, 920, 143)

    c3.box(325, 255, 585, 118, ["Representation Firewall & Negative-Result Boundaries", "1. CLIP Vision E_t != K22 Prior manifold z_0 (||z_0 - E_0|| = 38.46 on S3P).", "2. Arm B (+0.25 dir + 0.10 sq-log-norm, eps=1e-6, target-only mask): angular collapse.", "3. T060-B1 (SL1 beta=1.0, prefix_warm_k30): improved Frozen (0.126->0.050), 0/6 beat Hold (0.035)."], fill=(250, 238, 238), stroke=(140, 45, 45))
    c3.arrow(980, 191, 765, 255, "Backprop stops at V3c")
    c3.note(28, 412, "Protected splits (RESERVE23, HELDOUT50, EXCLUDED13, S3P DEV8/TEST8) are strictly excluded from training and public release.")
    c3.save("D03_teacher_forced_training_and_gradients")

    # D04: Standard K22 T2I vs Modified OFL Pipeline
    c4 = DiagramCanvas(
        1140, 430,
        "D04 - Standard Kandinsky 2.2 T2I Pipeline vs Modified OFL Inference Pipeline",
        "One-time K22 Prior anchor -> Recurrent Splitter V3c (CPU/GPU) -> Per-frame frozen K22 Decoder (fixed seed, zero latent modification)",
    )
    c4.box(28, 90, 1084, 96, ["Standard Kandinsky 2.2 Text-to-Image (Single Frame)", "Text Prompt  --->  K22 Prior (25 steps, seed=8599) -> z_0 [1,1280]  --->  K22 Decoder (50 steps, 768x768, FP16) -> Single Image I_0"], fill=(245, 245, 245), stroke=(100, 100, 100))

    c4.box(28, 230, 220, 110, ["1. One-Time K22 Prior", "Prompt -> z_0 [1, 1280]", "Text -> text_h [1, 77, 1280]", "Executed ONCE per prompt"], fill=(246, 242, 230), stroke=(120, 80, 20))
    c4.box(300, 230, 290, 110, ["2. Recurrent Splitter V3c (N=30)", "Closed-loop on CPU/GPU (0 K22 calls):", "z_{k+1} = z_k + alpha * delta_k", "Outputs trajectory z_0..z_30 [31, 1280]"], fill=(228, 245, 234), stroke=(20, 110, 50))
    c4.box(642, 230, 235, 110, ["3. Frozen K22 Decoder", "Per-frame independent decode", "Same seed=8599, init_latents,", "neg_emb; ZERO latent clipping"], fill=(232, 241, 252), stroke=(25, 65, 130))
    c4.box(922, 230, 190, 110, ["4. Native Media", "31 PNGs (768x768)", "Native 3100 ms GIF", "(10 fps, 0 interpolation)"], fill=(242, 236, 250), stroke=(80, 45, 130))
    c4.arrow(248, 285, 300, 285)
    c4.arrow(590, 285, 642, 285)
    c4.arrow(877, 285, 922, 285)
    c4.note(28, 395, "Pinned K22 Prior (9fc51ad5732afc5d031724219d22e6c42179c5a8) & Decoder (9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3): frozen upstream weights (not bundled).")
    c4.save("D04_standard_vs_modified_k22_pipeline")

    # D05: Closed-Loop Recursive Rollout & Anchor-Preserving History Cap
    c5 = DiagramCanvas(
        1120, 430,
        "D05 - Closed-Loop Recursive Rollout (p in [0, 1]) & Anchor-Preserving History Cap (L <= 16)",
        "Causal state integration with exact anchor retention at index 0 after step 16 (evicting oldest intermediate state z_1, z_2, ...)",
    )
    c5.box(28, 95, 210, 100, ["State at Step k", "z_k [1, 1280]", "p_cur = k / N", "p_next = (k+1) / N"], fill=(232, 241, 252), stroke=(25, 65, 130))
    c5.box(295, 95, 255, 100, ["Splitter V3c (mode='local')", "Inputs: z_0, z_k, H_k, text_h,", "c5 = (1/N, p_next, p_cur, p_next, 1/N)", "Output: delta_k = (1/N) * v_k"], fill=(228, 245, 234), stroke=(20, 110, 50))
    c5.box(610, 95, 225, 100, ["Integrator (No Clipping)", "z_{k+1} = z_k + alpha * delta_k", "FP32/FP16 finite screen", "||z||_2 < 120.0 bound"], fill=(246, 242, 230), stroke=(120, 80, 20))
    c5.box(890, 95, 200, 100, ["Next State z_{k+1}", "Appended to H_{k+1}", "Fed back causally", "to step k+1"], fill=(232, 241, 252), stroke=(25, 65, 130))
    c5.arrow(238, 145, 295, 145)
    c5.arrow(550, 145, 610, 145)
    c5.arrow(835, 145, 890, 145)

    c5.box(28, 245, 1062, 112, ["Anchor-Preserving History Cap Buffer (history_cap = 16)", "Steps k = 0..14 (L <= 16):  H_k = [ z_0,  z_1,  z_2,  ...,  z_k ]  (all states retained)", "Steps k >= 15   (L == 16):  H_k = [ z_0,  z_{k-14},  z_{k-13},  ...,  z_k ]  (index 0 ALWAYS preserves anchor z_0; oldest intermediate evicted)", "Empirical T056 eviction control: step-17 eviction alters delta_local by <= 1.50% (Arm A) and <= 0.55% (Arm B)."], fill=(245, 247, 250), stroke=(60, 70, 90))
    c5.arrow(990, 195, 990, 245)
    c5.arrow(130, 245, 130, 195, "H_k")
    c5.note(28, 400, "Structural zero-step identity: h = 0 => delta_local = 0 for finite rate output (distinct from closed-loop recursive stability).")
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
