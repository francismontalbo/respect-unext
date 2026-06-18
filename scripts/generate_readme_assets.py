"""Generate SVG assets used by the README."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "docs" / "assets"

INK = "#1F2937"
MUTED = "#64748B"
BLUE = "#2563EB"
TEAL = "#0F766E"
GOLD = "#D97706"
ROSE = "#E11D48"
GREEN = "#059669"
SLATE = "#475569"
PAPER = "#F8FAFC"


def tag(name: str, body: str = "", **attrs: object) -> str:
    attr_text = " ".join(f'{key.replace("_", "-")}="{escape(str(value))}"' for key, value in attrs.items())
    if body:
        return f"<{name} {attr_text}>{body}</{name}>"
    return f"<{name} {attr_text}/>"


def text(x: float, y: float, value: str, size: int = 16, weight: int = 400, fill: str = INK, anchor: str = "middle") -> str:
    return tag(
        "text",
        escape(value),
        x=x,
        y=y,
        fill=fill,
        **{
            "font-family": "Inter, Segoe UI, Arial, sans-serif",
            "font-size": size,
            "font-weight": weight,
            "text-anchor": anchor,
        },
    )


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str = "none", rx: int = 14, sw: float = 1.2) -> str:
    return tag("rect", x=x, y=y, width=w, height=h, rx=rx, fill=fill, stroke=stroke, **{"stroke-width": sw})


def line(x1: float, y1: float, x2: float, y2: float, stroke: str = MUTED, sw: float = 2.0, marker: bool = True) -> str:
    attrs = {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "stroke": stroke, "stroke_width": sw}
    if marker:
        attrs["marker_end"] = "url(#arrow)"
    return tag("line", **attrs)


def svg(width: int, height: int, body: str) -> str:
    defs = """
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="#64748B"/>
      </marker>
      <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
        <feDropShadow dx="0" dy="6" stdDeviation="8" flood-color="#0F172A" flood-opacity="0.10"/>
      </filter>
    </defs>
    """
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">{defs}{body}</svg>\n'
    )


def write(name: str, content: str) -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    (ASSET_DIR / name).write_text(content, encoding="utf-8")


def banner() -> str:
    body = [
        rect(0, 0, 1200, 360, "#0B1220", rx=0),
        tag("circle", cx=1020, cy=60, r=180, fill="#1D4ED8", opacity="0.16"),
        tag("circle", cx=1040, cy=270, r=140, fill="#14B8A6", opacity="0.14"),
        tag("circle", cx=150, cy=315, r=160, fill="#F59E0B", opacity="0.12"),
        text(70, 92, "ResPECT-UNeXt", 42, 800, "#FFFFFF", "start"),
        text(72, 134, "Lightweight lesion-aware 3D breast DCE-MRI tumor segmentation", 22, 500, "#CBD5E1", "start"),
        text(72, 181, "Triphasic input  •  coarse lesion support  •  compact context transport  •  decoder recovery", 18, 400, "#94A3B8", "start"),
    ]
    cards = [
        (74, 230, "0.975 M", "parameters", BLUE),
        (306, 230, "0.877", "conv GFLOPs / volume", TEAL),
        (538, 230, "160×160×32", "3D lesion crop", GOLD),
        (770, 230, "P0  P1  P2", "triphasic DCE-MRI", ROSE),
    ]
    for x, y, top, bottom, color in cards:
        body.append(rect(x, y, 190, 76, "#111827", "#334155", rx=16))
        body.append(rect(x, y, 8, 76, color, rx=4))
        body.append(text(x + 26, y + 32, top, 23, 800, "#F8FAFC", "start"))
        body.append(text(x + 26, y + 57, bottom, 14, 500, "#94A3B8", "start"))
    return svg(1200, 360, "\n".join(body))


def architecture_flow() -> str:
    stages = [
        (70, 120, 150, 88, "Input", "P0 • P1 • P2", BLUE),
        (270, 120, 180, 88, "Phase-Dynamics", "triphasic stem", ROSE),
        (500, 120, 175, 88, "EfficientNeXt", "encoder", GOLD),
        (725, 104, 190, 120, "ResPE-CCTT", "semantic bridge", GREEN),
        (965, 120, 175, 88, "EfficientNeXt", "decoder", BLUE),
        (1190, 120, 150, 88, "Output", "tumor mask", TEAL),
    ]
    body = [
        rect(0, 0, 1420, 330, PAPER, rx=0),
        text(710, 54, "ResPECT-UNeXt Architecture Flow", 28, 800, INK),
        text(710, 82, "Local phase evidence is protected before compact support-guided context returns to the decoder.", 15, 400, MUTED),
    ]
    for idx, (x, y, w, h, title, subtitle, color) in enumerate(stages):
        body.append(rect(x, y, w, h, "#FFFFFF", "#E2E8F0", rx=18))
        body.append(rect(x, y, w, 8, color, rx=4))
        body.append(text(x + w / 2, y + 40, title, 18, 800, INK))
        body.append(text(x + w / 2, y + 66, subtitle, 14, 500, MUTED))
        if idx < len(stages) - 1:
            x2 = stages[idx + 1][0]
            body.append(line(x + w + 18, y + h / 2, x2 - 20, stages[idx + 1][1] + stages[idx + 1][3] / 2))
    body.append(tag("path", d="M 820 228 C 800 275, 615 280, 520 216", fill="none", stroke=GREEN, stroke_width=2.4, stroke_dasharray="7 6", marker_end="url(#arrow)"))
    body.append(text(705, 286, "bridge code guides decoder recovery", 14, 700, GREEN))
    return svg(1420, 330, "\n".join(body))


def pipeline() -> str:
    steps = [
        ("Load", "triphasic NIfTI or arrays"),
        ("Normalize", "nonzero z-score, clip [-5, 5]"),
        ("Infer", "Gaussian windows, overlap 0.25"),
        ("Select", "threshold 0.76"),
        ("Refine", "largest component"),
        ("Export", "mask and probability map"),
    ]
    body = [
        rect(0, 0, 1200, 300, "#FFFFFF", rx=0),
        text(600, 48, "Deployment Pathway", 27, 800, INK),
        text(600, 76, "The package follows the same inference stages documented for lesion-centered MinCrop volumes.", 15, 400, MUTED),
    ]
    for i, (title, subtitle) in enumerate(steps):
        x = 58 + i * 185
        body.append(rect(x, 125, 142, 94, "#F8FAFC", "#CBD5E1", rx=18))
        body.append(tag("circle", cx=x + 71, cy=122, r=18, fill=[BLUE, TEAL, GOLD, ROSE, GREEN, SLATE][i]))
        body.append(text(x + 71, 128, str(i + 1), 14, 800, "#FFFFFF"))
        body.append(text(x + 71, 164, title, 18, 800, INK))
        body.append(text(x + 71, 190, subtitle, 12, 500, MUTED))
        if i < len(steps) - 1:
            body.append(line(x + 154, 172, x + 174, 172, MUTED, 2.0))
    return svg(1200, 300, "\n".join(body))


def efficiency_chart() -> str:
    data = [
        ("MedNeXt 3D", 0.758, 0.7704, "#1F77B4"),
        ("V-Net 3D", 1.346, 0.7605, "#2CA02C"),
        ("3D U-Net", 1.147, 0.7407, "#FF7F0E"),
        ("Attention U-Net 3D", 1.159, 0.7345, "#9467BD"),
        ("TransUNet-3D Lite", 1.135, 0.7263, "#8C564B"),
        ("ResPECT-UNeXt", 0.975, 0.8237, ROSE),
    ]
    x_min, x_max = 0.70, 1.40
    y_min, y_max = 0.72, 0.83

    def sx(x: float) -> float:
        return 110 + (x - x_min) / (x_max - x_min) * 900

    def sy(y: float) -> float:
        return 420 - (y - y_min) / (y_max - y_min) * 300

    body = [
        rect(0, 0, 1120, 520, "#FFFFFF", rx=0),
        text(560, 44, "Accuracy-Cost View on I-SPY2 Test Set", 27, 800, INK),
        text(560, 72, "Dice point estimate versus parameter count under the shared benchmark protocol.", 15, 400, MUTED),
        line(110, 420, 1035, 420, "#CBD5E1", 2, False),
        line(110, 420, 110, 100, "#CBD5E1", 2, False),
    ]
    for tick in [0.8, 1.0, 1.2, 1.4]:
        x = sx(tick)
        body.append(line(x, 420, x, 428, "#94A3B8", 1.5, False))
        body.append(text(x, 452, f"{tick:.1f}", 13, 500, MUTED))
    for tick in [0.72, 0.75, 0.78, 0.81, 0.83]:
        y = sy(tick)
        body.append(line(102, y, 110, y, "#94A3B8", 1.5, False))
        body.append(text(82, y + 5, f"{tick:.2f}", 13, 500, MUTED, "end"))
        body.append(line(110, y, 1035, y, "#EEF2F7", 1, False))
    body.append(text(575, 492, "Parameters (millions)", 15, 700, INK))
    body.append(tag("text", "Test Dice", x=30, y=260, fill=INK, transform="rotate(-90 30 260)", **{"font-family": "Inter, Segoe UI, Arial, sans-serif", "font-size": 15, "font-weight": 700, "text-anchor": "middle"}))
    label_offsets = {
        "MedNeXt 3D": (10, -18),
        "V-Net 3D": (-8, -20),
        "3D U-Net": (12, -14),
        "Attention U-Net 3D": (12, 23),
        "TransUNet-3D Lite": (12, 18),
        "ResPECT-UNeXt": (12, -14),
    }
    for name, params, dice, color in data:
        x, y = sx(params), sy(dice)
        radius = 12 if name == "ResPECT-UNeXt" else 10
        body.append(tag("circle", cx=x, cy=y, r=radius, fill=color, opacity="0.95"))
        dx, dy = label_offsets[name]
        body.append(rect(x + dx - 4, y + dy - 17, max(76, len(name) * 8.2), 24, "#FFFFFF", color, rx=7, sw=1.5))
        body.append(text(x + dx, y + dy, name, 13, 700, color, "start"))
    return svg(1120, 520, "\n".join(body))


def main() -> None:
    write("readme_banner.svg", banner())
    write("architecture_flow.svg", architecture_flow())
    write("deployment_pathway.svg", pipeline())
    write("performance_efficiency.svg", efficiency_chart())


if __name__ == "__main__":
    main()
