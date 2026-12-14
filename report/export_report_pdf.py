"""Standalone Markdown -> Print HTML -> Headless Edge PDF Exporter for EQlizer Technical Report."""
from __future__ import annotations

import base64
import html
import re
import subprocess
import zlib
from pathlib import Path

EDGE_PATHS = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
)


def _format_inline(text: str) -> str:
    # Extract inline code spans first so bold/italic & LaTeX never split across code backticks
    code_tokens: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        idx = len(code_tokens)
        code_tokens.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    text = re.sub(r"`([^`]+)`", _stash_code, text)

    # Replace simple inline LaTeX markers used in prose with crisp Unicode equivalents
    latex_map = {
        r"$\Delta_{\max}$": "Δ_max",
        r"$\Delta$": "Δ",
        r"$r_{\text{prevent}}$": "<i>r</i><sub>prevent</sub>",
        r"$\rho$": "ρ",
        r"$W_\sigma$": "W_σ",
        r"$\to$": "→",
        r"$\alpha$": "α",
        r"$\pm$": "±",
        r"$\approx$": "≈",
        r"$\ge$": "≥",
        r"$\le$": "≤",
    }
    for k, v in latex_map.items():
        text = text.replace(k, v)
    # Also handle LaTeX commands inside compound $...$ or bare prose expressions
    latex_regex_map = (
        (r"\\ge\b", "≥"),
        (r"\\le\b", "≤"),
        (r"\\Delta_\{?\\max\}?", "Δ_max"),
        (r"\\Delta\b", "Δ"),
        (r"\\rho\b", "ρ"),
        (r"\\to\b", "→"),
        (r"\\alpha\b", "α"),
        (r"\\pm\b", "±"),
        (r"\\approx\b", "≈"),
    )
    for pat, repl in latex_regex_map:
        text = re.sub(pat, repl, text)
    # Strip any remaining single-$ inline math delimiters cleanly
    text = re.sub(r"\$([^$]+)\$", r"\1", text)

    # Stash markdown links before bold/italic matching so **bold [link](url):** doesn't split across slices
    link_tokens: list[str] = []

    def _stash_link(match: re.Match[str]) -> str:
        idx = len(link_tokens)
        label_html = _format_plain_text(match.group(1))
        url = match.group(2).strip()
        if url.startswith(("http://", "https://")):
            link_html = f'<a href="{html.escape(url, quote=True)}">{label_html}</a>'
        else:
            link_html = f"<code>{label_html}</code>"
        link_tokens.append(link_html)
        return f"\x00LINK{idx}\x00"

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _stash_link, text)

    rendered = _format_plain_text(text)
    for idx, link_html in enumerate(link_tokens):
        rendered = rendered.replace(f"\x00LINK{idx}\x00", link_html)
    for idx, code_html in enumerate(code_tokens):
        rendered = rendered.replace(f"\x00CODE{idx}\x00", code_html)
    return rendered


def _format_plain(text: str) -> str:
    tokens: list[str] = []
    pos = 0
    for m in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", text):
        tokens.append(_format_plain_text(text[pos : m.start()]))
        label_html = _format_plain_text(m.group(1))
        url = m.group(2).strip()
        if url.startswith(("http://", "https://")):
            tokens.append(f'<a href="{html.escape(url, quote=True)}">{label_html}</a>')
        else:
            tokens.append(f"<code>{label_html}</code>")
        pos = m.end()
    tokens.append(_format_plain_text(text[pos:]))
    return "".join(tokens)


def _format_plain_text(text: str) -> str:
    escaped = html.escape(text, quote=False)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<em>\1</em>", escaped)
    return escaped


def _embed_image(img_path: Path) -> str:
    if not img_path.exists():
        return ""
    ext = img_path.suffix.lstrip(".").lower() or "png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/{ext};base64,{b64}"


def markdown_to_html(md_text: str, base_dir: Path) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    in_ul = False
    in_ol = False

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            close_lists()
            i += 1
            continue

        if stripped == "---":
            close_lists()
            out.append("<hr/>")
            i += 1
            continue

        img_m = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if img_m:
            close_lists()
            alt, rel = img_m.group(1), img_m.group(2)
            src = _embed_image((base_dir / rel).resolve())
            if src:
                out.append(
                    f'<figure><img src="{src}" alt="{html.escape(alt)}" />'
                    f"<figcaption>{_format_inline(alt)}</figcaption></figure>"
                )
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            close_lists()
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            aligns_raw = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = [
                ("right" if a.endswith(":") and not a.startswith(":") else "center" if a.startswith(":") and a.endswith(":") else "left")
                for a in aligns_raw
            ]
            out.append("<table><thead><tr>")
            for idx, h in enumerate(headers):
                al = aligns[idx] if idx < len(aligns) else "left"
                out.append(f'<th style="text-align:{al}">{_format_inline(h)}</th>')
            out.append("</tr></thead><tbody>")
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                out.append("<tr>")
                for idx, c in enumerate(cells):
                    al = aligns[idx] if idx < len(aligns) else "left"
                    out.append(f'<td style="text-align:{al}">{_format_inline(c)}</td>')
                out.append("</tr>")
                i += 1
            out.append("</tbody></table>")
            continue

        h_m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if h_m:
            close_lists()
            lvl = len(h_m.group(1))
            out.append(f"<h{lvl}>{_format_inline(h_m.group(2))}</h{lvl}>")
            i += 1
            continue

        if stripped.startswith("> "):
            close_lists()
            bq_lines = [stripped[2:]]
            i += 1
            while i < len(lines) and lines[i].strip().startswith("> "):
                bq_lines.append(lines[i].strip()[2:])
                i += 1
            out.append(f"<blockquote>{' '.join(_format_inline(x) for x in bq_lines)}</blockquote>")
            continue

        if stripped.startswith("- "):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_format_inline(stripped[2:])}</li>")
            i += 1
            continue

        ol_m = re.match(r"^\d+\.\s+(.*)$", stripped)
        if ol_m:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{_format_inline(ol_m.group(1))}</li>")
            i += 1
            continue

        close_lists()
        para = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith(("#", "|", "- ", "> ", "!["))
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para.append(nxt)
            i += 1
        out.append(f"<p>{' '.join(_format_inline(p) for p in para)}</p>")

    close_lists()
    body = "\n".join(out)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>EQlizer Technical Report</title>
<style>
  @page {{ size: A4; margin: 10mm 11mm; }}
  body {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.6pt;
    line-height: 1.30;
    color: #1a202c;
    margin: 0;
    padding: 0;
  }}
  h1 {{ font-size: 13.5pt; margin: 0 0 4pt 0; color: #0f2942; border-bottom: 1.5pt solid #0f2942; padding-bottom: 3pt; }}
  h2 {{ font-size: 10.2pt; margin: 8pt 0 3pt 0; color: #0f2942; page-break-after: avoid; }}
  h3 {{ font-size: 9.0pt; margin: 5pt 0 2pt 0; color: #1e3a5f; page-break-after: avoid; }}
  p {{ margin: 2pt 0 4pt 0; }}
  ul, ol {{ margin: 2pt 0 4pt 14pt; padding: 0; }}
  li {{ margin: 1.5pt 0; }}
  hr {{ border: none; border-top: 0.7pt solid #cbd5e0; margin: 5pt 0; }}
  blockquote {{ margin: 3pt 0; padding: 3pt 8pt; background: #f7fafc; border-left: 2.5pt solid #2b6cb0; font-size: 8.2pt; page-break-inside: avoid; }}
  code {{ font-family: Consolas, monospace; font-size: 7.7pt; background: #edf2f7; padding: 0.5pt 2.5pt; border-radius: 2pt; }}
  table {{ width: 100%; border-collapse: collapse; margin: 4pt 0 5pt 0; font-size: 7.7pt; page-break-inside: avoid; }}
  th, td {{ border: 0.5pt solid #cbd5e0; padding: 2.5pt 4pt; vertical-align: top; }}
  th {{ background: #edf2f7; font-weight: 600; color: #1a202c; }}
  figure {{ margin: 4pt 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 90%; max-height: 155pt; border: 0.5pt solid #cbd5e0; }}
  figcaption {{ font-size: 7.4pt; color: #4a5568; margin-top: 2pt; }}
</style>
</head>
<body>
{body}
</body>
</html>"""


def count_pdf_pages(pdf_path: Path) -> int:
    """Count exact PDF pages from uncompressed objects or FlateDecode /Pages streams."""
    raw = pdf_path.read_bytes()
    direct = re.findall(rb"/Type\s*/Page\b", raw)
    if direct:
        return len(direct)
    # Fallback: scan decompressed object streams if Page objects are compressed
    pages = 0
    for m in re.finditer(rb"/Count\s+(\d+)", raw):
        pages = max(pages, int(m.group(1)))
    if pages:
        return pages
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        try:
            dec = zlib.decompress(m.group(1))
            pages += len(re.findall(rb"/Type\s*/Page\b", dec))
        except Exception:
            pass
    return pages


def export_report_pdf(md_path: Path, pdf_path: Path) -> int:
    browser = next((p for p in EDGE_PATHS if p.exists()), None)
    if browser is None:
        raise FileNotFoundError("No Chromium/Edge executable found for headless PDF export")

    html_str = markdown_to_html(md_path.read_text(encoding="utf-8"), md_path.parent)
    html_path = md_path.with_suffix(".print.html")
    html_path.write_text(html_str, encoding="utf-8")
    try:
        subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path.resolve()}",
                html_path.resolve().as_uri(),
            ],
            check=True,
            capture_output=True,
        )
    finally:
        if html_path.exists():
            html_path.unlink()

    pages = count_pdf_pages(pdf_path)
    print(f"Exported {pdf_path} ({pages} pages, {pdf_path.stat().st_size:,} bytes)")
    return pages


if __name__ == "__main__":
    rep = Path(__file__).resolve().parent
    n_pages = export_report_pdf(rep / "EQlizer_Report.md", rep / "EQlizer_Report.pdf")
    if n_pages < 1 or n_pages > 6:
        raise SystemExit(f"Expected 1..6 PDF pages, got {n_pages}")
