"""Shared Markdown -> PDF rendering for auto-generated reports (model card, selection report).

Renders headings, bullet lists, and GitHub-style pipe tables (via fpdf2's built-in
table() API) from plain Markdown text. Not a general Markdown renderer — just enough
for the report formats this project generates.
"""

from pathlib import Path

from fpdf import FPDF


def ascii_safe(text: str) -> str:
    """fpdf2's core Helvetica font only supports latin-1; degrade unicode punctuation gracefully."""
    return (
        text.replace("—", "-")
        .replace("–", "-")
        .replace("→", "->")
        .encode("latin-1", errors="replace")
        .decode("latin-1")
    )


def markdown_to_pdf(md_text: str, out_path: Path):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    width = pdf.epw

    lines = md_text.splitlines()
    i = 0

    if i < len(lines) and lines[i].startswith("# "):
        pdf.set_font("Helvetica", "B", 16)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(width, 10, ascii_safe(lines[i][2:]), markdown=True)
        pdf.ln(2)
        i += 1

    pdf.set_font("Helvetica", size=11)
    while i < len(lines):
        line = ascii_safe(lines[i])
        pdf.set_x(pdf.l_margin)
        if line.startswith("# "):
            i += 1
            continue
        elif line.startswith("## "):
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 13)
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(width, 8, line[3:], markdown=True)
            pdf.set_font("Helvetica", size=11)
            i += 1
        elif line.startswith("|"):
            # Markdown table: collect header + separator + all row lines, render as a real PDF table.
            table_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                table_lines.append(ascii_safe(lines[i]))
                i += 1
            rows = [
                [cell.strip() for cell in tl.strip("|").split("|")]
                for tl in table_lines
                if not set(tl.replace("|", "").strip()) <= {"-", " "}
            ]
            pdf.set_font("Helvetica", size=9)
            with pdf.table(width=width) as pdf_table:
                for row in rows:
                    pdf_table.row(row)
            pdf.set_font("Helvetica", size=11)
            pdf.ln(2)
        elif line.startswith("- "):
            pdf.multi_cell(width, 6, f"  * {line[2:]}", markdown=True)
            i += 1
        elif line.strip() == "":
            pdf.ln(2)
            i += 1
        else:
            pdf.multi_cell(width, 6, line, markdown=True)
            i += 1
    pdf.output(str(out_path))
