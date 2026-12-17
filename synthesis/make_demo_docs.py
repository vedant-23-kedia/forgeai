"""Builds the pdf/csv demo documents from the synthesized markdown sources in synthesis/*_src.

The markdown text itself was written by an LLM from the prompts in synthesis/PROMPTS.md.
This script only does the formatting (md -> pdf) and builds the catalogue csv.

    python synthesis/make_demo_docs.py
"""
import csv
import re
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent
DEMOS = ROOT.parent / "demos"


def md_to_pdf(src: Path, dst: Path):
    ss = getSampleStyleSheet()
    title = ParagraphStyle("t", parent=ss["Title"], fontSize=16, spaceAfter=8)
    h = ParagraphStyle("h", parent=ss["Heading3"], fontSize=11.5, spaceBefore=10, spaceAfter=3)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14)
    story = []
    for line in src.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        esc = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if line.startswith("# "):
            story.append(Paragraph(esc[2:], title))
        elif re.match(r"^\d+\.\s+[A-Z]", line) and len(line) < 70:
            story.append(Paragraph(esc, h))
        else:
            story.append(Paragraph(esc, body))
            story.append(Spacer(1, 2))
    dst.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(dst), pagesize=A4, leftMargin=22 * mm, rightMargin=22 * mm,
                      topMargin=20 * mm, bottomMargin=20 * mm, title=src.stem).build(story)


# part_no, description, category, supplier, unit_price_usd, stock_qty, lead_time_days, min_order_qty, criticality
PARTS = [
    ("NM-1001", "Fuel injector nozzle, main engine MAN B&W 6S50", "Engine", "Nordmar", 412.00, 18, 0, 6, "A"),
    ("NM-1002", "Piston ring set, 50cm bore", "Engine", "Nordmar", 985.50, 4, 0, 2, "A"),
    ("NM-1003", "Cylinder liner, 50cm bore", "Engine", "Nordmar", 6240.00, 0, 56, 1, "A"),
    ("NM-1004", "Turbocharger cartridge assembly", "Engine", "Nordmar", 11800.00, 0, 70, 1, "A"),
    ("NM-1005", "Exhaust valve spindle", "Engine", "Nordmar", 2150.00, 3, 0, 1, "A"),
    ("NM-1006", "Fuel pump plunger and barrel", "Engine", "Nordmar", 1320.00, 5, 0, 2, "A"),
    ("NM-1007", "Lube oil filter element, 25 micron", "Engine", "Nordmar", 68.40, 120, 0, 24, "B"),
    ("NM-1008", "Fuel oil filter element, 10 micron", "Engine", "Nordmar", 54.90, 96, 0, 24, "B"),
    ("NM-1009", "Air cooler gasket kit", "Engine", "Nordmar", 143.00, 22, 0, 4, "C"),
    ("NM-1010", "Crankcase relief valve", "Engine", "Nordmar", 877.00, 2, 0, 2, "A"),
    ("NM-2001", "Centrifugal pump mechanical seal, 65mm", "Pumps", "Nordmar", 238.00, 14, 0, 4, "B"),
    ("NM-2002", "Ballast pump impeller, bronze", "Pumps", "Nordmar", 1760.00, 2, 0, 1, "A"),
    ("NM-2003", "Bilge pump motor, 7.5kW", "Pumps", "Nordmar", 3480.00, 0, 42, 1, "B"),
    ("NM-2004", "Oily water separator filter cartridge", "Pumps", "Nordmar", 312.00, 30, 0, 6, "A"),
    ("NM-2005", "Sea water cooling pump bearing set", "Pumps", "Nordmar", 196.50, 17, 0, 4, "B"),
    ("NM-2006", "Fresh water generator ejector nozzle", "Pumps", "Nordmar", 455.00, 6, 0, 2, "C"),
    ("NM-3001", "Alternator carbon brush set", "Electrical", "Nordmar", 87.00, 40, 0, 10, "B"),
    ("NM-3002", "Emergency generator starter motor", "Electrical", "Nordmar", 2290.00, 1, 0, 1, "A"),
    ("NM-3003", "Circuit breaker, 630A, 3-pole", "Electrical", "Nordmar", 1485.00, 3, 0, 1, "B"),
    ("NM-3004", "Navigation light LED lamp, masthead", "Electrical", "Nordmar", 129.00, 28, 0, 6, "A"),
    ("NM-3005", "Gyrocompass repeater unit", "Electrical", "Nordmar", 4120.00, 0, 63, 1, "A"),
    ("NM-3006", "Insulation resistance tester", "Electrical", "Nordmar", 640.00, 5, 0, 1, "C"),
    ("PS-4001", "Mooring rope, 64mm polypropylene, 220m", "Deck", "Pacifica", 1890.00, 12, 0, 2, "B"),
    ("PS-4002", "Mooring winch brake lining set", "Deck", "Pacifica", 745.00, 6, 0, 2, "A"),
    ("PS-4003", "Anchor chain shackle, 76mm", "Deck", "Pacifica", 410.00, 9, 0, 2, "A"),
    ("PS-4004", "Hatch cover rubber packing, per metre", "Deck", "Pacifica", 38.50, 600, 0, 100, "B"),
    ("PS-4005", "Cargo crane wire rope, 32mm, 150m", "Deck", "Pacifica", 2760.00, 4, 0, 1, "B"),
    ("PS-4006", "Pilot ladder, 9m, certified", "Deck", "Pacifica", 520.00, 10, 0, 2, "A"),
    ("PS-4007", "Deck paint, marine grade, 20L", "Deck", "Pacifica", 214.00, 85, 0, 10, "C"),
    ("PS-4008", "Gangway net, 12m", "Deck", "Pacifica", 175.00, 7, 0, 2, "C"),
    ("PS-5001", "Lifejacket, SOLAS approved, adult", "Safety", "Pacifica", 62.00, 140, 0, 20, "A"),
    ("PS-5002", "Lifebuoy with self-igniting light", "Safety", "Pacifica", 118.00, 32, 0, 6, "A"),
    ("PS-5003", "Portable fire extinguisher, 9kg dry powder", "Safety", "Pacifica", 96.00, 55, 0, 10, "A"),
    ("PS-5004", "Immersion suit, adult, large", "Safety", "Pacifica", 340.00, 18, 0, 4, "A"),
    ("PS-5005", "Lifeboat hydrostatic release unit", "Safety", "Pacifica", 285.00, 8, 0, 2, "A"),
    ("PS-5006", "EPIRB 406MHz beacon", "Safety", "Pacifica", 1180.00, 0, 35, 1, "A"),
    ("PS-5007", "First aid kit, ship category B", "Safety", "Pacifica", 210.00, 20, 0, 4, "B"),
    ("PS-5008", "Breathing apparatus cylinder, 6.8L", "Safety", "Pacifica", 690.00, 6, 0, 2, "A"),
    ("PS-6001", "Engine room coverall, flame retardant", "Stores", "Pacifica", 46.00, 210, 0, 30, "C"),
    ("PS-6002", "Safety helmet, white", "Stores", "Pacifica", 19.50, 300, 0, 50, "C"),
    ("PS-6003", "Cleaning rags, 10kg bale", "Stores", "Pacifica", 27.00, 90, 0, 10, "C"),
    ("PS-6004", "Marine grease, 18kg pail", "Stores", "Pacifica", 133.00, 40, 0, 6, "B"),
]


def build_csv(dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["part_no", "description", "category", "supplier", "unit_price_usd", "stock_qty",
                    "lead_time_days", "min_order_qty", "criticality"])
        w.writerows(PARTS)


if __name__ == "__main__":
    for src in sorted((ROOT / "hr_src").glob("*.md")):
        md_to_pdf(src, DEMOS / "hr_policy" / "docs" / (src.stem + ".pdf"))
    for src in sorted((ROOT / "spares_src").glob("*.md")):
        md_to_pdf(src, DEMOS / "ship_spares" / "docs" / (src.stem + ".pdf"))
    build_csv(DEMOS / "ship_spares" / "docs" / "spares_catalogue.csv")
    print("demo documents written under", DEMOS)
