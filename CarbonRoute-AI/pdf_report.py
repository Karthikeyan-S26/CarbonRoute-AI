"""ReportLab one-click PDF generator for CarbonRoute-AI."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_DIR = Path(__file__).resolve().parent
RUPEE = "\u20b9"

_FONT_REGISTERED = False
_BASE_FONT = "Helvetica"
_BOLD_FONT = "Helvetica-Bold"
_UNICODE_CURRENCY = False


def _register_fonts() -> None:
    """Use a Unicode TTF when available so the rupee symbol renders cleanly."""
    global _FONT_REGISTERED, _BASE_FONT, _BOLD_FONT, _UNICODE_CURRENCY
    if _FONT_REGISTERED:
        return
    _FONT_REGISTERED = True

    candidates = [
        (Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\arialbd.ttf")),
        (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ),
    ]
    for regular, bold in candidates:
        if regular.exists():
            try:
                pdfmetrics.registerFont(TTFont("CarbonSans", str(regular)))
                _BASE_FONT = "CarbonSans"
                if bold.exists():
                    pdfmetrics.registerFont(TTFont("CarbonSans-Bold", str(bold)))
                    _BOLD_FONT = "CarbonSans-Bold"
                else:
                    _BOLD_FONT = "CarbonSans"
                _UNICODE_CURRENCY = True
                return
            except Exception:
                continue


def _money(value: float) -> str:
    symbol = RUPEE if _UNICODE_CURRENCY else "Rs. "
    return f"{symbol}{float(value):,.2f}"


def _get(item: Dict[str, Any], *keys: str, default: Any = 0.0) -> Any:
    """Read the first present key from a flexible dict payload."""
    for key in keys:
        if key in item and item[key] is not None:
            return item[key]
    return default


def _number(value: Any, decimals: int = 2, suffix: str = "") -> str:
    try:
        return f"{float(value):.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def _make_styles() -> Dict[str, ParagraphStyle]:
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "CarbonTitle", parent=styles["Title"], fontName=_BOLD_FONT,
            fontSize=15, leading=19, alignment=TA_CENTER, textColor=colors.HexColor("#0f3d3e"),
        ),
        "subtitle": ParagraphStyle(
            "CarbonSubtitle", parent=styles["Normal"], fontName=_BASE_FONT,
            fontSize=9, leading=12, alignment=TA_CENTER, textColor=colors.HexColor("#52606d"),
        ),
        "section": ParagraphStyle(
            "CarbonSection", parent=styles["Heading2"], fontName=_BOLD_FONT,
            fontSize=11, leading=14, alignment=TA_LEFT, textColor=colors.HexColor("#0f3d3e"),
            spaceBefore=8, spaceAfter=4,
        ),
        "cell": ParagraphStyle(
            "CarbonCell", parent=styles["Normal"], fontName=_BASE_FONT,
            fontSize=8, leading=10, alignment=TA_LEFT,
        ),
        "cell_right": ParagraphStyle(
            "CarbonCellRight", parent=styles["Normal"], fontName=_BASE_FONT,
            fontSize=8, leading=10, alignment=TA_CENTER,
        ),
        "footer": ParagraphStyle(
            "CarbonFooter", parent=styles["Normal"], fontName=_BASE_FONT,
            fontSize=7.5, leading=10, alignment=TA_CENTER, textColor=colors.HexColor("#6b7280"),
        ),
    }


def _table_style(header_bg: str = "#0f3d3e", row_bg: str = "#f4f8f8") -> TableStyle:
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), _BOLD_FONT),
        ("FONTNAME", (0, 1), (-1, -1), _BASE_FONT),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(row_bg)]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5d5")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ])


def _status_color(status: str) -> Any:
    key = str(status).upper()
    if key == "GREEN":
        return colors.HexColor("#146c43")
    if key == "YELLOW":
        return colors.HexColor("#9a6700")
    return colors.HexColor("#b42318")


def _extract_comparison(
    comparison_data: Dict[str, Any],
) -> Dict[str, Dict[str, float]]:
    """Normalize comparison payload into ``{'baseline': {...}, 'ai': {...}}``."""
    baseline = _get(comparison_data, "baseline", "shortest_path", default={})
    ai = _get(comparison_data, "carbon_ai", "ai", "carbonroute_ai", default={})
    if not isinstance(baseline, dict):
        baseline = {}
    if not isinstance(ai, dict):
        ai = {}

    # Support flat summary_stats dicts (ai_co2_kg / baseline_co2_kg / ...).
    if not baseline and "baseline_co2_kg" in comparison_data:
        baseline = {
            "total_co2_kg": comparison_data.get("baseline_co2_kg", 0.0),
            "total_cost_inr": comparison_data.get("baseline_cost_inr", 0.0),
            "avg_wait_min": comparison_data.get("baseline_avg_wait_min", 0.0),
            "trips": comparison_data.get("baseline_trips", 0),
        }
    if not ai and "ai_co2_kg" in comparison_data:
        ai = {
            "total_co2_kg": comparison_data.get("ai_co2_kg", 0.0),
            "total_cost_inr": comparison_data.get("ai_cost_inr", 0.0),
            "avg_wait_min": comparison_data.get("ai_avg_wait_min", 0.0),
            "trips": comparison_data.get("ai_trips", 0),
        }
    return {"baseline": baseline, "ai": ai}


def generate_pdf_report(
    summary_stats: Dict[str, Any],
    stations_snapshot: Sequence[Dict[str, Any]],
    comparison_data: Dict[str, Any],
    output_path: Union[str, Path] = "carbonroute_report.pdf",
) -> str:
    """Generate a clean IEEE-style PDF report and return its file path."""
    _register_fonts()
    styles = _make_styles()

    path = Path(output_path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_DIR / path
    path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="CarbonRoute AI - Daily Carbon & Grid Optimization Report",
        author="CarbonRoute-AI",
    )
    usable_width = A4[0] - 32 * mm
    story: List[Any] = []

    # Header
    story.append(Paragraph("CarbonRoute AI \u2014 Daily Carbon &amp; Grid Optimization Report", styles["title"]))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "Carbon-Aware EV Routing &amp; V2G Scheduling | IEEE 33-Bus + CEF + GCN-PPO",
        styles["subtitle"],
    ))
    story.append(Paragraph(
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        styles["subtitle"],
    ))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#0f3d3e")))

    # 1. Key KPIs
    co2_saved = float(_get(summary_stats, "co2_saved_kg", "total_co2_saved_kg", default=0.0))
    co2_pct = float(_get(summary_stats, "co2_saved_pct", "co2_saved_percent", default=0.0))
    cost_saved = float(_get(summary_stats, "cost_saved_inr", "total_cost_saved_inr", default=0.0))
    cost_pct = float(_get(summary_stats, "cost_saved_pct", "cost_saved_percent", default=0.0))
    overloads = int(_get(summary_stats, "overload_events", "total_overload_events", default=0))
    v2g_sessions = int(_get(summary_stats, "v2g_sessions", "total_v2g_sessions", default=0))

    story.append(Paragraph("1. Key Performance Indicators", styles["section"]))
    kpi_data = [
        ["Metric", "Achieved Impact"],
        ["Total CO2 Saved", f"{co2_saved:.2f} kg ({co2_pct:+.1f}%)"],
        ["Total Cost Saved", f"{_money(cost_saved)} ({cost_pct:+.1f}%)"],
        ["Overload Events", f"{overloads}"],
        ["V2G Sessions", f"{v2g_sessions}"],
        ["Logged Trips", f"{int(_get(summary_stats, 'total_trips', default=0))}"],
    ]
    kpi_table = Table(kpi_data, colWidths=[usable_width * 0.52, usable_width * 0.48])
    kpi_table.setStyle(_table_style())
    story.append(kpi_table)

    # 2. Station status
    story.append(Paragraph("2. Current Charging Station Status", styles["section"]))
    station_header = [
        "Station Name", "Grid Bus", "Live NCI\n(gCO2/kWh)", f"Tariff\n({RUPEE if _UNICODE_CURRENCY else 'Rs.'}/kWh)",
        "Voltage\n(p.u.)", "Queue", "Status",
    ]
    station_rows: List[List[Any]] = [station_header]
    for station in stations_snapshot or []:
        name = str(_get(station, "Name", "name", default="Unknown"))
        status = str(_get(station, "Status", "status", default="GREEN"))
        station_rows.append([
            Paragraph(name, styles["cell"]),
            str(_get(station, "Grid Bus", "grid_bus", default="-")),
            _number(_get(station, "Live NCI (gCO2/kWh)", "nci", default=0.0), 1),
            _number(_get(station, f"Tariff ({RUPEE}/kWh)", "tariff_inr", "Tariff (Rs./kWh)", default=0.0), 2),
            _number(_get(station, "Voltage (p.u.)", "voltage_pu", default=1.0), 3),
            str(_get(station, "Queue", "queue", default=0)),
            Paragraph(f'<font color="#{_status_color(status).hexval()[2:]}"><b>{status}</b></font>', styles["cell_right"]),
        ])
    if len(station_rows) == 1:
        station_rows.append(["No station data", "-", "-", "-", "-", "-", "-"])

    station_table = Table(
        station_rows,
        colWidths=[w * usable_width for w in (0.28, 0.08, 0.15, 0.13, 0.12, 0.09, 0.15)],
        repeatRows=1,
    )
    station_table.setStyle(_table_style())
    story.append(station_table)

    # 3. Baseline vs CarbonRoute AI
    story.append(Paragraph("3. Shortest-Path Baseline vs. CarbonRoute AI (GCN-PPO)", styles["section"]))
    comp = _extract_comparison(comparison_data)
    base, ai = comp["baseline"], comp["ai"]
    comparison_rows = [
        ["Metric", "Shortest-Path Baseline", "CarbonRoute AI (GCN-PPO)"],
        ["Total CO2 (kg)", _number(_get(base, "total_co2_kg", default=0.0), 2),
         _number(_get(ai, "total_co2_kg", default=0.0), 2)],
        ["Total Cost (" + ("Rs." if not _UNICODE_CURRENCY else RUPEE) + ")",
         _number(_get(base, "total_cost_inr", default=0.0), 2),
         _number(_get(ai, "total_cost_inr", default=0.0), 2)],
        ["Avg Wait Time (min)", _number(_get(base, "avg_wait_min", default=0.0), 2),
         _number(_get(ai, "avg_wait_min", default=0.0), 2)],
        ["Overload Events", str(_get(base, "overload_events", default=0)),
         str(_get(ai, "overload_events", default=0))],
        ["V2G Sessions", str(_get(base, "v2g_sessions", default=0)),
         str(_get(ai, "v2g_sessions", default=0))],
    ]
    comparison_table = Table(
        comparison_rows,
        colWidths=[usable_width * 0.40, usable_width * 0.30, usable_width * 0.30],
        repeatRows=1,
    )
    comparison_table.setStyle(_table_style())
    story.append(comparison_table)

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5d5")))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "CarbonRoute-AI | Pandapower IEEE 33-bus &middot; Carbon Emission Flow &middot; "
        "Parameter-Sharing GCN-PPO &middot; Indian ToD Tariffs",
        styles["footer"],
    ))

    doc.build(story)
    return str(path)


if __name__ == "__main__":
    demo_summary = {
        "co2_saved_kg": 116.85, "co2_saved_pct": 17.9,
        "cost_saved_inr": 1166.48, "cost_saved_pct": 12.7,
        "overload_events": 0, "v2g_sessions": 5, "total_trips": 60,
    }
    demo_stations = [
        {"Name": "#1 Chennai Guindy Fast Hub", "Grid Bus": 2, "Live NCI (gCO2/kWh)": 276.4,
         f"Tariff ({RUPEE}/kWh)": 6.0, "Voltage (p.u.)": 0.996, "Queue": 3, "Status": "YELLOW"},
        {"Name": "#2 Coimbatore Gandhipuram Solar Hub", "Grid Bus": 18, "Live NCI (gCO2/kWh)": 160.2,
         f"Tariff ({RUPEE}/kWh)": 6.0, "Voltage (p.u.)": 1.0, "Queue": 1, "Status": "GREEN"},
    ]
    demo_comp = {
        "baseline": {"total_co2_kg": 651.89, "total_cost_inr": 9163.84, "avg_wait_min": 2.70},
        "carbon_ai": {"total_co2_kg": 535.04, "total_cost_inr": 7997.36, "avg_wait_min": 4.20},
    }
    print(generate_pdf_report(demo_summary, demo_stations, demo_comp))
