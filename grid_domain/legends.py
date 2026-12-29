"""Shared color palette, voltage styling, persistent map legend, and hover tooltips."""

from __future__ import annotations

# High-contrast, color-vision-friendly palette paired with explicit text labels
HEX_CRITICAL = "#FF6B9E"
HEX_MODERATE = "#F5A623"
HEX_PRIME = "#56B4E9"
HEX_ACTIVE_HUB = "#56E39F"

PILLAR_CRITICAL_RGBA = [255, 107, 158, 255]
PILLAR_MODERATE_RGBA = [245, 166, 35, 245]
PILLAR_PRIME_RGBA = [86, 180, 233, 235]

ARC_CRITICAL_RGBA = [255, 107, 158, 210]
ARC_MODERATE_RGBA = [245, 166, 35, 205]
ARC_PRIME_RGBA = [86, 180, 233, 200]
ARC_TARGET_RGBA = [86, 227, 159, 210]

HUB_CORE_RGBA = [86, 227, 159, 255]
HUB_HALO_RGBA = [86, 227, 159, 180]

VOLTAGE_HIGH_RGBA = [255, 107, 158, 240]
VOLTAGE_MID_RGBA = [245, 166, 35, 235]
VOLTAGE_LOW_RGBA = [86, 180, 233, 230]


def get_voltage_color(voltage_kv: float) -> list[int]:
    """Map transmission line voltage (kV) to the shared RGBA palette."""
    val = float(voltage_kv or 0)
    if val >= 500:
        return list(VOLTAGE_HIGH_RGBA)
    if val >= 230:
        return list(VOLTAGE_MID_RGBA)
    return list(VOLTAGE_LOW_RGBA)


def get_voltage_width(voltage_kv: float) -> float:
    """Map transmission line voltage (kV) to consistent pixel line widths."""
    val = float(voltage_kv or 0)
    if val >= 500:
        return 7.0
    if val >= 230:
        return 4.5
    return 2.5


def build_map_legend_html(is_stress_mode: bool, show_arcs: bool = True) -> str:
    """Build an accessible persistent HTML map legend shared by both simulators.

    Always pairs color swatches and line thicknesses with explicit text labels.
    Uses rem typography for WCAG zoom compatibility.
    """
    if is_stress_mode:
        pillar_heading = "Candidate Sites — Grid Stress Index (0-100)"
        pillar_items = [
            (
                HEX_CRITICAL,
                "Critical Transmission Constraint (&gt;= 80 — Tall column; utility Make-Ready required)",
            ),
            (HEX_MODERATE, "Moderate Upgrade Needed (65-79 — Medium column)"),
            (HEX_MODERATE, "Moderate Upgrade Needed (65\u201379 — Medium column)"),
            (HEX_PRIME, "Prime Interconnection (&lt; 65 — Short column)"),
        ]
    else:
        pillar_heading = "Candidate Sites — Distance to Nearest Fast Charger"
        pillar_items = [
            (HEX_CRITICAL, "EV Charging Desert (&gt;= 2.00 mi — Tall column)"),
            (HEX_MODERATE, "Moderate Distance Gap (1.00-1.99 mi — Medium column)"),
            (HEX_MODERATE, "Moderate Distance Gap (1.00\u20131.99 mi — Medium column)"),
            (HEX_PRIME, "Well-Served (&lt; 1.00 mi — Short column)"),
        ]

    pillar_html = "".join(
        "<div style='display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;'>"
        f"<span style='display:inline-block;width:0.875rem;height:0.875rem;background:{hex_c};"
        "border:1px solid #f0f6fc;border-radius:0.15rem;flex-shrink:0;'></span>"
        f"<span>{label}</span></div>"
        for hex_c, label in pillar_items
    )

    arc_row = ""
    if show_arcs:
        arc_row = (
            "<div style='display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;'>"
            f"<span style='display:inline-block;width:1.75rem;height:0.2rem;"
            f"background:linear-gradient(90deg,{HEX_CRITICAL},{HEX_ACTIVE_HUB});"
            "border-radius:0.15rem;flex-shrink:0;'></span>"
            "<span>Charger Distance Connection (candidate site to nearest active hub)</span></div>"
        )

    return f"""
<div role="region" aria-label="Map Legend" style="background:#161b22;border:1px solid #6e7681;border-radius:0.5rem;padding:0.75rem 1rem;margin-bottom:0.65rem;color:#f0f6fc;font-size:0.8125rem;line-height:1.4;">
  <div style="font-weight:700;margin-bottom:0.5rem;letter-spacing:0.02em;">Map Legend — Status Tiers, Active Fast-Charging Hubs &amp; Transmission Voltages</div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(15rem,1fr));gap:0.875rem;">
    <div>
      <div style="font-weight:600;color:#c9d1d9;margin-bottom:0.25rem;">{pillar_heading}</div>
      {pillar_html}
    </div>
    <div>
      <div style="font-weight:600;color:#c9d1d9;margin-bottom:0.25rem;">Active Fast-Charging Hubs</div>
      <div style="display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;">
        <span style="display:inline-block;width:1rem;height:1rem;border:2px solid {HEX_ACTIVE_HUB};border-radius:50%;flex-shrink:0;box-sizing:border-box;display:inline-flex;align-items:center;justify-content:center;">
          <span style="display:block;width:0.375rem;height:0.375rem;background:{HEX_ACTIVE_HUB};border-radius:50%;"></span>
        </span>
        <span>Active DC Fast-Charging Hub (flat green marker + coverage ring)</span>
      </div>
      {arc_row}
    </div>
    <div>
      <div style="font-weight:600;color:#c9d1d9;margin-bottom:0.25rem;">Transmission Line Voltages (Line Width)</div>
      <div style="display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;"><span style="display:inline-block;width:1.75rem;height:0.44rem;background:{HEX_CRITICAL};border-radius:0.15rem;flex-shrink:0;"></span><span>&gt;= 500 kV (thick line)</span></div>
      <div style="display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;"><span style="display:inline-block;width:1.75rem;height:0.28rem;background:{HEX_MODERATE};border-radius:0.15rem;flex-shrink:0;"></span><span>230-499 kV (medium line)</span></div>
      <div style="display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;"><span style="display:inline-block;width:1.75rem;height:0.28rem;background:{HEX_MODERATE};border-radius:0.15rem;flex-shrink:0;"></span><span>230\u2013499 kV (medium line)</span></div>
      <div style="display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;"><span style="display:inline-block;width:1.75rem;height:0.16rem;background:{HEX_PRIME};border-radius:0.15rem;flex-shrink:0;"></span><span>&lt; 230 kV (thin line)</span></div>
    </div>
  </div>
</div>
""".strip()


def build_tooltip_html(include_iso_telemetry: bool = False) -> str:
    """Build a concise, unified hover tooltip for both simulators."""
    iso_rows = ""
    if include_iso_telemetry:
        iso_rows = (
            "<div style='margin-top:0.25rem;'>"
            "<span style='color:#9fb1c4;'>Balancing Authority:</span> "
            "<b style='color:#f0f6fc;'>{site_iso_name}</b> ({site_iso_code})<br/>"
            "<span style='color:#9fb1c4;'>Regional Load:</span> "
            "<b style='color:#f0f6fc;'>{site_load_display}</b>"
            "</div>"
        )

    return (
        "<div style='font-family:system-ui,-apple-system,sans-serif;padding:0.5rem 0.65rem;"
        "font-size:0.8125rem;line-height:1.4;max-width:20rem;'>"
        "<div style='font-weight:700;font-size:0.9rem;color:#79c0ff;margin-bottom:0.2rem;'>{site_title}</div>"
        "<div><span style='color:#9fb1c4;'>Status:</span> <b style='color:#f0f6fc;'>{status}</b></div>"
        "<div><span style='color:#9fb1c4;'>Nearest Fast Charger:</span> <b style='color:#f0f6fc;'>{dist_miles_str} mi</b></div>"
        "<div><span style='color:#9fb1c4;'>Nearest Transmission Line:</span> <b style='color:#f0f6fc;'>{trans_dist_miles_str} mi</b></div>"
        "<div><span style='color:#9fb1c4;'>Grid Stress Index:</span> <b style='color:#f0f6fc;'>{stress_display}</b></div>"
        f"{iso_rows}"
        "<div style='margin-top:0.35rem;color:#9fb1c4;font-style:italic;'>"
        "Click to inspect the full Site Dossier and CAPEX breakdown."
        "</div>"
        "</div>"
    )
