"""Schematic SVG map of the simulated district. The dataset has no coordinates, so the layout is not a real place."""
from __future__ import annotations

from typing import Callable, Mapping

from demo.charts import building_status
from demo.simulation import BUILDINGS

STATUS = {"Too hot": "#ec4647", "Too cold": "#257de0", "Comfortable": "#008a17", "Empty": "#666666"}
INK, MUTED, LINE = "#191919", "#666666", "#c2c2c2"
IMPORT, EXPORT = "#666666", "#6a4ce2"
SUN, BATTERY, TANK = "#f2a600", "#00b894", "#f47230"
STREET_Y, GRID_X, GAUGE_HEIGHT = 300, 100, 56
POSITIONS = [(300, 50), (555, 50), (810, 50), (300, 372), (555, 372), (810, 372)]  # top of each home


def _text(x, y, text, size=14, colour=INK, anchor="middle", weight="normal") -> str:
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{colour}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{text}</text>')


def _line(x1, y1, x2, y2, colour, width) -> str:
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{colour}" stroke-width="{width:.1f}"/>'


def _arrow(x, y, up: bool, colour: str) -> str:
    tip, base = (y - 9, y + 7) if up else (y + 9, y - 7)
    return f'<polygon points="{x},{tip} {x - 9},{base} {x + 9},{base}" fill="{colour}"/>'


def _gauge(x, y, share: float, colour: str, label: str, value: str) -> str:
    height = GAUGE_HEIGHT * min(max(share, 0.0), 1.0)
    return (f'<rect class="gauge" x="{x - 9}" y="{y + GAUGE_HEIGHT - height:.1f}" width="18" height="{height:.1f}" '
            f'fill="{colour}"/>'
            f'<rect x="{x - 9}" y="{y}" width="18" height="{GAUGE_HEIGHT}" rx="3" fill="none" stroke="{MUTED}"/>'
            + _text(x, y - 6, label, 13, MUTED) + _text(x, y + GAUGE_HEIGHT + 16, value, 13))


def _home(x, y, number: int, colour: str, solar: float, solar_text: str, lines: tuple[str, str, str],
          battery: tuple[float, str], tank: tuple[float, str]) -> str:
    """One home: tinted by comfort, solar panel brightness by output, battery and hot-water gauges beside it."""
    return "".join((
        _text(x, y + 12, f"Building {number}", 16, weight="bold"),
        f'<polygon points="{x - 72},{y + 62} {x},{y + 22} {x + 72},{y + 62}" fill="{colour}" fill-opacity="0.35" '
        f'stroke="{colour}" stroke-width="2"/>',
        f'<rect x="{x - 60}" y="{y + 62}" width="120" height="76" fill="{colour}" fill-opacity="0.12" '
        f'stroke="{colour}" stroke-width="2"/>',
        f'<polygon points="{x - 58},{y + 50} {x - 18},{y + 28} {x - 14},{y + 35} {x - 54},{y + 57}" fill="{SUN}" '
        f'fill-opacity="{0.12 + 0.88 * min(max(solar, 0.0), 1.0):.2f}" stroke="{INK}" stroke-width="1"/>',
        _text(x - 62, y + 34, solar_text, 13, MUTED, "end"),
        _text(x, y + 86, lines[0], 18, weight="bold"), _text(x, y + 106, lines[1], 14), _text(x, y + 126, lines[2], 13, MUTED),
        _gauge(x + 98, y + 72, battery[0], BATTERY, "Battery", battery[1]),
        _gauge(x + 148, y + 72, tank[0], TANK, "Tank", tank[1])))


def _canvas(connections: Callable[[int, int, int, bool], str], homes: Callable[[int, int, int], str],
            grid: tuple[str, str], legend: str) -> str:
    parts = [f'<rect x="{GRID_X}" y="{STREET_Y - 3}" width="800" height="6" fill="{LINE}"/>']
    for i, (x, y) in enumerate(POSITIONS):
        parts += [connections(i, x, y, y < STREET_Y), homes(i, x, y)]
    parts += [
        f'<circle cx="{GRID_X}" cy="{STREET_Y}" r="42" fill="white" stroke="{INK}" stroke-width="2"/>',
        _text(GRID_X, STREET_Y + 6, "Grid", 18, weight="bold"),
        _text(GRID_X, STREET_Y + 64, grid[0], 14), _text(GRID_X, STREET_Y + 82, grid[1], 13, MUTED),
        _text(500, 570, legend, 14, MUTED),
        _text(500, 590, "Schematic layout: these are simulated homes, not a real location.", 14, MUTED)]
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 45 1000 555" width="100%" role="img" '
            'aria-label="Map of the six homes and the grid" font-family="sans-serif">' + "".join(parts) + "</svg>")


def _span(y: int, above: bool) -> tuple[int, int]:
    return (y + 138, STREET_Y) if above else (STREET_Y, y)


def live_map(row: Mapping) -> str:
    """The district during one simulated hour."""
    def connection(i, x, y, above):
        net = row[f"{BUILDINGS[i]}/net_consumption"]
        colour, (y1, y2) = (IMPORT if net >= 0 else EXPORT), _span(y, above)
        middle, towards_home_is_up = (y1 + y2) // 2, above
        return (_line(x, y1, x, y2, colour, 2 + min(abs(net), 6))
                + _arrow(x, middle, towards_home_is_up == (net >= 0), colour)
                + _text(x + 14, middle + 5, f"{abs(net):.1f} kWh {'in' if net >= 0 else 'out'}", 14, anchor="start"))

    def home(i, x, y):
        b = BUILDINGS[i]
        status, people = building_status(row, b), int(row[f"{b}/occupant_count"])
        solar, soc, tank = (float(row[f"{b}/{k}"]) for k in ("solar_generation", "electrical_storage_soc", "dhw_storage_soc"))
        return _home(x, y, i + 1, STATUS[status], solar / 2, f"Solar {solar:.1f}",
                     (f"{row[f'{b}/indoor_temperature']:.1f} °C", status, f"{people} {'person' if people == 1 else 'people'}"),
                     (soc, f"{soc:.0%}"), (tank, f"{tank:.0%}"))

    net = row["district_net_consumption"]
    flow = f"{abs(net):.1f} kWh {'from' if net >= 0 else 'sent to'} the grid"
    return _canvas(connection, home, (flow, f"{row['carbon_intensity']:.2f} kg CO₂ per kWh"),
                   "Thicker lines carry more power. Solar is in kWh this hour. Battery and hot-water tank show how full they are.")


def equipment_map(equipment: Mapping[str, Mapping[str, float]]) -> str:
    """The district before a run: what is installed in each home."""
    def home(i, x, y):
        e = equipment[BUILDINGS[i]]
        return _home(x, y, i + 1, MUTED, 1.0, f"{e['solar_kw']:.1f} kW",
                     (f"{e['cooling_kw']:.1f} kW", "cooling", ""),
                     (1.0, f"{e['battery_kwh']:.1f} kWh"), (1.0, f"{e['tank_kwh']:.1f} kWh"))

    return _canvas(lambda i, x, y, above: _line(x, _span(y, above)[0], x, _span(y, above)[1], LINE, 4), home,
                   ("Shared by", "all six homes"), "Installed solar panels, cooling, batteries and hot-water tanks.")
