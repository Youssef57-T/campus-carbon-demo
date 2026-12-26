"""Plotly figures and wording for the live demo. The chosen controller is always blue, no-control always gray."""
from __future__ import annotations

from typing import Mapping

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from demo.simulation import COMFORT_BAND, hourly_co2

CONTROLLED, REFERENCE = "#257de0", "#666666"
INK, GRID, BAND = "#191919", "#e7e7e7", "rgba(0, 138, 23, 0.10)"
NO_CONTROL = "No control"


def co2_text(controlled_kg: float, reference_kg: float) -> str:
    change = 100 * (controlled_kg / reference_kg - 1) if reference_kg else 0.0
    if abs(change) < 0.05:
        return "Same CO₂"
    return f"{abs(change):.1f}% {'less' if change < 0 else 'more'} CO₂"


def building_status(row: Mapping, building: str) -> str:
    if not row[f"{building}/occupant_count"] > 0:
        return "Empty"
    difference = row[f"{building}/indoor_temperature"] - row[f"{building}/set_point"]
    if difference > COMFORT_BAND:
        return "Too hot"
    if difference < -COMFORT_BAND:
        return "Too cold"
    return "Comfortable"


def _style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
        paper_bgcolor="white", plot_bgcolor="white", font=dict(color=INK, size=13, family="sans-serif"),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right"))
    fig.update_xaxes(showgrid=False, tickformat="%b %d\n%H:%M", automargin=True, hoverformat="%b %d, %H:%M")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True, title_standoff=8)
    return fig


def _line(x, y, name: str, colour: str, hover: str, **kwargs) -> go.Scatter:
    return go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=colour, width=2), hovertemplate=hover, **kwargs)


def cumulative_co2(controlled: pd.DataFrame, reference: pd.DataFrame, label: str) -> go.Figure:
    fig = go.Figure()
    for rows, name, colour in ((reference, NO_CONTROL, REFERENCE), (controlled, label, CONTROLLED)):
        fig.add_trace(_line(rows["timestamp"], hourly_co2(rows).cumsum(), name, colour, "%{y:.1f} kg"))
    fig.update_yaxes(title_text="kg CO₂ so far", rangemode="tozero")
    return _style(fig, 320)


def temperature(controlled: pd.DataFrame, reference: pd.DataFrame, building: str, label: str) -> go.Figure:
    x, target = controlled["timestamp"], controlled[f"{building}/set_point"]
    fig = go.Figure(go.Scatter(
        x=pd.concat([x, x[::-1]]), y=pd.concat([target + COMFORT_BAND, (target - COMFORT_BAND)[::-1]]),
        mode="lines", fill="toself", fillcolor=BAND, line=dict(width=0), hoverinfo="skip",
        name=f"Comfort band (±{COMFORT_BAND:g} °C)"))
    for rows, name, colour in ((reference, NO_CONTROL, REFERENCE), (controlled, label, CONTROLLED)):
        fig.add_trace(_line(x, rows[f"{building}/indoor_temperature"], name, colour, "%{y:.1f} °C"))
    fig.update_yaxes(title_text="Indoor temperature (°C)")
    return _style(fig, 320)


def decisions(controlled: pd.DataFrame, reference: pd.DataFrame, building: str, label: str) -> go.Figure:
    devices = (("cooling_device", "Cooling (% of full power)"),
               ("electrical_storage", "Battery (% of capacity requested, + charge, − discharge)"),
               ("dhw_storage", "Hot-water tank (% of capacity requested, + fill, − draw)"))
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09, subplot_titles=[t for _, t in devices])
    fig.update_annotations(font_size=14, x=0, xanchor="left")
    for i, (device, _) in enumerate(devices, start=1):
        for rows, name, colour in ((reference, NO_CONTROL, REFERENCE), (controlled, label, CONTROLLED)):
            fig.add_trace(_line(rows["timestamp"], 100 * rows[f"action/{building}/{device}"], name, colour,
                                "%{y:.0f}%", showlegend=i == 1, legendgroup=name), row=i, col=1)
    _style(fig, 520)
    return fig.update_layout(legend_y=1.05, margin_t=60)
