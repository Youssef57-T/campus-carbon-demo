"""The "Ask the model" page: type a situation, get the trained model's decision."""
from __future__ import annotations

from typing import Callable

import pandas as pd
import streamlit as st

from demo import simulation as sim
from demo.ask import Decision, Situation, cooling_text, storage_text
from demo.simulation import BUILDINGS


@st.cache_resource(show_spinner="Preparing the chosen hour…", max_entries=20)
def situation_at(controller: str, day: int, hour: int) -> Situation:
    return Situation(controller, day, hour)


def _title(building: str) -> str:
    return building.replace("_", " ")


def _texts(d: Decision, battery: float, tank: float, floor: float) -> dict[str, str]:
    return {"Cooling": cooling_text(d.cooling, d.usual_cooling),
            "Battery": storage_text(d.battery, battery, floor, "Charge", "Discharge"),
            "Hot-water tank": storage_text(d.tank, tank, 0.0, "Fill", "Draw")}


def _form(situation: Situation, building: str, key: str) -> tuple[bool, dict[str, float]]:
    """Fields start at the recorded values; only edited ones are returned, so the rest stay exact."""
    recorded, floor = situation.recorded(building), round(100 * situation.battery_floor(building))

    def number(column, name, label, low, high, step, digits, scale=1.0):
        whole = digits == 0
        start = min(max(round(recorded[name] * scale, digits), low), high)
        start, low, high, step = (int(v) if whole else float(v) for v in (start, low, high, step))
        value = column.number_input(label, low, high, start, step, format="%d" if whole else f"%.{digits}f",
                                    key=f"ask_{name}_{key}")
        if value != start:
            changes[name] = value / scale

    changes: dict[str, float] = {}
    with st.form(f"ask_form_{key}"):
        st.markdown("**Weather and grid**")
        row = st.columns(4)
        number(row[0], "outdoor_temperature", "Outdoor temperature (°C)", 15, 45, 0.5, 1)
        number(row[1], "carbon_intensity", "Grid CO₂ (kg per kWh)", 0, 0.8, 0.01, 2)
        st.markdown(f"**{_title(building)}**")
        row = st.columns(5)
        number(row[0], "indoor_temperature", "Indoor (°C)", 15, 40, 0.5, 1)
        number(row[1], "target_temperature", "Target (°C)", 18, 30, 0.5, 1)
        number(row[2], "people", "People home", 0, 8, 1, 0)
        number(row[3], "battery", "Battery (%)", floor, 100, 5, 0, scale=100)
        number(row[4], "tank", "Hot water (%)", 0, 100, 5, 0, scale=100)
        return st.form_submit_button("Get decision", type="primary", key="ask_submit"), changes


def _answer(situation: Situation, model, building: str, changes: dict[str, float]) -> dict:
    def describe(decisions, edits):
        out = {}
        for b in BUILDINGS:
            values = situation.recorded(b) | (edits if b == building else {})
            out[b] = _texts(decisions[b], values["battery"], values["tank"], situation.battery_floor(b))
        return out

    now, before = situation.decide(model, changes, building), situation.decide(model)
    return {"now": describe(now, changes), "before": describe(before, {}), "decision": now[building],
            "building": building, "changed": bool(changes), "beyond": situation.beyond_training(changes, building)}


def _show(answer: dict) -> None:
    building, d = answer["building"], answer["decision"]
    st.subheader(answer["title"])
    if answer["beyond"]:
        st.warning(f"Beyond what the model saw in training: {', '.join(answer['beyond'])}. Treat this answer with care.")
    details = {"Cooling": f"{d.cooling:.0%} of full power. The usual schedule is {d.usual_cooling:.0%}.",
               "Battery": "Share of its capacity requested for this hour.",
               "Hot-water tank": "Share of its capacity requested for this hour."}
    for column, (device, text) in zip(st.columns(3), answer["now"][building].items()):
        with column.container(border=True, height="stretch"):
            st.markdown(f"{device}\n\n#### {text}")
            st.caption(details[device])
            if answer["changed"]:
                st.caption(f"Before your changes: {answer['before'][building][device]}")
    with st.expander("Decisions for all six buildings"):
        st.dataframe(pd.DataFrame([{"Building": _title(b), **texts} for b, texts in answer["now"].items()]),
                     hide_index=True)
    st.caption("This is one decision for one hour. Everything you can't edit here, such as forecasts and electricity "
               "use, keeps its recorded value. The model decides for all six buildings together, so a change in one "
               "can affect the others.")
    st.caption("These models adjust the usual cooling schedule and react only weakly to indoor temperature, so a hot room "
               "may not get much more cooling.")


def ask_page(trained_model: Callable) -> None:
    st.write("Start from a real hour in August, change what you like, and see what the trained model would do.")
    row = st.columns(4)
    controller = row[0].selectbox("Model", list(sim.WEIGHTS), format_func=sim.CONTROLLERS.get, key="ask_controller")
    day = row[1].number_input("Day in August", 1, 30, 12, key="ask_day")
    hour = row[2].number_input("Hour (0–23)", 0, 23, 14, key="ask_hour")
    building = row[3].selectbox("Building", BUILDINGS, format_func=_title, key="ask_building")
    try:
        model, situation = trained_model(controller), situation_at(controller, day, hour)
    except sim.MissingWeights as e:
        st.error(str(e))
        return
    except Exception as e:  # e.g. offline before the dataset was ever downloaded
        st.error(f"This hour could not be prepared. {type(e).__name__}: {e}")
        return
    asked, changes = _form(situation, building, f"{day}_{hour}_{building}")
    if asked:
        st.session_state["answer"] = _answer(situation, model, building, changes) | {
            "title": f"{sim.CONTROLLERS[controller]} decides for {_title(building)}, August {day} at {hour:02d}:00"}
    if "answer" in st.session_state:
        _show(st.session_state["answer"])
