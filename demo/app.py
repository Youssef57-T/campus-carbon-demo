"""Live demo page. Start from the project root: python -m streamlit run demo/app.py"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # Streamlit only adds this script's own folder
    sys.path.insert(0, str(ROOT))

from demo import charts  # noqa: E402
from demo import simulation as sim  # noqa: E402
from demo.ask_page import ask_page  # noqa: E402
from demo.district_map import equipment_map, live_map  # noqa: E402
from demo.simulation import BUILDINGS  # noqa: E402

SECONDS_PER_REDRAW = 0.3  # the simulation itself is faster than the eye
STATUS_COLOURS = {"Too hot": "red", "Too cold": "blue", "Comfortable": "green", "Empty": "gray"}


@st.cache_resource(show_spinner="Loading the trained model…")
def trained_model(name: str):
    return sim.load_controller(name)


@st.cache_data(show_spinner="Loading the buildings…")
def installed_equipment() -> dict:
    return sim.equipment()


def controller_for(name: str):
    # The rule-based controller remembers recent hours, so every run gets a new one.
    return trained_model(name) if name in sim.WEIGHTS else sim.load_controller(name)


def describe(s: sim.Scenario) -> str:
    last = s.start_day + s.days - 1
    dates = f"August {s.start_day}" + (f"–{last}" if s.days > 1 else "")
    conditions = []
    if s.temp_offset:
        conditions.append(f"{s.temp_offset:+g} °C")
    if s.load_change:
        conditions.append(f"{s.load_change:+.0%} electricity use")
    return f"{sim.CONTROLLERS[s.controller]}, {dates}" + (f", {', '.join(conditions)}" if conditions else "")


def warn_if_changed(s: sim.Scenario) -> None:
    if s.changed:
        text = "These conditions go beyond what the model was trained on."
        if s.controller == "rule_based":
            text = "These conditions go beyond the original weather and electricity data."
        if s.controller == "ppo" and s.temp_offset:
            text += " In our tests at +2 °C, PPO had more uncomfortable hours than no control."
        if s.temp_offset:
            text += " No control follows the original cooling schedule, so it does not add cooling when it gets hotter."
        st.warning(text)


def draw_outcome(controlled: pd.DataFrame, reference: pd.DataFrame, label: str) -> None:
    ours, base = sim.summarise(controlled), sim.summarise(reference)
    left, middle, right = st.columns(3)
    left.metric(f"{label} compared with no control", charts.co2_text(ours["co2_kg"], base["co2_kg"]))
    left.caption(f"{ours['co2_kg']:.0f} kg against {base['co2_kg']:.0f} kg")
    middle.metric(f"Uncomfortable hours, {label}", f"{ours['discomfort_share']:.1%}")
    middle.caption("Share of occupied hours more than 2 °C from the set point")
    right.metric("Uncomfortable hours, no control", f"{base['discomfort_share']:.1%}")


def draw_buildings(controlled: pd.DataFrame, reference: pd.DataFrame, label: str) -> None:
    now, base = controlled.iloc[-1], reference.iloc[-1]
    st.markdown(f"**Buildings at {now['timestamp']:%b %d, %H:%M}** · outdoors {now['outdoor_temperature']:.0f} °C")
    for column, building in zip(st.columns(len(BUILDINGS)), BUILDINGS):
        with column.container(border=True):
            st.markdown(f"**{building.replace('_', ' ')}**")
            for name, row in ((label, now), (charts.NO_CONTROL, base)):
                status = charts.building_status(row, building)
                st.markdown(f"{name}  \n{row[f'{building}/indoor_temperature']:.1f} °C  \n"
                            f":{STATUS_COLOURS[status]}-badge[{status}]")


def draw(controlled: pd.DataFrame, reference: pd.DataFrame, scenario: sim.Scenario, building: str, map_shows: str) -> None:
    label = sim.CONTROLLERS[scenario.controller]
    start = controlled["timestamp"].iloc[0]
    period = [start, start + pd.Timedelta(hours=24 * scenario.days - 1)]
    draw_outcome(controlled, reference, label)
    rows, shown = (reference, charts.NO_CONTROL) if map_shows == "no_control" else (controlled, label)
    now = rows.iloc[-1]
    st.markdown(f"**The district under {shown}** · {now['timestamp']:%b %d, %H:%M}")
    st.image(live_map(now), width="stretch")
    draw_buildings(controlled, reference, label)
    left, right = st.columns(2)
    with left:
        st.markdown("**Total CO₂ from the grid, all buildings**")
        st.plotly_chart(charts.cumulative_co2(controlled, reference, label).update_xaxes(range=period), theme=None, key="co2")
    with right:
        st.markdown(f"**Temperature in {building.replace('_', ' ')}**")
        st.plotly_chart(charts.temperature(controlled, reference, building, label).update_xaxes(range=period), theme=None, key="temp")
    st.markdown(f"**What each controller asked for in {building.replace('_', ' ')}**")
    st.plotly_chart(charts.decisions(controlled, reference, building, label).update_xaxes(range=period), theme=None, key="act")


def advance(live: dict) -> None:
    """Let the controllers decide the next few hours; `source` becomes None when the run is finished."""
    hours = 3 if live["scenario"].days <= 3 else 6  # fewer redraws keep long runs smooth
    for _ in range(hours):
        controlled, reference = next(live["source"])
        live["controlled"].append(controlled)
        live["reference"].append(reference)
    if len(live["controlled"]) == 24 * live["scenario"].days:
        live["source"] = None


def show_run(live: dict, building: str, map_shows: str) -> None:
    scenario = live["scenario"]
    was_running = live["source"] is not None
    if was_running:
        try:
            advance(live)
        except Exception as e:  # a broken run cannot continue: keep the reason on the page
            logging.getLogger(__name__).exception("Live run failed")
            live.update(source=None, error=f"{type(e).__name__}: {e}")
            st.rerun()  # stops the timer
    if live["error"]:
        st.subheader(f"Stopped: {describe(scenario)}")
        st.error(f"The simulation failed. {live['error']}")
        return
    running = live["source"] is not None
    hour, total = len(live["controlled"]), 24 * scenario.days
    st.subheader(f"{'Running' if running else 'Result'}: {describe(scenario)}")
    st.progress(hour / total, f"Hour {hour} of {total}")
    warn_if_changed(scenario)
    controlled = pd.DataFrame(live["controlled"])
    draw(controlled, pd.DataFrame(live["reference"]), scenario, building, map_shows)
    with st.expander("Hourly numbers"):
        st.dataframe(controlled, hide_index=True)
    if was_running and not running:
        st.rerun()  # stops the timer


def reported_results() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "report" / "tables" / "main_kpis.csv")
    return pd.DataFrame({
        "Controller": t["method"],
        "CO₂ vs no control": [f"{100 * (m - 1):+.1f}% (± {100 * s:.1f})"
                              for m, s in zip(t["carbon_kg_rel_mean"], t["carbon_kg_rel_std"])],
        "Uncomfortable hours": [f"{100 * m:.1f}% (± {100 * s:.1f})"
                                for m, s in zip(t["discomfort_ratio_mean"], t["discomfort_ratio_std"])],
    })


st.set_page_config(page_title="Campus carbon demo", page_icon="🏫", layout="wide")
st.title("Campus carbon demo")
st.write("A trained agent runs the cooling, batteries and hot-water tanks of six buildings, hour by hour. "
         "It tries to cut CO₂ from the grid while keeping people comfortable.")
page = st.segmented_control("Page", ["Watch a run", "Ask the model"], default="Watch a run", required=True,
                            label_visibility="collapsed", key="page")
if page == "Ask the model":
    for setting in ("controller", "days", "start_day", "temp_offset", "load_change", "building", "map_shows"):
        if setting in st.session_state:  # Streamlit forgets widgets that are not on the page
            st.session_state[setting] = st.session_state[setting]
    ask_page(trained_model)
    st.stop()

with st.sidebar:
    name = st.selectbox("Controller", list(sim.CONTROLLERS), format_func=sim.CONTROLLERS.get, key="controller")
    days = st.slider("Days", 1, sim.MAX_DAYS, 3, key="days")
    latest = sim.latest_start_day(days)
    st.session_state["start_day"] = min(st.session_state.get("start_day", 12), latest)
    start_day = st.slider("Start date in August", 1, latest, key="start_day")
    st.markdown("**What if…**")
    temp_offset = st.slider("Outdoor temperature", 0.0, 3.0, 0.0, 0.5, format="+%.1f °C", key="temp_offset")
    load_change = st.slider("Electricity use", -20, 20, 0, 5, format="%+d%%", key="load_change")
    clicked = st.button("Run", type="primary", width="stretch", key="run")
    st.divider()
    building = st.selectbox("Building shown in detail", BUILDINGS, format_func=lambda b: b.replace("_", " "),
                            key="building")
    map_shows = st.radio("Map shows", ["controller", "no_control"], key="map_shows",
                         format_func={"controller": "Chosen controller", "no_control": "No control"}.get)

if clicked:
    chosen = sim.Scenario(name, start_day, days, temp_offset, load_change / 100)
    st.session_state.pop("live", None)
    try:
        source = sim.run_live(chosen, controller_for(chosen.controller))
        st.session_state["live"] = {"scenario": chosen, "source": source, "controlled": [], "reference": [],
                                    "error": None}
    except sim.MissingWeights as e:
        st.error(str(e))

live = st.session_state.get("live")
if live:
    # While running, only this panel refreshes, on a timer. Changing a setting does not interrupt the run.
    st.fragment(show_run, run_every=SECONDS_PER_REDRAW if live["source"] else None)(live, building, map_shows)
elif not clicked:
    st.info("Press **Run** to watch the agent control the buildings.")
    try:
        st.image(equipment_map(installed_equipment()), width="stretch")
    except Exception as e:  # e.g. offline before the dataset was ever downloaded
        st.warning(f"The map needs the CityLearn dataset, which could not be loaded. {type(e).__name__}: {e}")

st.subheader("Reported results for all of August")
st.dataframe(reported_results(), hide_index=True)
st.caption("Averages over three training runs, ± standard deviation. Live runs use one training run (seed 0) "
           "over a few days, so their numbers differ.")
with st.expander("What to keep in mind"):
    st.markdown(
        "- PPO's saving comes mainly from smarter cooling. It barely cycles the batteries.\n"
        "- \"No control\" follows the cooling schedule in the original data and leaves the batteries and hot-water "
        "tanks idle.\n"
        "- The six buildings are simulated family homes, standing in for a campus.\n"
        "- The project's Egypt version is left out: it reuses building loads from the original US data, so its "
        "results say little about a real Egyptian campus.")
