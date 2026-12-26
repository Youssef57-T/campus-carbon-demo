# Campus carbon demo

A trained reinforcement learning agent runs the cooling, batteries and hot-water tanks of six simulated homes in
[CityLearn](https://github.com/intelligent-environments-lab/CityLearn), beside a no-control run.

* **Watch a run:** pick a controller and dates in August, and try hotter weather or different electricity use.
* **Ask the model:** type in a situation and get the model's decision.

DSAI 402 (Reinforcement Learning), Fall 2026. Team: Mariam, Youssef, Layla.

```bash
pip install -r demo/requirements.txt    # Python 3.12, CPU-only PyTorch
python -m streamlit run demo/app.py
```

This is a standalone copy of the demo from the team's project repository. Make changes there first.
