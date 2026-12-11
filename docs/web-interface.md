# Web interface and guides

```
uv sync --extra api
cd web && npm install && npm run build && cd ..
uv run unde serve            # then open http://127.0.0.1:8000
```

Six steps run across the top:

1. **Models**: all 323 registry models, searchable and filterable by family,
   engine and state. Each shows its registry row, its source, and whether it
   is verified, blocked or not started, with the reason.
2. **Network**: generate a network from a standard recipe or upload a list of
   links; see its size, degree distribution and a picture. Two-layer
   networks for interdependent models are built here too.
3. **Experiment**: choose a model and its settings. Parameters say where
   their defaults come from; a "What to expect" card compares your settings
   with known thresholds before you run. Models of a whole population need
   no network.
4. **Live run**: watch one realisation on the network, with pause, step and
   speed controls, or follow an ensemble as it fills in the spread of
   outcomes.
5. **Results**: every finished run is saved. For an ensemble: the
   distribution, a tested power-law tail, return levels, and how often an
   outcome exceeds a level. For a single run: time series and early-warning
   indicators.
6. **Compare**: up to four saved results side by side: what differs in
   their settings, overlaid distributions or time series.

**Explain** (top right) describes the current model in plain language, built
from the same rule the engine runs, and holds a glossary of the registry's
concepts. **Reproduce** on every run gives a Python script or JSON that
repeats it exactly.

## Guides

**Guides** (top right) are short tours that set up real experiments for you,
one step at a time. Each step explains what you are looking at and has one
button that does it; you can change any setting along the way.

| Guide | What it shows |
|---|---|
| When does an outbreak take off? | The same epidemic below and above its threshold; why the average hides what happens |
| Cascades that fizzle or take over | A threshold model with all-or-nothing outcomes |
| How much damage can a network take? | Gradual breakdown of one network against the abrupt collapse of two that depend on each other |
| A product catching on | A model with no network: the Bass adoption curve |

## Accessibility

Everything works from the keyboard. There is a light and a dark theme, which
follow the system setting until you choose. Every chart has a table view;
node states are named in a legend and never shown by colour alone. The
palette was checked for colour-vision deficiencies in both themes.

Finished runs are kept in `~/.unde` (change with `--data-dir`). For front-end
development run `npm run dev` in `web/` next to `unde serve`.
