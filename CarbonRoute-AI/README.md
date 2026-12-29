---
title: CarbonRoute AI
emoji: ⚡
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
---

# CarbonRoute-AI

Carbon-Aware EV Routing and V2G Scheduling simulation on the IEEE 33-bus distribution grid with Carbon Emission Flow (CEF), Indian Time-of-Day tariffs, and a Parameter-Sharing GCN-PPO agent.

## Project structure

- `app.py` - Flask backend & REST APIs (reads `PORT`, defaults to `5000`)
- `grid_env.py` - pandapower IEEE 33-bus + 14-node NetworkX road map
- `cef_carbon.py` - CEF live CO2 calculator + solar/ToD curve
- `agent_ppo.py` - PyTorch Geometric (GCN + Parameter-Sharing PPO)
- `pdf_report.py` - ReportLab one-click PDF generator
- `database.py` - SQLite logging (trips, queues, savings)
- `model/gcn_ppo.pt` - Trained AI weights
- `templates/index.html` - Dual-view dashboard (Control Room | Driver View)
- `static/css/style.css` - Dashboard styles
- `static/js/dashboard.js` - Leaflet.js map + Chart.js live graphs (`API_BASE` configurable)
- `Dockerfile` - Hugging Face Spaces Docker SDK image (port `7860`, gunicorn)
- `requirements.txt` - Python dependencies (including `gunicorn`)

## Local setup

```bash
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`. Set `FLASK_DEBUG=true` to enable Flask debug mode (off by default).

## Free deployment: Hugging Face Spaces (Docker SDK)

1. Create a **new Space** on Hugging Face with **Docker** as the SDK (free CPU tier).
2. Copy the **contents** of this `CarbonRoute-AI/` folder (including `README.md`, `Dockerfile`, `requirements.txt`, `app.py`, all Python modules, `model/gcn_ppo.pt`, `templates/`, and `static/`) into the Space repository root.
3. The YAML header at the top of `README.md` configures the Space (`sdk: docker`, `app_port: 7860`). Spaces injects `PORT=7860`; `app.py` and gunicorn honor it.
4. Note the public Space URL, e.g. `https://<username>-<space-name>.hf.space`.

The backend exposes CORS headers on every response so a separate Vercel frontend can call it directly.

## Free deployment: Vercel (static frontend)

1. In a Vercel project, deploy `templates/index.html` as `index.html` at the root together with the `static/` folder (`static/css/style.css`, `static/js/dashboard.js`). The HTML uses plain `/static/...` paths, so it works both with Flask and as pure static files.
2. At the top of `static/js/dashboard.js`, set the backend URL:

```js
const API_BASE = "https://<username>-<space-name>.hf.space";
```

3. Deploy. All API calls (`/api/state`, `/api/toggle`, `/api/route`, `/api/export-pdf`) will go to the Hugging Face Space.

## REST API

| Endpoint | Description |
| --- | --- |
| `GET /` | Dual-view dashboard |
| `GET /api/state?hour=12` | Live grid, CEF, road graph, and 24-hour ToD curve |
| `POST /api/toggle` | `{"mode": "ai" \| "baseline"}` (or flip when omitted) |
| `POST /api/route` | `{"start_node": "R0", "soc": 0.3, "driver_mode": "eco", "is_emergency": false, "hour": 12}` |
| `GET /api/export-pdf` | Download daily carbon & grid optimization report as PDF |
