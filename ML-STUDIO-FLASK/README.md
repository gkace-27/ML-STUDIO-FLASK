# ML-STUDIO-FLASK

Same app as the Streamlit version (upload a dataset → profile it → train &
compare models → tune the best one → explain it → predict → export),
rewritten with Flask instead of Streamlit.

## What changed vs. the Streamlit version
- `utils/` (the actual AutoML engine: profiling, preprocessing, training,
  tuning, evaluation, reporting) is **reused unchanged** — it never
  imported Streamlit in the first place.
- `app.py` + `templates/*.html` replace `app.py` + `pages/*.py`. Plain
  HTML forms + Jinja2 templates instead of Streamlit widgets, and
  matplotlib PNG images instead of Plotly's JS charts — simpler to read
  and explain in a viva, no client-side JS needed.
- Trained models are kept server-side in a small in-memory dict keyed by
  browser session (fine for a single-user local demo; not how you'd do
  it in production).

## Run it
```
pip install -r requirements.txt
python app.py
```
Then open `http://localhost:5000`.

## Structure
```
app.py                  All Flask routes (home, classification, regression, clustering)
templates/
  base.html              Shared layout + dark theme
  home.html               Landing page
  task.html                Classification & Regression (upload → configure → results)
  clustering.html           Clustering (upload → configure → results)
utils/                  Unchanged AutoML engine (same as Streamlit version)
data/sample/            Sample datasets for quick testing
```

## Deploying (Render.com — free tier)

This app keeps trained models in an **in-memory dict per process**
(`SESSIONS` in `app.py`), not a database. That means it must run as a
**single worker/process** — if you scale to multiple workers or
instances, each one has its own memory and a user's session state
(their uploaded dataset, trained model) could vanish depending on which
worker handles the next request. Fine for a college demo; not how
you'd architect a real multi-user product (that needs Redis/a DB for
session storage instead).

### Steps
1. Push this folder to a **GitHub repo** (public or private both work).
2. Go to [render.com](https://render.com) → sign up (free, no card needed) → **New +** → **Web Service**.
3. Connect your GitHub repo.
4. Render should auto-detect `render.yaml` in this folder and fill in:
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app --workers 1 --timeout 120`
   - (If it doesn't auto-detect, paste those in manually and pick the **Free** instance type.)
5. Click **Create Web Service**. First deploy takes a few minutes (installing scikit-learn etc.).
6. You'll get a public URL like `https://ml-studio-flask.onrender.com` — that's your live demo link.

### Notes
- Free-tier Render services **spin down after ~15 minutes of no traffic**
  and take ~30-60s to wake back up on the next visit — normal for the
  free tier, worth mentioning if a professor visits the link cold.
- `--timeout 120` gives training requests (especially "🚀 Comprehensive"
  strategy with tuning) enough time to finish before gunicorn kills the
  worker; increase further if you see 502s on large datasets.
- Locally, just run `python app.py` as before — it still works exactly
  the same for development.

### Alternative: PythonAnywhere
If Render gives you trouble, [pythonanywhere.com](https://pythonanywhere.com)
also has a free tier and is arguably even simpler for a first deploy
(upload files directly through their web UI instead of needing GitHub),
though the free tier only allows outbound requests to a small allow-list
of domains — irrelevant here since this app doesn't call any external
APIs.


- The 3-stage flow (upload → configure → results) is driven by what's in
  the in-memory session state, not by separate pages/URLs — `stage` is
  computed in each route and the template shows the right section.
- Charts are rendered server-side with matplotlib and embedded as
  base64 PNGs directly in the HTML (`data:image/png;base64,...`), so
  there's no separate static-file or JS-charting step to explain.
- Model export re-uses the exact same `generate_html_report` /
  `generate_model_card` / `save_model` functions the Streamlit app used.
