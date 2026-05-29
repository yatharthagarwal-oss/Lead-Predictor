# Lead Conversion Predictor
### Streamlit app — live-linked to LeadSquared

---

## What this does
- Pulls your lead activity data from LeadSquared (or accepts a CSV upload)
- Computes historical conversion rates per stage × time bucket using your manager's framework
- Scores every active lead with a conversion probability
- Shows interactive charts: Sankey flow, survival curves, rep heatmap, oscillation analysis

---

## One-time setup (do this once)

### Step 1 — Install Python
Download Python 3.10 or later from https://python.org/downloads
During install, check ✅ "Add Python to PATH"

### Step 2 — Open a terminal
- **Windows**: Press Win+R, type `cmd`, press Enter
- **Mac**: Open Terminal from Applications → Utilities

### Step 3 — Install dependencies
```
pip install streamlit pandas numpy plotly requests openpyxl
```

### Step 4 — Run the app
Navigate to the folder containing `app.py`, then:
```
streamlit run app.py
```
Your browser opens automatically at http://localhost:8501

---

## Daily usage (after setup)

1. Double-click `start.bat` (Windows) or `start.sh` (Mac/Linux)
2. Browser opens the app
3. Either upload today's CSV export, or click "Refresh from LeadSquared"
4. Enter current Hot/Warm/Cold counts → predictions update instantly

---

## LeadSquared API setup

1. Log into LeadSquared → Settings → API & Webhooks
2. Copy your **Access Key** and **Secret Key**
3. Note your **Host URL** (e.g. `https://api.in.leadsquared.com`)
4. Find the **outcome field key** — this is the API name of your "Connected Outcome"
   custom activity field (usually `mx_Connected_Outcome` or similar)
   Ask your LeadSquared admin if unsure.

---

## Deploying online (optional — so team can access without running locally)

### Streamlit Cloud (free, easiest)
1. Create account at https://share.streamlit.io
2. Push this folder to a GitHub repo
3. Click "New app" → select your repo → select `app.py`
4. App is live at a public URL (can be set to private in settings)

### Railway (free tier available)
1. Create account at https://railway.app
2. New project → Deploy from GitHub
3. Set start command: `streamlit run app.py --server.port $PORT`

---

## Troubleshooting

**"Module not found"** → Run `pip install streamlit pandas plotly numpy requests openpyxl`

**API returns 0 records** → Check that your Access Key and Secret Key are correct.
The outcome field key must match exactly what's in your LeadSquared configuration.

**Dates look wrong** → Make sure your CSV uses the standard LeadSquared export format.
The app auto-detects the date format but may need a refresh if dates parse as NaT.

---

## What each tab shows

| Tab | What it shows |
|-----|--------------|
| 🏠 Predictor Engine | Enter current counts → get predicted conversions by time bucket |
| 🔄 Conversion Lifecycle | Sankey flow, funnel, stage duration, oscillation impact, rep heatmap |
| 📈 Survival Curves | Kaplan-Meier: probability of converting by day X from D0, per stage |
| 🎯 Lead Scores | Every active lead ranked by conversion probability with filters |

---

Built on: Python · Streamlit · Plotly · Pandas
