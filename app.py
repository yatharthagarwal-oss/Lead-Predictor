# ─────────────────────────────────────────────────────────────────
# Lead Conversion Predictor  ·  v1.0
# Live-linked to LeadSquared  ·  Streamlit browser app
# Run: streamlit run app.py
# ─────────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta, date
import requests
import io
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Lead Conversion Predictor",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    section[data-testid="stSidebar"] { background: #f8f9fa; }
    .stTabs [data-baseweb="tab"] { font-size: 14px; font-weight: 500; }
    .stTabs [aria-selected="true"] { color: #1F4E79; border-bottom: 2px solid #1F4E79; }
    .metric-row > div { background:#f8f9fa; border-radius:8px; padding:12px 16px;
                        border:1px solid #e9ecef; }
    .stage-hot  { color:#C00000; font-weight:600; }
    .stage-warm { color:#ED7D31; font-weight:600; }
    .stage-cold { color:#2E75B6; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────
HOT    = "Interested-Hot"
WARM   = "Interested-Warm"
COLD   = "Interested-Cold"
CONV   = ["Booked", "Reserved"]
STAGES = [HOT, WARM, COLD]

STAGE_LABEL = {HOT: "Hot", WARM: "Warm", COLD: "Cold"}
STAGE_COLOR = {HOT: "#C00000", WARM: "#ED7D31", COLD: "#2E75B6"}

BUCKET_NAMES = ["0–7 days", "8–14 days", "15–30 days", "30+ days"]

# Default thresholds (editable in sidebar)
DEFAULT_DENOM_THRESHOLDS = [8, 15, 31, 60]
DEFAULT_WINDOW_BOUNDS    = [(0, 7), (7, 14), (14, 30), (30, 99999)]


# ═════════════════════════════════════════════════════════════════
# SECTION 1 — DATA PROCESSING
# ═════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Processing raw data…")
def process_raw_data(raw_bytes: bytes) -> pd.DataFrame:
    """
    Parse raw LeadSquared activity CSV (or API dump) into one row per lead.
    Returns a lead-level summary DataFrame.
    """
    df = pd.read_csv(io.BytesIO(raw_bytes), dtype=str)
    df.columns = [c.strip() for c in df.columns]

    # Flexible column mapping
    # Normalize ALL column names first: strip, lowercase, spaces→underscores
    # This handles any casing/spacing variation in the CSV export
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[\s]+", "_", regex=True)
        .str.replace(r"[()]+", "", regex=True)
        .str.replace(r"_+", "_", regex=True)
        .str.strip("_")
    )
    # After normalization: "Prospect Id"→"prospect_id", "Activity Date"→"activity_date", etc.
    # Rename only the ones that need a different internal name
    col_map = {
        "contact_created_on": "created_date",
        "connected_outcome":  "outcome",
        "phone_number":       "phone",
        "contact_name":       "name",
        "owner_user_name":    "owner",
        # prospect_id and activity_date already correct after normalization
    }
    df.rename(columns=col_map, inplace=True)

    # Parse dates
    for col in ["activity_date", "created_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    if "outcome" in df.columns:
        df["outcome"] = df["outcome"].str.strip()

    # Fallback: if prospect_id missing, use phone or first column as ID
    if "prospect_id" not in df.columns:
        for fallback in ["phone", "contact_number", df.columns[0]]:
            if fallback in df.columns:
                df["prospect_id"] = df[fallback]
                break

    df.sort_values(["prospect_id", "activity_date"], inplace=True)

    rows = []
    for pid, grp in df.groupby("prospect_id", sort=False):
        outcomes = grp["outcome"].tolist()
        dates    = grp["activity_date"].tolist()
        created  = grp["created_date"].iloc[0] if "created_date" in grp.columns else pd.NaT

        first_s  = outcomes[0]
        latest_s = outcomes[-1]

        # D0 = first datetime tagged as each stage
        d0_hot  = next((d for o, d in zip(outcomes, dates) if o == HOT),  None)
        d0_warm = next((d for o, d in zip(outcomes, dates) if o == WARM), None)
        d0_cold = next((d for o, d in zip(outcomes, dates) if o == COLD), None)

        # Conversion event
        conv_date = next((d for o, d in zip(outcomes, dates) if o in CONV), None)
        conv_type = next((o for o in outcomes if o in CONV), None)

        # Features
        oscillations = sum(
            1 for i in range(1, len(outcomes))
            if outcomes[i] in STAGES
            and outcomes[i - 1] in STAGES
            and outcomes[i] != outcomes[i - 1]
        )
        touch_count = len(outcomes)
        last_touch  = dates[-1] if dates else pd.NaT

        current_stage = (
            latest_s if latest_s in STAGES
            else ("Converted" if latest_s in CONV else "Other")
        )

        rows.append({
            "prospect_id":   pid,
            "name":          grp["name"].iloc[0]  if "name"  in grp.columns else "",
            "phone":         grp["phone"].iloc[0] if "phone" in grp.columns else "",
            "owner":         grp["owner"].iloc[0] if "owner" in grp.columns else "",
            "lead_created":  created,
            "first_status":  first_s,
            "latest_status": latest_s,
            "current_stage": current_stage,
            "d0_hot":        d0_hot,
            "d0_warm":       d0_warm,
            "d0_cold":       d0_cold,
            "conv_date":     conv_date,
            "conv_type":     conv_type,
            "converted":     1 if conv_date else 0,
            "oscillations":  oscillations,
            "touch_count":   touch_count,
            "last_touch":    last_touch,
        })

    leads = pd.DataFrame(rows)
    # Drop leads whose entry point was already a closed event
    leads = leads[~leads["first_status"].isin(CONV)].reset_index(drop=True)
    return leads


def add_time_features(leads: pd.DataFrame, ref_date) -> pd.DataFrame:
    """Add day-delta features relative to reference date."""
    ref = pd.Timestamp(ref_date)
    leads = leads.copy()

    for stage_key, d0_col in [("hot", "d0_hot"), ("warm", "d0_warm"), ("cold", "d0_cold")]:
        leads[f"days_since_d0_{stage_key}"] = (
            (ref - leads[d0_col]).dt.total_seconds() / 86400
        ).clip(lower=0)

        if "conv_date" in leads.columns:
            leads[f"days_d0{stage_key}_to_conv"] = (
                (leads["conv_date"] - leads[d0_col]).dt.total_seconds() / 86400
            )

    leads["days_since_last_touch"] = (
        (ref - leads["last_touch"]).dt.total_seconds() / 86400
    ).clip(lower=0)

    leads["lead_age_days"] = (
        (ref - leads["lead_created"]).dt.total_seconds() / 86400
    ).clip(lower=0)

    def _days_in_current(row):
        if row["current_stage"] == HOT  and pd.notna(row["d0_hot"]):
            return (ref - row["d0_hot"]).total_seconds()  / 86400
        if row["current_stage"] == WARM and pd.notna(row["d0_warm"]):
            return (ref - row["d0_warm"]).total_seconds() / 86400
        if row["current_stage"] == COLD and pd.notna(row["d0_cold"]):
            return (ref - row["d0_cold"]).total_seconds() / 86400
        return np.nan

    leads["days_in_current_stage"] = leads.apply(_days_in_current, axis=1)
    return leads


# ═════════════════════════════════════════════════════════════════
# SECTION 2 — RATE ENGINE
# ═════════════════════════════════════════════════════════════════

def compute_rates(leads: pd.DataFrame, denom_thresholds: list, window_bounds: list) -> dict:
    """
    Manager's framework: for each stage × bucket,
    compute Denominator (mature leads) and Numerator (converted in window).
    Returns nested dict: rates[stage][bucket] = {denom, num, rate, rate_pct}
    """
    stage_cfg = [
        (HOT,  "d0_hot",  "days_since_d0_hot",  "days_d0hot_to_conv"),
        (WARM, "d0_warm", "days_since_d0_warm", "days_d0warm_to_conv"),
        (COLD, "d0_cold", "days_since_d0_cold", "days_d0cold_to_conv"),
    ]
    results = {}

    for stage, d0_col, ds_col, dc_col in stage_cfg:
        pool = leads[
            leads[d0_col].notna() &
            leads["first_status"].eq(stage)
        ].copy()
        results[stage] = {}

        for bkt_name, dth, (lo, hi) in zip(BUCKET_NAMES, denom_thresholds, window_bounds):
            denom_pool = pool[pool[ds_col] > dth]
            denom = len(denom_pool)

            if hi >= 9999:
                num_pool = denom_pool[
                    (denom_pool["converted"] == 1) &
                    (denom_pool[dc_col] > lo)
                ]
            else:
                num_pool = denom_pool[
                    (denom_pool["converted"] == 1) &
                    (denom_pool[dc_col] > lo) &
                    (denom_pool[dc_col] <= hi)
                ]

            num  = len(num_pool)
            rate = num / denom if denom > 0 else 0.0
            results[stage][bkt_name] = {
                "denom":    denom,
                "num":      num,
                "rate":     rate,
                "rate_pct": round(rate * 100, 2),
            }

    return results


# ═════════════════════════════════════════════════════════════════
# SECTION 3 — SURVIVAL ANALYSIS  (manual Kaplan-Meier)
# ═════════════════════════════════════════════════════════════════

def kaplan_meier(durations: list, events: list):
    """Simple KM estimator. Returns (times, survival_prob) arrays."""
    pairs = [(d, e) for d, e in zip(durations, events) if not np.isnan(d) and d >= 0]
    if not pairs:
        return [0], [1.0]

    unique_t = sorted({d for d, e in pairs if e})
    times = [0]; S = 1.0; surv = [1.0]

    for t in unique_t:
        at_risk    = sum(1 for d, _ in pairs if d >= t)
        events_at  = sum(1 for d, e in pairs if d == t and e)
        if at_risk > 0:
            S *= 1 - events_at / at_risk
        times.append(t); surv.append(S)

    return times, surv


def build_survival_data(leads: pd.DataFrame) -> dict:
    """Build KM curves and key milestones per stage."""
    cfg = [
        (HOT,  "d0_hot",  "days_since_d0_hot",  "days_d0hot_to_conv"),
        (WARM, "d0_warm", "days_since_d0_warm", "days_d0warm_to_conv"),
        (COLD, "d0_cold", "days_since_d0_cold", "days_d0cold_to_conv"),
    ]
    out = {}
    for stage, d0_col, ds_col, dc_col in cfg:
        pool = leads[
            leads[d0_col].notna() &
            leads["first_status"].eq(stage) &
            leads[ds_col].notna()
        ].copy()

        # Duration = days to conversion OR days still in pipeline (censored)
        pool["duration"] = np.where(
            pool["converted"] == 1,
            pool[dc_col].clip(lower=0),
            pool[ds_col].clip(lower=0),
        )
        pool = pool[pool["duration"].notna()]

        if len(pool) < 10:
            continue

        times, surv = kaplan_meier(pool["duration"].tolist(), pool["converted"].tolist())

        def prob_by(day):
            return round((1 - float(np.interp(day, times, surv))) * 100, 1)

        out[stage] = {
            "times":    times,
            "survival": surv,
            "n":        len(pool),
            "n_conv":   int(pool["converted"].sum()),
            "prob_7d":  prob_by(7),
            "prob_14d": prob_by(14),
            "prob_30d": prob_by(30),
            "prob_60d": prob_by(60),
        }
    return out


# ═════════════════════════════════════════════════════════════════
# SECTION 4 — LEAD SCORING
# ═════════════════════════════════════════════════════════════════

def score_leads(leads: pd.DataFrame, rates: dict) -> pd.DataFrame:
    """
    Per-lead scoring:
      base_rate  = sum of all bucket rates for current stage
      osc_penalty: -15% per stage reversal
      stall_penalty: -1% per day stalled beyond 14 days in current stage
    """
    active = leads[leads["current_stage"].isin(STAGES)].copy()

    scores, buckets = [], []
    for _, row in active.iterrows():
        stage = row["current_stage"]
        sr    = rates.get(stage, {})
        base  = sum(v["rate"] for v in sr.values())

        osc_penalty   = max(0.0, 1 - row["oscillations"] * 0.15)
        days_stalled  = max(0.0, (row.get("days_in_current_stage") or 0) - 14)
        stall_penalty = max(0.5, 1 - days_stalled * 0.01)

        final = min(base * osc_penalty * stall_penalty, 1.0)
        best_bkt = max(sr, key=lambda k: sr[k]["rate"]) if sr else "—"

        scores.append(round(final * 100, 1))
        buckets.append(best_bkt)

    active["conv_score"]      = scores
    active["predicted_bucket"] = buckets
    active["priority"]        = active["conv_score"].rank(ascending=False, method="first").astype(int)
    return active.sort_values("conv_score", ascending=False)


# ═════════════════════════════════════════════════════════════════
# SECTION 5 — LEADSQUARED API
# ═════════════════════════════════════════════════════════════════

def fetch_leadsquared(host: str, access_key: str, secret_key: str,
                      outcome_field: str, days_back: int = 180):
    """
    Pull activity records from LeadSquared Activities API.
    Paginates automatically (1000 per page).
    Returns (DataFrame, error_string).
    """
    base = host.rstrip("/")
    auth = f"?accessKey={access_key}&secretKey={secret_key}"
    url  = f"{base}/v2/LeadManagement.svc/Activity.GetAll{auth}"

    from_dt = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d 00:00:00")
    to_dt   = datetime.now().strftime("%Y-%m-%d 23:59:59")

    all_records, page = [], 1
    while True:
        body = {
            "Parameter": {"FromDate": from_dt, "ToDate": to_dt},
            "Columns":   {"Include_CSV": f"Phone,FirstName,EmailAddress,{outcome_field}"},
            "Paging":    {"PageIndex": page, "PageSize": 1000},
        }
        try:
            r = requests.post(url, json=body, timeout=30)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            return None, str(e)

        if data.get("Status") != "Success":
            return None, data.get("Message", "Unknown API error")

        batch = data.get("List", [])
        all_records.extend(batch)

        if len(batch) < 1000 or page >= 50:   # 50k record cap
            break
        page += 1

    if not all_records:
        return None, "API returned 0 records. Check credentials and date range."

    rows = [{
        "Prospect Id":        r.get("ProspectId", ""),
        "Contact Name":       r.get("ProspectName", r.get("FirstName", "")),
        "Phone Number":       r.get("Phone", ""),
        "Activity Date":      r.get("ActivityDate", ""),
        "Connected Outcome":  r.get(outcome_field, r.get("ActivityNote", "")),
        "Contact Created On": r.get("CreatedOn", ""),
        "Owner (User Name)":  r.get("OwnerName", ""),
    } for r in all_records]

    return pd.DataFrame(rows), None


# ═════════════════════════════════════════════════════════════════
# SECTION 6 — CHARTS
# ═════════════════════════════════════════════════════════════════

LAYOUT_BASE = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=40, r=20, t=50, b=40),
    font=dict(family="Arial", size=12),
)


def fig_predictions_bar(rates: dict, counts: dict) -> go.Figure:
    """Stacked bar: predicted conversions by stage × bucket."""
    fig = go.Figure()
    for stage in [HOT, WARM, COLD]:
        vals = [
            round(counts.get(stage, 0) * rates.get(stage, {}).get(b, {}).get("rate", 0))
            for b in BUCKET_NAMES
        ]
        fig.add_trace(go.Bar(
            name=STAGE_LABEL[stage], x=BUCKET_NAMES, y=vals,
            marker_color=STAGE_COLOR[stage],
            text=vals, textposition="inside", textfont_color="white",
        ))
    fig.update_layout(
        **LAYOUT_BASE,
        barmode="stack",
        title="Expected conversions by time bucket",
        yaxis_title="Conversions",
        height=310,
        legend=dict(orientation="h", y=1.1),
    )
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.06)")
    return fig


def fig_daily_forecast(leads_active: pd.DataFrame, rates: dict,
                       ref_date, days_ahead: int = 30) -> go.Figure:
    """Simple daily conversion forecast — distributes pool probability over days."""
    ref   = pd.Timestamp(ref_date)
    daily = []

    for d in range(1, days_ahead + 1):
        exp = 0.0
        for stage in STAGES:
            n = (leads_active["current_stage"] == stage).sum()
            total_rate = sum(
                rates.get(stage, {}).get(b, {}).get("rate", 0) for b in BUCKET_NAMES
            )
            daily_rate = total_rate / 30 if total_rate > 0 else 0
            exp += n * daily_rate
        daily.append({"date": ref + timedelta(days=d), "exp": round(exp, 2)})

    df = pd.DataFrame(daily)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["date"], y=df["exp"],
        name="Daily expected",
        marker_color="rgba(46,117,182,0.55)",
    ))
    fig.add_trace(go.Scatter(
        x=df["date"],
        y=df["exp"].rolling(7, min_periods=1).mean().round(2),
        name="7-day MA",
        line=dict(color="#C00000", width=2.5),
    ))
    fig.update_layout(
        **LAYOUT_BASE,
        title=f"Daily forecast — next {days_ahead} days",
        height=310,
        legend=dict(orientation="h", y=1.1),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.06)", title="Expected conv.")
    return fig


def fig_sankey(leads: pd.DataFrame) -> go.Figure:
    """Lead disposition flow: first stage → intermediate → outcome."""
    labels = ["Cold start", "Warm start", "Hot start",
              "Reached Warm", "Reached Hot",
              "Booked", "Reserved", "Still active"]
    idx = {l: i for i, l in enumerate(labels)}

    src, tgt, val = [], [], []

    def add(s, t, v):
        if v > 0:
            src.append(idx[s]); tgt.append(idx[t]); val.append(int(v))

    cold  = leads[leads["first_status"] == COLD]
    warm  = leads[leads["first_status"] == WARM]
    hot   = leads[leads["first_status"] == HOT]

    # Cold → Warm (without Hot yet)
    add("Cold start", "Reached Warm",
        (cold["d0_warm"].notna() & cold["d0_hot"].isna()).sum())
    # Cold → Hot (directly or via warm)
    add("Cold start", "Reached Hot",
        (cold["d0_hot"].notna()).sum())
    # Cold → Booked/Reserved (never hit Hot)
    add("Cold start", "Booked",
        (cold["d0_hot"].isna() & (cold["conv_type"] == "Booked")).sum())
    add("Cold start", "Reserved",
        (cold["d0_hot"].isna() & (cold["conv_type"] == "Reserved")).sum())
    add("Cold start", "Still active",
        (cold["current_stage"] == COLD).sum())

    # Warm → Hot
    add("Warm start", "Reached Hot",    (warm["d0_hot"].notna()).sum())
    add("Warm start", "Booked",
        (warm["d0_hot"].isna() & (warm["conv_type"] == "Booked")).sum())
    add("Warm start", "Reserved",
        (warm["d0_hot"].isna() & (warm["conv_type"] == "Reserved")).sum())
    add("Warm start", "Still active",
        (warm["current_stage"] == WARM).sum())

    # Hot start
    add("Hot start",  "Reached Hot",    len(hot))  # they ARE Hot
    add("Hot start",  "Still active",   0)          # already Reached Hot

    # Reached Warm → Reached Hot
    add("Reached Warm", "Reached Hot",
        (cold["d0_warm"].notna() & cold["d0_hot"].notna()).sum())
    add("Reached Warm", "Still active",
        (cold["d0_warm"].notna() & cold["d0_hot"].isna() & cold["current_stage"].eq(WARM)).sum())

    # Reached Hot → outcomes
    reached_hot = leads[leads["d0_hot"].notna()].copy()
    add("Reached Hot", "Booked",   (reached_hot["conv_type"] == "Booked").sum())
    add("Reached Hot", "Reserved", (reached_hot["conv_type"] == "Reserved").sum())
    add("Reached Hot", "Still active",
        (reached_hot["converted"] == 0).sum())

    colors = [
        "#2E75B6", "#ED7D31", "#C00000",
        "#8FC3E5", "#E88585",
        "#375623", "#2E4057", "#888780",
    ]

    fig = go.Figure(go.Sankey(
        node=dict(
            pad=18, thickness=20,
            line=dict(color="rgba(0,0,0,0.2)", width=0.5),
            label=labels,
            color=colors,
        ),
        link=dict(
            source=src, target=tgt, value=val,
            color=["rgba(0,0,0,0.08)"] * len(src),
        ),
    ))
    fig.update_layout(
        **LAYOUT_BASE,
        title="Lead disposition flow — from entry stage to outcome",
        height=440,
    )
    return fig


def fig_funnel(leads: pd.DataFrame) -> go.Figure:
    """Conversion funnel: total → stages → converted."""
    stages_f = ["All leads", "Tagged Cold", "Tagged Warm", "Tagged Hot", "Converted"]
    values_f = [
        len(leads),
        leads["d0_cold"].notna().sum(),
        leads["d0_warm"].notna().sum(),
        leads["d0_hot"].notna().sum(),
        leads["converted"].sum(),
    ]
    fig = go.Figure(go.Funnel(
        y=stages_f, x=values_f,
        textinfo="value+percent initial",
        marker_color=["#1F4E79", "#2E75B6", "#ED7D31", "#C00000", "#375623"],
        connector=dict(line=dict(color="rgba(0,0,0,0.15)", width=0.5)),
    ))
    fig.update_layout(**LAYOUT_BASE, title="Overall conversion funnel", height=380)
    return fig


def fig_stage_duration(leads: pd.DataFrame) -> go.Figure:
    """Box plots: days spent in each stage."""
    rows = []
    for stage, ds_col in [(HOT, "days_since_d0_hot"), (WARM, "days_since_d0_warm"), (COLD, "days_since_d0_cold")]:
        if ds_col not in leads.columns:
            continue
        vals = leads.loc[leads[f"d0_{stage.split('-')[1].lower()}"].notna(), ds_col].dropna()
        for v in vals:
            if 0 < v < 200:
                rows.append({"Stage": STAGE_LABEL[stage], "Days": v})

    if not rows:
        return go.Figure()

    df_p = pd.DataFrame(rows)
    fig  = px.box(
        df_p, x="Stage", y="Days", color="Stage",
        color_discrete_map={v: STAGE_COLOR[k] for k, v in STAGE_LABEL.items()},
        title="Days in stage — distribution",
    )
    fig.update_layout(**LAYOUT_BASE, showlegend=False, height=320)
    fig.update_yaxes(range=[0, 120], showgrid=True, gridcolor="rgba(0,0,0,0.06)")
    return fig


def fig_survival(survival_data: dict) -> go.Figure:
    """Kaplan-Meier cumulative conversion probability curves."""
    fig = go.Figure()

    for stage, d in survival_data.items():
        conv_pct = [round((1 - s) * 100, 2) for s in d["survival"]]
        label    = f"{STAGE_LABEL[stage]}  (n={d['n']:,})"

        fig.add_trace(go.Scatter(
            x=d["times"], y=conv_pct,
            mode="lines",
            name=label,
            line=dict(color=STAGE_COLOR[stage], width=2.5, shape="hv"),
        ))
        # Milestone markers
        for day in [7, 14, 30]:
            p = round((1 - float(np.interp(day, d["times"], d["survival"]))) * 100, 1)
            fig.add_trace(go.Scatter(
                x=[day], y=[p], showlegend=False, mode="markers+text",
                marker=dict(color=STAGE_COLOR[stage], size=8),
                text=[f"{p}%"], textposition="top center",
                textfont=dict(size=10, color=STAGE_COLOR[stage]),
            ))

    for day, label in [(7, "7d"), (14, "14d"), (30, "30d")]:
        fig.add_vline(x=day, line_dash="dot", line_color="grey", line_width=1, opacity=0.5,
                      annotation_text=label, annotation_position="top right")

    fig.update_layout(
        **LAYOUT_BASE,
        title="Cumulative conversion probability by days since D0",
        xaxis_title="Days since D0 (first stage tag)",
        yaxis=dict(title="Probability of converting (%)", range=[0, 100], ticksuffix="%"),
        xaxis=dict(range=[0, 90]),
        height=420,
        legend=dict(orientation="h", y=1.12),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(0,0,0,0.06)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.06)")
    return fig


def fig_oscillation(leads: pd.DataFrame) -> go.Figure:
    """Dual-axis: lead count + conversion rate by oscillation count."""
    df_o = (
        leads.groupby("oscillations")
        .agg(count=("converted", "count"), conv_rate=("converted", "mean"))
        .reset_index()
    )
    df_o = df_o[df_o["oscillations"] <= 8]
    df_o["conv_pct"] = (df_o["conv_rate"] * 100).round(1)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df_o["oscillations"], y=df_o["count"],
        name="Lead count",
        marker_color="rgba(46,117,182,0.5)",
        yaxis="y",
    ))
    fig.add_trace(go.Scatter(
        x=df_o["oscillations"], y=df_o["conv_pct"],
        name="Conv rate %",
        line=dict(color="#C00000", width=2.5),
        mode="lines+markers",
        yaxis="y2",
    ))
    fig.update_layout(
        **LAYOUT_BASE,
        title="Does oscillating between stages hurt conversion?",
        xaxis_title="Number of stage reversals",
        yaxis=dict(title="Lead count", side="left"),
        yaxis2=dict(title="Conv rate %", side="right", overlaying="y",
                    ticksuffix="%", showgrid=False),
        height=320,
        legend=dict(orientation="h", y=1.1),
    )
    return fig


def fig_rep_heatmap(leads: pd.DataFrame) -> go.Figure | None:
    """Conversion rate heatmap by rep × stage."""
    if "owner" not in leads.columns or leads["owner"].dropna().empty:
        return None

    rows = []
    for owner in leads["owner"].dropna().unique():
        for stage in STAGES:
            pool = leads[(leads["owner"] == owner) & (leads["first_status"] == stage)]
            if len(pool) >= 10:
                rows.append({
                    "Rep":   owner,
                    "Stage": STAGE_LABEL[stage],
                    "Rate":  round(pool["converted"].mean() * 100, 1),
                })

    if not rows:
        return None

    pivot = pd.DataFrame(rows).pivot(index="Rep", columns="Stage", values="Rate")
    fig = px.imshow(
        pivot,
        color_continuous_scale="RdYlGn",
        title="Conversion rate by rep and stage (%)",
        labels=dict(color="Conv %"),
        aspect="auto",
        text_auto=True,
    )
    fig.update_layout(
        **LAYOUT_BASE,
        height=max(300, len(pivot) * 28 + 80),
    )
    return fig


# ═════════════════════════════════════════════════════════════════
# SECTION 7 — MAIN APP
# ═════════════════════════════════════════════════════════════════

st.title("🎯 Lead Conversion Predictor")
st.caption("Live-linked to LeadSquared  ·  Powered by historical conversion patterns  ·  Refresh daily")

# ── Session state ─────────────────────────────────────────────────
if "raw_bytes"     not in st.session_state: st.session_state.raw_bytes     = None
if "last_refresh"  not in st.session_state: st.session_state.last_refresh  = None

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("Reference date")
    ref_date = st.date_input("", value=date(2026, 5, 28), label_visibility="collapsed")

    st.subheader("Denominator thresholds (days)")
    st.caption("Min days a lead must be in pipeline before counted in each bucket")
    denom_thresholds = [
        st.slider("0–7 day bucket",   4,  20, DEFAULT_DENOM_THRESHOLDS[0], key="d0"),
        st.slider("8–14 day bucket", 10,  25, DEFAULT_DENOM_THRESHOLDS[1], key="d1"),
        st.slider("15–30 day bucket",15,  45, DEFAULT_DENOM_THRESHOLDS[2], key="d2"),
        st.slider("30+ day bucket",  30,  90, DEFAULT_DENOM_THRESHOLDS[3], key="d3"),
    ]

    st.divider()
    st.subheader("Data source")
    data_source = st.radio("", ["📁  Upload CSV", "🔌  LeadSquared API"],
                           label_visibility="collapsed")

    if data_source == "🔌  LeadSquared API":
        st.subheader("LeadSquared credentials")
        ls_host   = st.text_input("Host URL",   "https://api.in.leadsquared.com")
        ls_key    = st.text_input("Access Key",  type="password")
        ls_secret = st.text_input("Secret Key",  type="password")
        ls_field  = st.text_input("Outcome field key", "mx_Connected_Outcome",
                                  help="Custom activity field name in your LeadSquared config")
        ls_days   = st.slider("Fetch last N days", 30, 365, 180)

        if st.button("🔄  Refresh from LeadSquared", use_container_width=True, type="primary"):
            with st.spinner("Connecting to LeadSquared…"):
                df_api, err = fetch_leadsquared(ls_host, ls_key, ls_secret, ls_field, ls_days)
                if err:
                    st.error(f"API error: {err}")
                else:
                    buf = io.BytesIO()
                    df_api.to_csv(buf, index=False)
                    st.session_state.raw_bytes    = buf.getvalue()
                    st.session_state.last_refresh = datetime.now()
                    st.success(f"✅  {len(df_api):,} activity records loaded")
                    st.rerun()
    else:
        uploaded = st.file_uploader("Upload CSV export", type=["csv"])
        if uploaded:
            st.session_state.raw_bytes    = uploaded.read()
            st.session_state.last_refresh = datetime.now()
            st.success("✅  File loaded")

    if st.session_state.last_refresh:
        st.caption(f"Last updated: {st.session_state.last_refresh.strftime('%d %b %Y %H:%M')}")

# ── Guard: need data ──────────────────────────────────────────────
if st.session_state.raw_bytes is None:
    st.info("👈  Upload your LeadSquared activity CSV (or connect via API) in the sidebar to begin.")
    st.stop()

# ── Process ───────────────────────────────────────────────────────
with st.spinner("Building lead summaries…"):
    leads_all = process_raw_data(st.session_state.raw_bytes)
    leads_all = add_time_features(leads_all, ref_date)
    rates     = compute_rates(leads_all, denom_thresholds, DEFAULT_WINDOW_BOUNDS)

leads_active = leads_all[leads_all["current_stage"].isin(STAGES)].copy()

# ── TABS ──────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠  Predictor Engine",
    "🔄  Conversion Lifecycle",
    "📈  Survival Curves",
    "🎯  Lead Scores",
])


# ─────────────────────────────────────────────────────────────────
# TAB 1 — PREDICTOR ENGINE
# ─────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Enter your current lead counts")
    st.caption("Defaults auto-filled from the uploaded data. Override if needed.")

    c1, c2, c3 = st.columns(3)
    hot_n  = c1.number_input("🔴  Hot leads",  min_value=0,
                              value=int((leads_active["current_stage"] == HOT).sum()),  step=1)
    warm_n = c2.number_input("🟡  Warm leads", min_value=0,
                              value=int((leads_active["current_stage"] == WARM).sum()), step=1)
    cold_n = c3.number_input("🔵  Cold leads", min_value=0,
                              value=int((leads_active["current_stage"] == COLD).sum()), step=1)

    counts = {HOT: hot_n, WARM: warm_n, COLD: cold_n}

    st.divider()

    # KPI strip
    total_leads = hot_n + warm_n + cold_n
    pred_30d = round(sum(
        counts[s] * sum(rates.get(s, {}).get(b, {}).get("rate", 0)
                        for b in BUCKET_NAMES[:3])   # 0-30 days
        for s in STAGES
    ))
    pred_all = round(sum(
        counts[s] * sum(rates.get(s, {}).get(b, {}).get("rate", 0) for b in BUCKET_NAMES)
        for s in STAGES
    ))
    overall_rate = round(leads_all["converted"].mean() * 100, 1)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Active leads",           f"{total_leads:,}")
    k2.metric("Predicted — next 30d",   f"{pred_30d:,}")
    k3.metric("Predicted — 30+ days",   f"{pred_all - pred_30d:,}")
    k4.metric("Historical conversion %", f"{overall_rate}%")

    st.divider()
    st.subheader("Predictions by stage × time bucket")

    pred_rows = []
    for stage in STAGES:
        row = {"Stage": STAGE_LABEL[stage], "Current leads": f"{counts[stage]:,}"}
        total_pred_stage = 0
        for bkt in BUCKET_NAMES:
            d    = rates.get(stage, {}).get(bkt, {})
            exp  = round(counts[stage] * d.get("rate", 0))
            row[bkt] = f"{d.get('rate_pct', 0):.1f}%  →  {exp}"
            total_pred_stage += exp
        row["Total predicted"] = total_pred_stage
        pred_rows.append(row)

    st.dataframe(pd.DataFrame(pred_rows), use_container_width=True, hide_index=True)

    st.divider()
    col_a, col_b = st.columns(2)
    col_a.plotly_chart(fig_predictions_bar(rates, counts), use_container_width=True)
    col_b.plotly_chart(fig_daily_forecast(leads_active, rates, ref_date), use_container_width=True)

    with st.expander("📊  Full rate breakdown — denominator, numerator, rate for every cell"):
        rate_rows = []
        for stage in STAGES:
            for bkt in BUCKET_NAMES:
                d = rates.get(stage, {}).get(bkt, {})
                rate_rows.append({
                    "Stage": STAGE_LABEL[stage], "Bucket": bkt,
                    "Denominator (mature leads)": d.get("denom", 0),
                    "Numerator (converted)":       d.get("num", 0),
                    "Conversion rate":             f"{d.get('rate_pct', 0):.2f}%",
                })
        st.dataframe(pd.DataFrame(rate_rows), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────
# TAB 2 — CONVERSION LIFECYCLE
# ─────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("How leads flow through stages and reach conversion")

    row_top = st.columns([3, 2])
    row_top[0].plotly_chart(fig_sankey(leads_all), use_container_width=True)
    row_top[1].plotly_chart(fig_funnel(leads_all), use_container_width=True)

    st.divider()

    row_mid = st.columns(2)
    row_mid[0].plotly_chart(fig_stage_duration(leads_all), use_container_width=True)
    row_mid[1].plotly_chart(fig_oscillation(leads_all), use_container_width=True)

    rep_fig = fig_rep_heatmap(leads_all)
    if rep_fig:
        st.divider()
        st.subheader("Rep performance — who converts which stage best?")
        st.plotly_chart(rep_fig, use_container_width=True)
    else:
        st.caption("Rep heatmap not shown — owner data absent or fewer than 10 leads per rep/stage.")


# ─────────────────────────────────────────────────────────────────
# TAB 3 — SURVIVAL CURVES
# ─────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Survival analysis — cumulative conversion probability over time")

    survival_data = build_survival_data(leads_all)

    if not survival_data:
        st.warning("Not enough historical data to fit survival curves.")
    else:
        # Milestone cards
        cols = st.columns(3)
        for i, stage in enumerate(STAGES):
            if stage not in survival_data:
                continue
            d     = survival_data[stage]
            color = STAGE_COLOR[stage]
            with cols[i]:
                st.markdown(f"**{STAGE_LABEL[stage]}** — {d['n']:,} leads, "
                            f"{d['n_conv']:,} converted")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("7 days",  f"{d['prob_7d']}%")
                m2.metric("14 days", f"{d['prob_14d']}%")
                m3.metric("30 days", f"{d['prob_30d']}%")
                m4.metric("60 days", f"{d['prob_60d']}%")

        st.divider()
        st.plotly_chart(fig_survival(survival_data), use_container_width=True)

        with st.expander("How to read this chart"):
            st.markdown("""
            **What it shows:**  For each starting stage (Hot / Warm / Cold), the curve shows
            what percentage of those leads had converted (Booked or Reserved) by each day
            from their D0 (first date tagged in that stage).

            **Steep early rise** = many leads convert fast — typical for Hot.
            **Flat curve** = most conversions happen slowly or not at all — typical for Cold.
            **Vertical dotted lines** mark the 7, 14, and 30-day buckets.

            **Survival analysis** correctly handles leads still in the pipeline
            (they are "censored" — we know they haven't converted *yet*, and they
            still contribute to the denominator until they do or leave).
            """)


# ─────────────────────────────────────────────────────────────────
# TAB 4 — LEAD SCORES
# ─────────────────────────────────────────────────────────────────
with tab4:
    st.subheader("Per-lead conversion scores — ranked by priority")
    st.caption(
        "Score = base stage rate × oscillation penalty × stall penalty. "
        "Leads with more stage reversals or stalling in current stage score lower."
    )

    scored = score_leads(leads_active, rates)

    if scored.empty:
        st.info("No active leads to score.")
    else:
        # Filter controls
        f1, f2, f3, f4 = st.columns(4)
        stage_filter = f1.multiselect(
            "Stage", STAGES, default=STAGES,
            format_func=lambda x: STAGE_LABEL[x]
        )
        min_score = f2.slider("Min score (%)", 0, 100, 0)
        max_osc   = f3.slider("Max oscillations", 0, 10, 10)
        max_stall = f4.slider("Max days in stage", 0, 180, 180)

        filtered = scored[
            scored["current_stage"].isin(stage_filter) &
            (scored["conv_score"] >= min_score) &
            (scored["oscillations"] <= max_osc) &
            (scored["days_in_current_stage"].fillna(0) <= max_stall)
        ]

        st.caption(f"Showing **{len(filtered):,}** of {len(scored):,} active leads")

        display_cols = [
            ("priority",              "Priority"),
            ("name",                  "Name"),
            ("phone",                 "Phone"),
            ("current_stage",         "Current stage"),
            ("days_in_current_stage", "Days in stage"),
            ("oscillations",          "Oscillations"),
            ("touch_count",           "Touches"),
            ("conv_score",            "Score (%)"),
            ("predicted_bucket",      "Predicted bucket"),
        ]
        exist_cols = [c for c, _ in display_cols if c in filtered.columns]
        df_show = filtered[exist_cols].copy()
        df_show.columns = [l for c, l in display_cols if c in exist_cols]
        if "Current stage" in df_show.columns:
            df_show["Current stage"] = df_show["Current stage"].str.replace("Interested-", "")

        st.dataframe(
            df_show.head(1000),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Score (%)": st.column_config.ProgressColumn(
                    "Score (%)", min_value=0, max_value=100, format="%.1f"
                )
            },
        )

        csv_dl = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️  Download scored leads CSV",
            csv_dl, "scored_leads.csv", "text/csv",
        )
