from flask import Flask, render_template, request, jsonify
from pathlib import Path
import pandas as pd
import math, os

app = Flask(__name__, template_folder=".")
BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
DATA_DIR.mkdir(exist_ok=True)
MATCHES_FILE = DATA_DIR / "matches.csv"

COMPETITIONS = [
    "Indian Super League", "Premier League", "La Liga", "Bundesliga",
    "Serie A", "Ligue 1", "Europa League", "Champions League"
]
REQUIRED = ["date", "league", "home_team", "away_team", "home_goals", "away_goals"]

def load_matches():
    if MATCHES_FILE.exists():
        try:
            df = pd.read_csv(MATCHES_FILE)
            if all(c in df.columns for c in REQUIRED):
                return df
        except Exception:
            pass
    return pd.DataFrame(columns=REQUIRED)

def poisson(lam, k):
    return math.exp(-lam) * (lam ** k) / math.factorial(k)

def expected_goals(league, home, away):
    df = load_matches()
    if df.empty:
        return 1.50, 1.15, "No historical matches uploaded yet. Baseline estimates are generic and should not be treated as team-specific."
    df = df.copy()
    df["home_goals"] = pd.to_numeric(df["home_goals"], errors="coerce")
    df["away_goals"] = pd.to_numeric(df["away_goals"], errors="coerce")
    df = df.dropna(subset=["home_goals", "away_goals"])
    df = df[df["league"].astype(str).str.casefold() == league.casefold()]
    if df.empty:
        return 1.50, 1.15, "No imported matches found for this competition. Generic baseline estimates are being used."
    def team_scoring(team):
        rows = df[(df.home_team.astype(str).str.casefold() == team.casefold()) |
                  (df.away_team.astype(str).str.casefold() == team.casefold())].tail(10)
        if rows.empty:
            return None
        goals = []
        for _, r in rows.iterrows():
            if str(r.home_team).casefold() == team.casefold():
                goals.append(float(r.home_goals))
            else:
                goals.append(float(r.away_goals))
        return sum(goals) / len(goals)
    h, a = team_scoring(home), team_scoring(away)
    if h is None or a is None:
        return 1.50, 1.15, "One or both teams have no matching history in the uploaded data. Generic baseline used for missing information."
    # Shrink small samples toward generic priors to reduce extreme estimates.
    return max(.25, min(3.2, .55*h + .45*1.50)), max(.25, min(3.2, .55*a + .45*1.15)), \
        "Expected goals blend each team's recent scoring in the imported competition with a generic prior. Opponent strength and venue adjustments are not yet included."

@app.route("/")
def home():
    return render_template("index.html", competitions=COMPETITIONS)

@app.route("/health")
def health():
    return jsonify(status="ok", app="MatchMind AI")

@app.route("/api/status")
def status():
    df = load_matches()
    return jsonify(
        historical_matches=int(len(df)),
        competitions=COMPETITIONS,
        model="Poisson baseline",
        live_data="Not connected",
        note="Free hosting may not preserve uploaded files after a restart or redeploy."
    )

@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    league = str(payload.get("league", "")).strip()
    home = str(payload.get("home", "")).strip()
    away = str(payload.get("away", "")).strip()
    if league not in COMPETITIONS:
        return jsonify(error="Choose one of the supported competitions."), 400
    if not home or not away or home.casefold() == away.casefold():
        return jsonify(error="Enter two different team names."), 400
    try:
        hxg = float(payload["hxg"]) if payload.get("hxg") not in (None, "") else None
        axg = float(payload["axg"]) if payload.get("axg") not in (None, "") else None
        if (hxg is not None and not 0.1 <= hxg <= 5) or (axg is not None and not 0.1 <= axg <= 5):
            raise ValueError()
    except (ValueError, TypeError):
        return jsonify(error="Expected goals must be between 0.1 and 5."), 400
    eg_home, eg_away, note = expected_goals(league, home, away)
    eg_home = hxg if hxg is not None else eg_home
    eg_away = axg if axg is not None else eg_away
    matrix = {(i, j): poisson(eg_home, i) * poisson(eg_away, j)
              for i in range(9) for j in range(9)}
    total = sum(matrix.values())
    p_home = sum(v for (i, j), v in matrix.items() if i > j) / total
    p_draw = sum(v for (i, j), v in matrix.items() if i == j) / total
    p_away = sum(v for (i, j), v in matrix.items() if i < j) / total
    best_score = max(matrix, key=matrix.get)
    vals = [round(p_home*100, 1), round(p_draw*100, 1), round(p_away*100, 1)]
    vals[2] = round(100 - vals[0] - vals[1], 1)
    labels = ["Home win", "Draw", "Away win"]
    return jsonify(
        home=vals[0], draw=vals[1], away=vals[2],
        expected_home=round(eg_home, 2), expected_away=round(eg_away, 2),
        score=f"{best_score[0]}–{best_score[1]}",
        favourite=labels[max(range(3), key=lambda i: vals[i])],
        explanation=note + " This is an experimental baseline, not a calibrated professional forecast."
    )

@app.route("/api/import", methods=["POST"])
def import_csv():
    upload = request.files.get("file")
    if not upload or not upload.filename.lower().endswith(".csv"):
        return jsonify(error="Upload a CSV file."), 400
    try:
        incoming = pd.read_csv(upload)
        missing = [c for c in REQUIRED if c not in incoming.columns]
        if missing:
            return jsonify(error="CSV is missing required columns: " + ", ".join(missing)), 400
        incoming = incoming[REQUIRED].copy()
        incoming["home_goals"] = pd.to_numeric(incoming["home_goals"], errors="raise")
        incoming["away_goals"] = pd.to_numeric(incoming["away_goals"], errors="raise")
        old = load_matches()
        combined = pd.concat([old, incoming], ignore_index=True).drop_duplicates()
        combined.to_csv(MATCHES_FILE, index=False)
        return jsonify(message=f"Imported {len(incoming)} rows. {len(combined)} unique matches are currently available.")
    except Exception as exc:
        return jsonify(error=f"Could not import CSV: {exc}"), 400

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
