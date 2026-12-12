from flask import Flask, render_template, request, jsonify
from pathlib import Path
import pandas as pd
import math
import os

app = Flask(__name__, template_folder='.')
app.config['MAX_CONTENT_LENGTH'] = 12 * 1024 * 1024
BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / 'data'
DATA_DIR.mkdir(exist_ok=True)
MATCHES_FILE = DATA_DIR / 'matches.csv'

COMPETITIONS = [
    'Premier League', 'La Liga', 'Bundesliga', 'Serie A', 'Ligue 1',
    'Champions League', 'Europa League', 'Indian Super League'
]
REQUIRED = ['date', 'league', 'home_team', 'away_team', 'home_goals', 'away_goals']


def load_matches():
    if MATCHES_FILE.exists():
        try:
            df = pd.read_csv(MATCHES_FILE)
            if all(c in df.columns for c in REQUIRED):
                return df[REQUIRED].copy()
        except Exception:
            pass
    return pd.DataFrame(columns=REQUIRED)


def poisson(lam, k):
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def expected_goals(league, home, away):
    df = load_matches()
    if df.empty:
        return 1.50, 1.15, 'No historical matches uploaded yet. Generic baseline estimates are being used.'
    df['home_goals'] = pd.to_numeric(df['home_goals'], errors='coerce')
    df['away_goals'] = pd.to_numeric(df['away_goals'], errors='coerce')
    df = df.dropna(subset=['home_goals', 'away_goals'])
    df = df[df['league'].astype(str).str.casefold() == league.casefold()]
    if df.empty:
        return 1.50, 1.15, 'No imported matches found for this competition. Generic baseline estimates are being used.'

    def team_scoring(team):
        rows = df[(df.home_team.astype(str).str.casefold() == team.casefold()) |
                  (df.away_team.astype(str).str.casefold() == team.casefold())].tail(10)
        if rows.empty:
            return None
        goals = []
        for _, row in rows.iterrows():
            goals.append(float(row.home_goals) if str(row.home_team).casefold() == team.casefold()
                         else float(row.away_goals))
        return sum(goals) / len(goals)

    h, a = team_scoring(home), team_scoring(away)
    if h is None or a is None:
        return 1.50, 1.15, 'One or both teams have no matching history in the uploaded data. Generic baseline used.'
    return (max(.25, min(3.2, .55 * h + .45 * 1.50)),
            max(.25, min(3.2, .55 * a + .45 * 1.15)),
            'Expected goals blend recent scoring in your imported competition data with a generic prior. Opponent strength and venue adjustments are not yet included.')


@app.route('/')
def home():
    return render_template('index.html', competitions=COMPETITIONS)


@app.route('/health')
def health():
    return jsonify(status='ok', app='MatchMind AI')


@app.route('/api/status')
def status():
    df = load_matches()
    return jsonify(historical_matches=int(len(df)), competitions=COMPETITIONS,
                   model='Poisson baseline', live_data='Not connected',
                   note='Live fixtures, injuries, line-ups and odds are not connected. Free hosting may not preserve uploaded files after a restart or redeploy.')


@app.route('/api/overview')
def overview():
    df = load_matches()
    counts = {league: 0 for league in COMPETITIONS}
    if not df.empty:
        for league, count in df['league'].astype(str).value_counts().items():
            if league in counts:
                counts[league] = int(count)
    return jsonify(competitions=counts, total_matches=int(len(df)))


@app.route('/api/recent')
def recent():
    df = load_matches()
    if df.empty:
        return jsonify(matches=[])
    rows = df.tail(8).fillna('').to_dict(orient='records')
    matches = []
    for row in rows:
        matches.append({
            'date': str(row.get('date', '')),
            'league': str(row.get('league', '')),
            'home_team': str(row.get('home_team', '')),
            'away_team': str(row.get('away_team', '')),
            'score': f"{row.get('home_goals', '')} – {row.get('away_goals', '')}"
        })
    return jsonify(matches=matches)


@app.route('/api/predict', methods=['POST'])
def predict():
    payload = request.get_json(silent=True) or {}
    league = str(payload.get('league', '')).strip()
    home = str(payload.get('home', '')).strip()
    away = str(payload.get('away', '')).strip()
    if league not in COMPETITIONS:
        return jsonify(error='Choose one of the supported competitions.'), 400
    if not home or not away or home.casefold() == away.casefold():
        return jsonify(error='Enter two different team names.'), 400
    try:
        hxg = float(payload['hxg']) if payload.get('hxg') not in (None, '') else None
        axg = float(payload['axg']) if payload.get('axg') not in (None, '') else None
        if (hxg is not None and not 0.1 <= hxg <= 5) or (axg is not None and not 0.1 <= axg <= 5):
            raise ValueError()
    except (ValueError, TypeError):
        return jsonify(error='Expected goals must be between 0.1 and 5.'), 400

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
    vals = [round(p_home * 100, 1), round(p_draw * 100, 1), round(p_away * 100, 1)]
    vals[2] = round(100 - vals[0] - vals[1], 1)
    labels = ['Home win', 'Draw', 'Away win']
    return jsonify(home=vals[0], draw=vals[1], away=vals[2],
                   expected_home=round(eg_home, 2), expected_away=round(eg_away, 2),
                   score=f'{best_score[0]}–{best_score[1]}',
                   favourite=labels[max(range(3), key=lambda i: vals[i])],
                   explanation=note + ' This is an experimental baseline, not a calibrated professional forecast.')


@app.route('/api/import', methods=['POST'])
def import_csv():
    upload = request.files.get('file')
    if not upload or not upload.filename.lower().endswith('.csv'):
        return jsonify(error='Upload a CSV file.'), 400
    try:
        incoming = pd.read_csv(upload)
        missing = [c for c in REQUIRED if c not in incoming.columns]
        if missing:
            return jsonify(error='CSV is missing required columns: ' + ', '.join(missing)), 400
        incoming = incoming[REQUIRED].copy()
        incoming['home_goals'] = pd.to_numeric(incoming['home_goals'], errors='raise')
        incoming['away_goals'] = pd.to_numeric(incoming['away_goals'], errors='raise')
        old = load_matches()
        combined = pd.concat([old, incoming], ignore_index=True).drop_duplicates()
        combined.to_csv(MATCHES_FILE, index=False)
        return jsonify(message=f'Imported {len(incoming)} rows. {len(combined)} unique matches are currently available.')
    except Exception as exc:
        return jsonify(error=f'Could not import CSV: {exc}'), 400


if __name__ == '__main__':
    port = int(os.environ.get('PORT', '5000'))
    app.run(host='0.0.0.0', port=port)
