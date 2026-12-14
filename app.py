from flask import Flask, render_template, request, jsonify
from pathlib import Path
import pandas as pd
import math
import os
import json
import time
import urllib.request
import urllib.parse
import urllib.error
from datetime import datetime

# API-FOOTBALL CONNECTION
API_KEY = os.environ.get("APIFOOTBALL_KEY", "").strip()
API_BASE = "https://v3.football.api-sports.io"

API_LEAGUES = {
    "Premier League": 39,
    "La Liga": 140,
    "Bundesliga": 78,
    "Serie A": 135,
    "Ligue 1": 61,
    "Champions League": 2,
    "Europa League": 3,
    "Indian Super League": 323
}

API_CACHE = {}
API_CACHE_MAX_ITEMS = 500


def api_get(endpoint, params=None, cache_seconds=300):
    """GET helper with caching and useful API-Football error details."""
    if not API_KEY:
        return {"error": "APIFOOTBALL_KEY is missing in Render environment variables."}

    params = params or {}
    cache_key = (endpoint, tuple(sorted((str(k), str(v)) for k, v in params.items())))
    now = time.time()

    cached = API_CACHE.get(cache_key)
    if cached and now - cached["time"] < cache_seconds:
        return cached["data"]

    query = urllib.parse.urlencode(params)
    url = f"{API_BASE}/{endpoint}"
    if query:
        url += "?" + query

    req = urllib.request.Request(
        url,
        headers={"x-apisports-key": API_KEY, "Accept": "application/json"},
        method="GET"
    )

    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            raw = response.read().decode("utf-8")
            data = json.loads(raw) if raw else {}

        # API-Football can return HTTP 200 while reporting an API-level error.
        if isinstance(data, dict) and data.get("errors"):
            return data

        if len(API_CACHE) >= API_CACHE_MAX_ITEMS:
            oldest_key = min(API_CACHE, key=lambda key: API_CACHE[key]["time"])
            API_CACHE.pop(oldest_key, None)

        API_CACHE[cache_key] = {"time": now, "data": data}
        return data

    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8")
            detail = json.loads(body) if body else {}
        except Exception:
            detail = {}
        return {
            "error": f"API-Football HTTP {exc.code}",
            "details": detail.get("errors", detail) if isinstance(detail, dict) else str(detail)
        }
    except Exception as exc:
        return {"error": str(exc)}


def current_season():
    # API-Football generally identifies European football seasons by start year.
    today = datetime.now()
    return today.year if today.month >= 7 else today.year - 1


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
        rows = df[
            (df.home_team.astype(str).str.casefold() == team.casefold()) |
            (df.away_team.astype(str).str.casefold() == team.casefold())
        ].tail(10)
        if rows.empty:
            return None
        goals = []
        for _, row in rows.iterrows():
            goals.append(
                float(row.home_goals)
                if str(row.home_team).casefold() == team.casefold()
                else float(row.away_goals)
            )
        return sum(goals) / len(goals)

    home_avg, away_avg = team_scoring(home), team_scoring(away)
    if home_avg is None or away_avg is None:
        return 1.50, 1.15, 'One or both teams have no matching history in the uploaded data. Generic baseline used.'

    return (
        max(.25, min(3.2, .55 * home_avg + .45 * 1.50)),
        max(.25, min(3.2, .55 * away_avg + .45 * 1.15)),
        'Expected goals blend recent scoring in your imported competition data with a generic prior. Opponent strength and venue adjustments are not yet included.'
    )


def format_fixture(item, league_name):
    fixture = item.get('fixture', {})
    teams = item.get('teams', {})
    goals = item.get('goals', {})
    status_info = fixture.get('status', {})
    return {
        'id': fixture.get('id'),
        'league': league_name,
        'date': fixture.get('date'),
        'status': status_info.get('short'),
        'status_long': status_info.get('long'),
        'elapsed': status_info.get('elapsed'),
        'home_team': teams.get('home', {}).get('name'),
        'away_team': teams.get('away', {}).get('name'),
        'home_logo': teams.get('home', {}).get('logo'),
        'away_logo': teams.get('away', {}).get('logo'),
        'home_goals': goals.get('home'),
        'away_goals': goals.get('away'),
        'venue': fixture.get('venue', {}).get('name')
    }


@app.route('/')
def home():
    return render_template('index.html', competitions=COMPETITIONS)


@app.route('/health')
def health():
    return jsonify(status='ok', app='MatchMind AI')


@app.route('/api/status')
def status():
    df = load_matches()
    result = api_get('status', cache_seconds=60)

    api_errors = result.get('errors') if isinstance(result, dict) else None
    connected = (
        isinstance(result, dict)
        and 'error' not in result
        and not api_errors
        and isinstance(result.get('response'), dict)
    )

    # Do not depend on the subscription.active field: some valid status
    # responses do not expose it in the same shape.
    response = {
        'historical_matches': int(len(df)),
        'competitions': COMPETITIONS,
        'model': 'Poisson baseline',
        'api_configured': bool(API_KEY),
        'live_data': 'Connected' if connected else 'Connection unavailable',
        'note': 'API status endpoint checked. Fixture and standings availability depends on API-Football coverage and season data.'
    }
    if not API_KEY:
        response['api_error'] = 'APIFOOTBALL_KEY is missing in Render.'
    elif not connected:
        response['api_error'] = result.get('error') or api_errors or result.get('details') or 'API status check did not return the expected response.'
    return jsonify(response)


@app.route('/api/overview')
def overview():
    df = load_matches()
    counts = {league: 0 for league in COMPETITIONS}
    if not df.empty:
        for league, count in df['league'].astype(str).value_counts().items():
            if league in counts:
                counts[league] = int(count)
    return jsonify(competitions=counts, total_matches=int(len(df)))


@app.route('/api/fixtures')
def fixtures():
    league_name = request.args.get('league', '').strip()
    mode = request.args.get('mode', 'upcoming').strip().lower()

    if league_name and league_name not in API_LEAGUES:
        return jsonify(error='Unsupported competition.', matches=[]), 400
    if mode not in ('upcoming', 'recent', 'live'):
        return jsonify(error="mode must be 'upcoming', 'recent', or 'live'.", matches=[]), 400

    selected = {league_name: API_LEAGUES[league_name]} if league_name else API_LEAGUES
    all_matches = []
    errors = {}

    for name, league_id in selected.items():
        params = {'league': league_id, 'season': current_season()}

        # IMPORTANT: API-Football's last, next and live filters are separate.
        if mode == 'upcoming':
            params['next'] = 10
        elif mode == 'recent':
            params['last'] = 5
        else:
            params['live'] = 'all'

        data = api_get('fixtures', params, cache_seconds=180 if mode == 'live' else 600)

        if not isinstance(data, dict) or 'error' in data or data.get('errors'):
            errors[name] = (
                data.get('error') or data.get('errors') or data.get('details') or 'Unknown API error'
                if isinstance(data, dict) else 'Invalid API response'
            )
            continue

        for item in data.get('response', []):
            all_matches.append(format_fixture(item, name))

    all_matches.sort(key=lambda x: x.get('date') or '', reverse=(mode == 'recent'))

    return jsonify(
        matches=all_matches,
        total=len(all_matches),
        errors=errors,
        mode=mode,
        season=current_season(),
        source='API-Football'
    )


@app.route('/api/standings')
def standings():
    league_name = request.args.get('league', '').strip()
    if league_name not in API_LEAGUES:
        return jsonify(error='Select a supported competition.', standings=[]), 400

    data = api_get(
        'standings',
        {'league': API_LEAGUES[league_name], 'season': current_season()},
        cache_seconds=3600
    )

    if not isinstance(data, dict) or 'error' in data or data.get('errors'):
        details = {}
        if isinstance(data, dict):
            details = data.get('errors') or data.get('details') or data.get('error')
        return jsonify(
            error='Could not retrieve standings from API-Football.',
            details=details,
            standings=[],
            season=current_season()
        ), 502

    response = data.get('response', [])
    if not response:
        return jsonify(
            league=league_name,
            standings=[],
            note='No standings are currently available for this competition and season.'
        )

    groups = response[0].get('league', {}).get('standings', [])
    table = []
    for group in groups:
        for item in group:
            team = item.get('team', {})
            all_stats = item.get('all', {})
            goals = all_stats.get('goals', {})
            table.append({
                'rank': item.get('rank'),
                'team': team.get('name'),
                'logo': team.get('logo'),
                'played': all_stats.get('played'),
                'win': all_stats.get('win'),
                'draw': all_stats.get('draw'),
                'lose': all_stats.get('lose'),
                'goals_for': goals.get('for'),
                'goals_against': goals.get('against'),
                'points': item.get('points')
            })

    return jsonify(league=league_name, standings=table, season=current_season())


@app.route('/api/recent')
def recent():
    # Prefer API-Football recent fixtures when a competition is selected.
    league_name = request.args.get('league', '').strip()
    if league_name:
        if league_name not in API_LEAGUES:
            return jsonify(error='Unsupported competition.', matches=[]), 400
        return fixtures_for_recent(league_name)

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


def fixtures_for_recent(league_name):
    league_id = API_LEAGUES[league_name]
    data = api_get(
        'fixtures',
        {'league': league_id, 'season': current_season(), 'last': 8},
        cache_seconds=600
    )
    if not isinstance(data, dict) or 'error' in data or data.get('errors'):
        details = data.get('error') or data.get('errors') or data.get('details') if isinstance(data, dict) else 'Invalid API response'
        return jsonify(matches=[], error='Recent fixtures unavailable.', details=details), 502
    matches = [format_fixture(item, league_name) for item in data.get('response', [])]
    matches.sort(key=lambda x: x.get('date') or '', reverse=True)
    return jsonify(matches=matches, total=len(matches), source='API-Football')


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

    matrix = {
        (i, j): poisson(eg_home, i) * poisson(eg_away, j)
        for i in range(9) for j in range(9)
    }
    total = sum(matrix.values())
    p_home = sum(v for (i, j), v in matrix.items() if i > j) / total
    p_draw = sum(v for (i, j), v in matrix.items() if i == j) / total
    p_away = sum(v for (i, j), v in matrix.items() if i < j) / total
    best_score = max(matrix, key=matrix.get)

    vals = [
        round(p_home * 100, 1),
        round(p_draw * 100, 1),
        round(p_away * 100, 1)
    ]
    vals[2] = round(100 - vals[0] - vals[1], 1)
    labels = ['Home win', 'Draw', 'Away win']

    return jsonify(
        home=vals[0],
        draw=vals[1],
        away=vals[2],
        expected_home=round(eg_home, 2),
        expected_away=round(eg_away, 2),
        score=f'{best_score[0]}–{best_score[1]}',
        favourite=labels[max(range(3), key=lambda i: vals[i])],
        explanation=note + ' This is an experimental baseline, not a calibrated professional forecast.'
    )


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
        return jsonify(
            message=f'Imported {len(incoming)} rows. {len(combined)} unique matches are currently available.'
        )
    except Exception as exc:
        return jsonify(error=f'Could not import CSV: {exc}'), 400


if __name__ == '__main__':
    port = int(os.environ.get('PORT', '5000'))
    app.run(host='0.0.0.0', port=port)
