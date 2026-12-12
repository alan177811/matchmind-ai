# MatchMind AI — Online Personal Football Dashboard

This is the first deployable online milestone. It provides a responsive web dashboard, a Poisson-based 1X2 probability calculator, and CSV historical-results import.

## Deploy free on Render using GitHub
1. Create a GitHub account if needed: https://github.com/
2. Create a new repository named `matchmind-ai`.
3. Upload the contents of this project folder to the repository (the files must be at the repository root).
4. Create a Render account: https://render.com/
5. In Render choose **New + → Blueprint**, connect your GitHub repository, and deploy.
6. Render reads `render.yaml` and creates the free web service.
7. Open the `onrender.com` URL Render gives you. Anyone with that link can access it.

## Included
- Eight requested competitions.
- Responsive mobile/desktop website.
- Home/draw/away probability estimates and most-likely score.
- CSV upload using columns: `date,league,home_team,away_team,home_goals,away_goals`.
- Basic historical team-scoring averages, blended toward neutral priors.
- Health/status endpoint at `/health`.

## Important limitations
- This is an initial working baseline, not a professional trained ML system.
- It does not fetch fixtures or live scores automatically.
- It does not include verified injury, lineup, player-form or odds data.
- Probabilities are model estimates, not guarantees or betting advice.
- Render free services may sleep when idle. Their local filesystem is ephemeral; uploaded CSV data may disappear after restart/redeploy. For persistent history, add a hosted database (e.g. PostgreSQL) in a later version.
- Public link access means anyone who knows the URL can use the site. There is no login in this version. Do not upload sensitive data.

## Local test
`pip install -r requirements.txt`
`python app.py`
Open `http://127.0.0.1:5000`.
