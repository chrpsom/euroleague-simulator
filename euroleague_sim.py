import pandas as pd
import numpy as np

# -----------------------------
# Settings
# -----------------------------
N_SIMS = 20000          # πόσες προσομοιώσεις (π.χ. 10k-100k)
K = 18                  # Elo update factor (τυπικές τιμές 10-30)
HOME_ADV = 65           # Elo πόντοι home advantage (50-100)
BASE_ELO = 1500         # αν λείπει η στήλη elo

TOP6 = 6
TOP10 = 10

RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)


# -----------------------------
# Elo helpers
# -----------------------------
def win_prob(elo_home: float, elo_away: float) -> float:
    """Probability home team wins (Elo logistic)."""
    return 1.0 / (1.0 + 10 ** ((elo_away - elo_home) / 400.0))

def update_elo(elo_w: float, elo_l: float, p_w: float, k: float) -> tuple[float, float]:
    """Update winner/loser Elo given winner pre-win probability p_w."""
    # Winner gets (1 - p_w), loser gets (0 - (1-p_w)) = -(1-p_w)
    delta = k * (1.0 - p_w)
    return elo_w + delta, elo_l - delta


# -----------------------------
# Load data
# -----------------------------
standings = pd.read_csv("standings.csv")
games = pd.read_csv("games_remaining.csv")

# sanitize columns
standings.columns = [c.strip().lower() for c in standings.columns]
games.columns = [c.strip().lower() for c in games.columns]

required_st_cols = {"team", "wins", "losses"}
required_g_cols = {"home", "away"}

if not required_st_cols.issubset(set(standings.columns)):
    raise ValueError(f"standings.csv must have columns: {sorted(required_st_cols)} (and optional 'elo').")

if not required_g_cols.issubset(set(games.columns)):
    raise ValueError(f"games_remaining.csv must have columns: {sorted(required_g_cols)}.")

if "elo" not in standings.columns:
    standings["elo"] = BASE_ELO

# basic maps
teams = standings["team"].astype(str).tolist()
team_to_idx = {t: i for i, t in enumerate(teams)}

# validate teams in games
missing = set(games["home"]).union(set(games["away"])) - set(teams)
if missing:
    raise ValueError(f"These teams exist in games_remaining.csv but not in standings.csv: {sorted(missing)}")

base_wins = standings["wins"].to_numpy(dtype=int)
base_losses = standings["losses"].to_numpy(dtype=int)
base_elo = standings["elo"].to_numpy(dtype=float)

home_idx = games["home"].map(team_to_idx).to_numpy(dtype=int)
away_idx = games["away"].map(team_to_idx).to_numpy(dtype=int)

n_teams = len(teams)
n_games = len(games)


# -----------------------------
# Monte Carlo simulation
# -----------------------------
final_wins = np.zeros((N_SIMS, n_teams), dtype=int)
final_losses = np.zeros((N_SIMS, n_teams), dtype=int)

for s in range(N_SIMS):
    wins = base_wins.copy()
    losses = base_losses.copy()
    elo = base_elo.copy()

    for g in range(n_games):
        h = home_idx[g]
        a = away_idx[g]

        elo_h = elo[h] + HOME_ADV
        elo_a = elo[a]

        p_home = win_prob(elo_h, elo_a)
        home_wins = rng.random() < p_home

        if home_wins:
            wins[h] += 1
            losses[a] += 1
            # update Elo (use p of winner)
            elo[h], elo[a] = update_elo(elo[h], elo[a], p_home, K)
        else:
            wins[a] += 1
            losses[h] += 1
            p_away = 1.0 - p_home
            elo[a], elo[h] = update_elo(elo[a], elo[h], p_away, K)

    final_wins[s, :] = wins
    final_losses[s, :] = losses


# -----------------------------
# Rank positions per simulation
# -----------------------------
# Ranking primarily by wins descending. (Ties: random tie-break here for simplicity.)
# Αν θέλεις head-to-head tie-break, γίνεται, απλά είναι επόμενο βήμα.
noise = rng.random(final_wins.shape) * 1e-6
score = final_wins + noise

# positions[s, team] = finishing position (1..n_teams)
order = np.argsort(-score, axis=1)  # teams sorted best->worst
positions = np.empty_like(order)
for s in range(N_SIMS):
    positions[s, order[s]] = np.arange(1, n_teams + 1)

# -----------------------------
# Summaries
# -----------------------------
avg_wins = final_wins.mean(axis=0)
avg_pos = positions.mean(axis=0)

# Probability of each position
pos_probs = {}
for pos in range(1, n_teams + 1):
    pos_probs[pos] = (positions == pos).mean(axis=0)

top6_prob = (positions <= TOP6).mean(axis=0)
top10_prob = (positions <= TOP10).mean(axis=0)

summary = pd.DataFrame({
    "team": teams,
    "avg_wins": avg_wins,
    "avg_position": avg_pos,
    "p_top6": top6_prob,
    "p_top10": top10_prob
}).sort_values(["avg_position", "avg_wins"], ascending=[True, False])

# Add position columns (1..n_teams)
for pos in range(1, n_teams + 1):
    summary[f"p_pos_{pos}"] = summary["team"].map(
        {teams[i]: pos_probs[pos][i] for i in range(n_teams)}
    )

pd.set_option("display.max_columns", 200)
pd.set_option("display.width", 140)

print("\n=== Euroleague Monte Carlo (Elo) ===")
print(f"Sims: {N_SIMS} | Remaining games: {n_games} | Teams: {n_teams}")
print("\n--- Summary (sorted by expected position) ---")
print(summary.to_string(index=False, formatters={
    "avg_wins": "{:.2f}".format,
    "avg_position": "{:.2f}".format,
    "p_top6": "{:.3f}".format,
    "p_top10": "{:.3f}".format,
    **{f"p_pos_{pos}": "{:.3f}".format for pos in range(1, min(9, n_teams + 1))}
}))

# Save outputs
summary.to_csv("simulation_summary.csv", index=False)
# --- Pretty Excel export (.xlsx) ---
import openpyxl
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.styles import Font, Alignment
from openpyxl.worksheet.table import Table, TableStyleInfo

xlsx_path = "simulation_summary.xlsx"

# Create workbook
wb = openpyxl.Workbook()
ws = wb.active
ws.title = "Summary"

# Write dataframe
for r in dataframe_to_rows(summary, index=False, header=True):
    ws.append(r)

# Freeze header row
ws.freeze_panes = "A2"

# Header style
header_font = Font(bold=True)
for cell in ws[1]:
    cell.font = header_font
    cell.alignment = Alignment(horizontal="center", vertical="center")

# Set number formats (percent columns + avg columns)
# Find column indices by header name
headers = [c.value for c in ws[1]]
def col_idx(name: str) -> int:
    return headers.index(name) + 1

percent_cols = [h for h in headers if h.startswith("p_")]
for h in percent_cols:
    j = col_idx(h)
    for i in range(2, ws.max_row + 1):
        ws.cell(i, j).number_format = "0.0%"

for h in ["avg_wins", "avg_position"]:
    if h in headers:
        j = col_idx(h)
        for i in range(2, ws.max_row + 1):
            ws.cell(i, j).number_format = "0.00"

# Auto width
for j, h in enumerate(headers, start=1):
    max_len = len(str(h))
    for i in range(2, ws.max_row + 1):
        max_len = max(max_len, len(str(ws.cell(i, j).value)))
    ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width = min(max_len + 2, 28)

# Turn range into an Excel table (filter dropdowns etc.)
ref = f"A1:{openpyxl.utils.get_column_letter(ws.max_column)}{ws.max_row}"
table = Table(displayName="SimSummary", ref=ref)
style = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True, showColumnStripes=False)
table.tableStyleInfo = style
ws.add_table(table)

wb.save(xlsx_path)
print(f"Saved: {xlsx_path}")
print("\nSaved: simulation_summary.csv")