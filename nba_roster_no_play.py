"""
nba_roster_no_play.py
---------------------
Finds the NBA player(s) who spent the longest consecutive time on a single
team's roster without ever playing a minute for that team.

Approach
--------
1. For every (team, season) pair since 1996-97 (when per-second minute
   tracking began), fetch the full roster via CommonTeamRoster.
2. For each player on that roster, fetch their career regular-season stats
   via PlayerCareerStats.
3. If that player has no games recorded for that team in that season, they
   were on the roster but didn't play.
4. Find the longest consecutive-season streak of "on roster, no play" for
   any (player, team) pair.

Note: CommonTeamRoster for historical seasons returns all rostered players,
      including those who never appeared in a game. PlayerCareerStats only
      returns rows for seasons where the player actually played, so a missing
      (team_id, season) entry means 0 minutes.

Install deps:
    pip install nba_api pandas
"""

import time
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import CommonTeamRoster, PlayerCareerStats
from nba_api.stats.static import teams as nba_teams_static

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
FIRST_SEASON_YEAR = 1996   # 1996-97 season — first year with precise minute data
LAST_SEASON_YEAR  = 2023   # 2023-24 season
SLEEP_BETWEEN_CALLS = 0.7  # seconds — stay well below NBA API rate limit
CACHE_FILE = "player_stats_cache.json"
TOP_N = 20                 # how many results to print


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def season_str(year: int) -> str:
    """Convert start year to NBA season string, e.g. 1996 -> '1996-97'."""
    return f"{year}-{str(year + 1)[-2:]}"


def load_cache() -> dict:
    if Path(CACHE_FILE).exists():
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}


def save_cache(cache: dict):
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f)


def api_call_with_retry(fn, label: str, max_retries: int = 5):
    """
    Call fn(), retrying on any exception with exponential backoff.
    Returns the result or raises after max_retries failures.
    """
    for attempt in range(1, max_retries + 1):
        try:
            time.sleep(SLEEP_BETWEEN_CALLS)
            return fn()
        except Exception as exc:
            wait = 2 ** attempt  # 2, 4, 8, 16, 32 seconds
            if attempt == max_retries:
                print(f"\n    [warn] Giving up on {label} after {max_retries} attempts: {exc}",
                      file=sys.stderr)
                raise
            print(f"\n    [retry {attempt}/{max_retries}] {label} — waiting {wait}s: {exc}",
                  file=sys.stderr)
            time.sleep(wait)


def get_roster(team_id: int, season: str) -> pd.DataFrame:
    """
    Return DataFrame with columns [PLAYER_ID, PLAYER] for every player
    on the team's roster that season. Returns empty DataFrame on error.
    """
    try:
        result = api_call_with_retry(
            lambda: CommonTeamRoster(team_id=team_id, season=season),
            label=f"roster team={team_id} {season}"
        )
        df = result.get_data_frames()[0]
        if df.empty:
            return pd.DataFrame(columns=["PLAYER_ID", "PLAYER"])
        return df[["PLAYER_ID", "PLAYER"]].drop_duplicates()
    except Exception:
        return pd.DataFrame(columns=["PLAYER_ID", "PLAYER"])


def get_played_team_seasons(player_id: int, cache: dict) -> set:
    """
    Return a set of (team_id_str, season_str) tuples where the player
    actually appeared in at least one regular-season game.
    Results are cached to disk to avoid redundant API calls on reruns.
    Failed lookups are NOT cached so they will be retried on the next run.
    """
    key = str(player_id)
    if key in cache:
        return set(map(tuple, cache[key]))

    played = set()
    try:
        result = api_call_with_retry(
            lambda: PlayerCareerStats(player_id=player_id),
            label=f"stats player={player_id}"
        )
        df = result.get_data_frames()[0]
        for _, row in df.iterrows():
            if int(row.get("GP", 0)) > 0:
                played.add((str(int(row["TEAM_ID"])), str(row["SEASON_ID"])))
        # Only cache on success
        cache[key] = [list(item) for item in played]
    except Exception:
        pass  # not cached — will be retried next run

    return played


def seasons_are_consecutive(s1: str, s2: str) -> bool:
    """True if s2 immediately follows s1 (e.g. '2005-06' then '2006-07')."""
    return int(s2[:4]) == int(s1[:4]) + 1


def longest_consecutive_streak(season_list: list[str]) -> tuple[int, str, str]:
    """
    Given a sorted list of seasons, return (length, first_season, last_season)
    for the longest run of back-to-back seasons.
    """
    if not season_list:
        return 0, "", ""

    best_len, best_start, best_end = 1, season_list[0], season_list[0]
    cur_len, cur_start = 1, season_list[0]

    for i in range(1, len(season_list)):
        if seasons_are_consecutive(season_list[i - 1], season_list[i]):
            cur_len += 1
            if cur_len > best_len:
                best_len  = cur_len
                best_start = cur_start
                best_end   = season_list[i]
        else:
            cur_len   = 1
            cur_start = season_list[i]

    return best_len, best_start, best_end


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    all_teams  = nba_teams_static.get_teams()
    team_map   = {t["id"]: t["full_name"] for t in all_teams}
    seasons    = [season_str(y) for y in range(FIRST_SEASON_YEAR, LAST_SEASON_YEAR + 1)]
    cache      = load_cache()

    # no_play[player_id][team_id] = sorted list of seasons on roster, no play
    no_play: dict[int, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    player_names: dict[int, str] = {}

    total_combos = len(seasons) * len(all_teams)
    done = 0

    print(f"Scanning {len(seasons)} seasons × {len(all_teams)} teams "
          f"= {total_combos} roster fetches (+ player stat lookups).\n"
          f"Player stat results are cached in '{CACHE_FILE}' to speed up reruns.\n")

    for season in seasons:
        for team in all_teams:
            done += 1
            pct = done / total_combos * 100
            print(f"  [{pct:5.1f}%] {season} — {team['full_name']}", end="\r")

            roster_df = get_roster(team["id"], season)
            if roster_df.empty:
                continue

            for _, row in roster_df.iterrows():
                pid  = int(row["PLAYER_ID"])
                name = str(row["PLAYER"])
                player_names[pid] = name

                played_set = get_played_team_seasons(pid, cache)

                key = (str(team["id"]), season)
                if key not in played_set:
                    no_play[pid][team["id"]].append(season)

        # Persist cache after every season to survive interruptions
        save_cache(cache)

    print("\n\nBuilding results table…")

    records = []
    for pid, team_dict in no_play.items():
        for tid, s_list in team_dict.items():
            s_list.sort()
            streak_len, streak_start, streak_end = longest_consecutive_streak(s_list)
            records.append({
                "player":              player_names.get(pid, f"ID:{pid}"),
                "team":                team_map.get(tid, f"ID:{tid}"),
                "consecutive_seasons": streak_len,
                "from":                streak_start,
                "to":                  streak_end,
                "all_seasons":         ", ".join(s_list),
            })

    records.sort(key=lambda r: r["consecutive_seasons"], reverse=True)

    # ---------------------------------------------------------------------------
    # Print results
    # ---------------------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"  TOP {TOP_N}: Longest on a team roster without playing a minute")
    print(f"{'='*70}\n")

    for i, r in enumerate(records[:TOP_N], 1):
        print(f"{i:>2}. {r['player']} — {r['team']}")
        print(f"      {r['consecutive_seasons']} consecutive season(s) without playing")
        if r["from"] == r["to"]:
            print(f"      Season: {r['from']}")
        else:
            print(f"      From {r['from']} through {r['to']}")
        if "," in r["all_seasons"]:
            print(f"      All seasons on roster: {r['all_seasons']}")
        print()

    # Save full results to CSV
    out_csv = "nba_no_play_results.csv"
    pd.DataFrame(records).to_csv(out_csv, index=False)
    print(f"Full results saved to: {out_csv}")


if __name__ == "__main__":
    main()
