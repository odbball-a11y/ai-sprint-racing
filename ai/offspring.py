"""Offspring record: how a racer's line has raced, generation by generation
(user: "stats of offspring, where they did best, what track, best average
finish the measure, maybe lap times; by generation so kids, grandkids are
different generations").

The line is found through racer.json "parents" (a bred foal's sire and dam;
copies made by Race Academy or retraining have no parents of their own).  Its
races come from the championship archive (stable/seasons/season_NNN.json and
the season under way): every race's place, best lap and track, per entrant.

Generation 0 is the racer itself (for comparison), 1 its children, 2 its
grandchildren, ...  A descendant reached by two routes counts once, in its
nearest generation.  The measure is the average finishing place (1 = always
won); a race not finished counts at its place.  Fields grew from 4 cars to 6
over the seasons, so the average field size is kept beside it ("2.4 of 4.0").
"""
from __future__ import annotations

from pathlib import Path

from . import championship, stable

GENERATION_NAMES = {0: "ITSELF", 1: "CHILDREN", 2: "GRANDCHILDREN", 3: "GREAT-GRANDCHILDREN"}


def generation_name(n: int) -> str:
    return GENERATION_NAMES.get(n, f"{'GREAT-' * (n - 2)}GRANDCHILDREN")


def _parents(root) -> dict[str, list[str]]:
    """Racer id -> its two parents' ids (bred racers only)."""
    out = {}
    for d in stable.list_racers(root, include_dead=True):
        p = stable.load(d).get("parents") or []
        if len(p) == 2:
            out[d.name] = list(p)
    return out


def generations(root, racer_id: str) -> dict[int, list[str]]:
    """{1: children's ids, 2: grandchildren's, ...}: each descendant once, nearest first."""
    parents = _parents(root)
    children: dict[str, list[str]] = {}
    for child, pair in parents.items():
        for p in pair:
            children.setdefault(p, []).append(child)
    seen, out, level, n = {racer_id}, {}, [racer_id], 0
    while level:
        n += 1
        nxt = []
        for rid in level:
            for c in sorted(children.get(rid, [])):
                if c not in seen:
                    seen.add(c)
                    nxt.append(c)
        if nxt:
            out[n] = nxt
        level = nxt
    return out


def has_offspring(root, racer_id: str) -> bool:
    return any(racer_id in pair for pair in _parents(root).values())


def race_rows(root) -> dict[str, list[dict]]:
    """Racer id -> its championship races [{"track", "place", "field", "finished", "best_lap"}]."""
    seasons = championship.past_seasons(root)
    now = championship.active(root)
    if now and not now.get("done"):                 # the season under way: its races so far
        seasons = seasons + [now]
    out: dict[str, list[dict]] = {}
    for season in seasons:
        entrants = season.get("entrants") or []
        for race in season.get("races") or []:
            results = race.get("results") or []
            for res in results:
                i = res.get("entrant")
                if not isinstance(i, int) or i >= len(entrants) or entrants[i].get("kind") != "racer":
                    continue
                out.setdefault(entrants[i]["id"], []).append({
                    "track": race.get("track"), "place": res.get("place"), "field": len(results),
                    "finished": bool(res.get("finished")), "best_lap": res.get("best_lap")})
    return out


def _summary(rows: list[dict]) -> dict:
    places = [r["place"] for r in rows if isinstance(r["place"], (int, float))]
    fields = [r["field"] for r in rows if r.get("field")]
    laps = [r["best_lap"] for r in rows if r.get("best_lap")]
    return {"races": len(rows), "wins": sum(1 for r in rows if r["place"] == 1 and r["finished"]),
            "podiums": sum(1 for r in rows if r["finished"] and isinstance(r["place"], int) and r["place"] <= 3),
            "avg_place": sum(places) / len(places) if places else None,
            "avg_field": sum(fields) / len(fields) if fields else None,
            "best_lap": min(laps) if laps else None}


def record(root, racer_id: str) -> dict:
    """The line's record: {"name", "generations": [{"n", "name", "racers": [...], "races", "wins",
    "podiums", "avg_place", "tracks": {track: {..., "best_by"}}, "best_track"}]}.  Generation 0 is
    the racer itself; a generation's best track is its lowest average finish (at least 2 races)."""
    root = Path(root)
    rows = race_rows(root)
    names = {d.name: stable.load(d)["name"] for d in stable.list_racers(root, include_dead=True)}
    gens = {0: [racer_id], **generations(root, racer_id)}
    out = []
    for n, ids in gens.items():
        members, all_rows, tracks = [], [], {}
        for rid in ids:
            mine = rows.get(rid, [])
            all_rows += [dict(r, who=rid) for r in mine]
            s = _summary(mine)
            by_track = {}
            for r in mine:
                by_track.setdefault(r["track"], []).append(r)
            best = min(((t, _summary(rs)["avg_place"]) for t, rs in by_track.items() if len(rs) >= 2),
                       key=lambda x: x[1], default=(None, None))[0]
            members.append({"id": rid, "name": names.get(rid, rid), **s, "best_track": best})
        for r in all_rows:
            tracks.setdefault(r["track"], []).append(r)
        track_stats = {}
        for t, rs in tracks.items():
            s = _summary(rs)
            fastest = min((r for r in rs if r.get("best_lap")), key=lambda r: r["best_lap"], default=None)
            s["best_by"] = names.get(fastest["who"], fastest["who"]) if fastest else None
            s["racers"] = len({r["who"] for r in rs})
            track_stats[t] = s
        best_track = min(((t, s["avg_place"]) for t, s in track_stats.items()
                          if s["races"] >= 2 and s["avg_place"] is not None), key=lambda x: x[1],
                         default=(None, None))[0]
        members.sort(key=lambda m: (m["avg_place"] is None, m["avg_place"] or 0))
        out.append({"n": n, "name": generation_name(n), "racers": members, **_summary(all_rows),
                    "raced": sum(1 for m in members if m["races"]), "tracks": track_stats, "best_track": best_track})
    return {"id": racer_id, "name": names.get(racer_id, racer_id), "generations": out}
