"""Sports bot (теннис + NBA) -> Polymarket. Один файл, без папок.
Запуск: python bot.py run   (также: scan | stats | once | train)
"""
import sys, os, re, json, time, math, sqlite3, logging, unicodedata
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass
import requests
import pandas as pd
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

log = logging.getLogger("bot")

# ======================= НАСТРОЙКИ (можно менять переменными Railway) =======================
DEFAULT_CFG = {
    "mode": "paper", "bankroll": 1000.0, "loop_seconds": 600, "hours_ahead": 24, "retrain_hours": 24,
    "sports": {
        "tennis": {"enabled": True, "share": 0.5, "tag_slug": "tennis", "default_surface": "Hard"},
        "nba": {"enabled": True, "share": 0.5, "tag_slug": "nba", "first_team_is_home": False},
    },
    "risk": {"min_edge": 0.05, "model_weight": 0.5, "kelly_fraction": 0.25, "max_bet_pct": 0.03,
             "max_exposure_pct": 0.30, "daily_stop_pct": 0.08, "min_price": 0.10, "max_price": 0.90,
             "min_liquidity": 1000, "min_stake": 1.0, "min_shares": 5, "max_bets_per_cycle": 5},
    "tennis_tours": ["atp", "wta"],
}


def _env(cfg, key, name, cast=float):
    v = os.getenv(name)
    if v not in (None, ""):
        cfg[key] = cast(v)


def load_cfg():
    import copy
    cfg = copy.deepcopy(DEFAULT_CFG)
    cfg["adjustments"] = json.loads(os.environ["ADJUSTMENTS_JSON"]) if os.getenv("ADJUSTMENTS_JSON") else {}
    cfg["mode"] = os.getenv("MODE", cfg["mode"]).lower()
    _env(cfg, "bankroll", "BANKROLL"); _env(cfg, "loop_seconds", "LOOP_SECONDS", int)
    _env(cfg, "hours_ahead", "HOURS_AHEAD", int); _env(cfg, "retrain_hours", "RETRAIN_HOURS", float)
    for key, name in [("min_edge", "MIN_EDGE"), ("model_weight", "MODEL_WEIGHT"), ("kelly_fraction", "KELLY_FRACTION"),
                      ("max_bet_pct", "MAX_BET_PCT"), ("max_exposure_pct", "MAX_EXPOSURE_PCT"), ("daily_stop_pct", "DAILY_STOP_PCT")]:
        _env(cfg["risk"], key, name)
    for sp in ("tennis", "nba"):
        _env(cfg["sports"][sp], "share", f"{sp.upper()}_SHARE")
        if os.getenv(f"{sp.upper()}_ENABLED"):
            cfg["sports"][sp]["enabled"] = os.environ[f"{sp.upper()}_ENABLED"].lower() in ("1", "true", "yes")
    if os.getenv("NBA_FIRST_TEAM_IS_HOME"):
        cfg["sports"]["nba"]["first_team_is_home"] = os.environ["NBA_FIRST_TEAM_IS_HOME"].lower() in ("1", "true", "yes")
    now = datetime.now()
    cfg["tennis_years"] = list(range(now.year - 3, now.year + 1))
    start = now.year if now.month >= 10 else now.year - 1
    cfg["nba_seasons"] = [f"{y}-{str(y + 1)[2:]}" for y in range(start - 3, start + 1)]
    cfg["data_dir"] = os.getenv("DATA_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(cfg["data_dir"], exist_ok=True)
    return cfg



# ======================= util.py =======================


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9 ]+", " ", s).strip()


class NameIndex:
    """Сопоставляет текст из рынка ('Alcaraz', 'Lakers') с ключом рейтинга."""

    def __init__(self, names):
        self.full = {norm(n): n for n in names}
        self.last = {}
        for n in names:
            toks = norm(n).split()
            if toks:
                self.last.setdefault(toks[-1], set()).add(n)

    def find(self, text: str):
        t = norm(text)
        if not t or "/" in (text or ""):
            return None
        if t in self.full:
            return self.full[t]
        toks = t.split()
        cands = self.last.get(toks[-1], set())
        if len(cands) > 1 and len(toks) > 1 and len(toks[0]) == 1:   # "C. Alcaraz"
            cands = {c for c in cands if norm(c).startswith(toks[0])}
        return next(iter(cands)) if len(cands) == 1 else None

# ======================= models.py =======================
"""Elo-модели. Теннис: общий + покрытие, динамический K. NBA: домашнее поле, MOV, регресс к среднему."""

TENNIS_SURFACES = ("Hard", "Clay", "Grass", "Carpet")


def _exp(diff):
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


class TennisModel:
    def __init__(self):
        self.p = {}        # name -> {"e":elo, "n":matches, "s":{surf:elo}, "sn":{surf:n}, "last":yyyymmdd}
        self.adj = {}

    def _get(self, name):
        return self.p.setdefault(name, {"e": 1500.0, "n": 0, "s": {}, "sn": {}, "last": 0})

    def _diff(self, a, b, surface):
        pa, pb = self._get(a), self._get(b)
        d = pa["e"] - pb["e"]
        if surface in TENNIS_SURFACES:
            d = 0.5 * d + 0.5 * (pa["s"].get(surface, 1500.0) - pb["s"].get(surface, 1500.0))
        return d + self.adj.get(a, 0) - self.adj.get(b, 0)

    def prob(self, a, b, surface="Hard", **_):
        return _exp(self._diff(a, b, surface))

    def update(self, winner, loser, surface=None, date=0):
        w, l = self._get(winner), self._get(loser)
        e = _exp(w["e"] - l["e"])
        kw, kl = 250 / (w["n"] + 5) ** 0.4, 250 / (l["n"] + 5) ** 0.4
        w["e"] += kw * (1 - e)
        l["e"] -= kl * (1 - e)
        w["n"] += 1; l["n"] += 1
        if surface in TENNIS_SURFACES:
            ws, ls = w["s"].get(surface, 1500.0), l["s"].get(surface, 1500.0)
            es = _exp(ws - ls)
            wn, ln = w["sn"].get(surface, 0), l["sn"].get(surface, 0)
            w["s"][surface] = ws + 250 / (wn + 5) ** 0.4 * (1 - es)
            l["s"][surface] = ls - 250 / (ln + 5) ** 0.4 * (1 - es)
            w["sn"][surface] = wn + 1; l["sn"][surface] = ln + 1
        w["last"] = l["last"] = max(w["last"], int(date or 0))

    def active_names(self, min_date):
        return [n for n, v in self.p.items() if v["last"] >= min_date]

    def save(self, path):
        json.dump(self.p, open(path, "w", encoding="utf-8"))

    @classmethod
    def load(cls, path):
        m = cls()
        if os.path.exists(path):
            m.p = json.load(open(path, encoding="utf-8"))
        return m


class NBAModel:
    HOME_ADV = 100.0
    K = 20.0

    def __init__(self):
        self.t = {}        # team -> elo
        self.season = None
        self.adj = {}

    def prob(self, a, b, a_home=False, **_):
        ea, eb = self.t.get(a, 1500.0), self.t.get(b, 1500.0)
        d = ea - eb + (self.HOME_ADV if a_home else -self.HOME_ADV)
        d += self.adj.get(a, 0) - self.adj.get(b, 0)
        return _exp(d)

    def new_season(self, season):
        if self.season is not None and season != self.season:
            for k in self.t:                     # регресс к среднему между сезонами
                self.t[k] = 0.75 * self.t[k] + 0.25 * 1505.0
        self.season = season

    def update(self, home, away, hs, as_):
        eh, ea = self.t.get(home, 1500.0), self.t.get(away, 1500.0)
        d = eh - ea + self.HOME_ADV
        exp_h = _exp(d)
        res = 1.0 if hs > as_ else 0.0
        mov = abs(hs - as_)
        win_d = d if res == 1 else -d
        mult = ((mov + 3) ** 0.8) / (7.5 + 0.006 * win_d)
        delta = self.K * mult * (res - exp_h)
        self.t[home] = eh + delta
        self.t[away] = ea - delta

    def save(self, path):
        json.dump({"t": self.t, "season": self.season}, open(path, "w", encoding="utf-8"))

    @classmethod
    def load(cls, path):
        m = cls()
        if os.path.exists(path):
            d = json.load(open(path, encoding="utf-8"))
            m.t, m.season = d["t"], d.get("season")
        return m

# ======================= data.py =======================
"""Загрузка исторических данных и обучение рейтингов."""

SACKMANN = "https://raw.githubusercontent.com/JeffSackmann/tennis_{tour}/master/{tour}_matches_{year}.csv"


TENNIS_SOURCES = [
    "https://raw.githubusercontent.com/JeffSackmann/tennis_{tour}/master/{tour}_matches_{year}.csv",
    "https://cdn.jsdelivr.net/gh/JeffSackmann/tennis_{tour}@master/{tour}_matches_{year}.csv",
    "https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive/resolve/main/{tour}/{tour}_matches_{year}.csv",
    "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main/{tour}/{tour}_matches_{year}.csv",
]


def download_tennis(cfg):
    d = os.path.join(cfg["data_dir"], "tennis")
    os.makedirs(d, exist_ok=True)
    got = 0
    for tour in cfg["tennis_tours"]:
        for y in cfg["tennis_years"]:
            path = os.path.join(d, f"{tour}_{y}.csv")
            for tpl in TENNIS_SOURCES:
                url = tpl.format(tour=tour, year=y)
                try:
                    r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
                except Exception as e:
                    log.info("tennis %s %s: %s -> ошибка %s", tour, y, url.split("/")[2], e)
                    continue
                if r.status_code == 200 and r.content[:10].startswith(b"tourney_id") and len(r.content) > 1000:
                    open(path, "wb").write(r.content)
                    log.info("tennis %s %s: ok (%s)", tour, y, url.split("/")[2])
                    got += 1
                    break
                log.info("tennis %s %s: %s -> %s", tour, y, url.split("/")[2], r.status_code)
    log.info("Теннис: загружено файлов %d", got)
    return got


def tennis_matches(cfg):
    d = os.path.join(cfg["data_dir"], "tennis")
    frames = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".csv"):
            frames.append(pd.read_csv(os.path.join(d, f), low_memory=False))
    if not frames:
        raise SystemExit("Нет данных тенниса. Запусти: python bot.py train")
    df = pd.concat(frames)
    df = df[~df["score"].astype(str).str.contains("W/O|DEF", na=False)]
    df = df.dropna(subset=["winner_name", "loser_name", "tourney_date"])
    df["tourney_date"] = df["tourney_date"].astype(int)
    return df.sort_values(["tourney_date", "match_num"], kind="stable")


def train_tennis(cfg):
    m = TennisModel()
    for r in tennis_matches(cfg).itertuples():
        m.update(r.winner_name, r.loser_name, getattr(r, "surface", None), r.tourney_date)
    return m


def download_nba(cfg):
    from nba_api.stats.endpoints import leaguegamelog
    d = os.path.join(cfg["data_dir"], "nba")
    os.makedirs(d, exist_ok=True)
    for s in cfg["nba_seasons"]:
        for st in ("Regular Season", "Playoffs"):
            try:
                df = leaguegamelog.LeagueGameLog(season=s, season_type_all_star=st, timeout=60).get_data_frames()[0]
                df.to_csv(os.path.join(d, f"{s}_{st.replace(' ', '_')}.csv"), index=False)
                print("ok", s, st, len(df))
            except Exception as e:
                print("skip", s, st, e)
            time.sleep(1.5)


def nba_games(cfg):
    d = os.path.join(cfg["data_dir"], "nba")
    frames = [pd.read_csv(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".csv")] if os.path.isdir(d) else []
    if not frames:
        raise SystemExit("Нет данных NBA. Запусти: python bot.py train")
    df = pd.concat(frames)
    games = []
    for gid, g in df.groupby("GAME_ID"):
        if len(g) != 2:
            continue
        home = g[g["MATCHUP"].str.contains("vs.", regex=False)]
        away = g[g["MATCHUP"].str.contains("@", regex=False)]
        if len(home) != 1 or len(away) != 1:
            continue
        h, a = home.iloc[0], away.iloc[0]
        games.append((str(h["GAME_DATE"]), str(h["SEASON_ID"]), h["TEAM_NAME"], a["TEAM_NAME"], h["PTS"], a["PTS"]))
    games.sort()
    return games


def train_nba(cfg):
    m = NBAModel()
    for date, season, home, away, hs, as_ in nba_games(cfg):
        m.new_season(season)
        m.update(home, away, hs, as_)
    return m


def paths(cfg):
    return os.path.join(cfg["data_dir"], "tennis_model.json"), os.path.join(cfg["data_dir"], "nba_model.json")

# ======================= markets.py =======================
"""Polymarket: Gamma API (список рынков) и CLOB API (стакан)."""

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"


@dataclass
class Market:
    id: str
    sport: str
    event_title: str
    question: str
    outcomes: list
    prices: list
    token_ids: list
    start: datetime | None
    liquidity: float


def _j(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:
            return []
    return x or []


def _dt(s):
    if not s:
        return None
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00").replace(" ", "T"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.astimezone(timezone.utc)
    except Exception:
        return None


def fetch_markets(tag_slug, sport, limit=200):
    r = requests.get(f"{GAMMA}/events", params={"tag_slug": tag_slug, "active": "true", "closed": "false", "limit": limit}, timeout=30)
    r.raise_for_status()
    out = []
    for ev in r.json():
        for m in ev.get("markets", []):
            if m.get("closed") or not m.get("active", True):
                continue
            mt = m.get("sportsMarketType")
            if mt and mt != "moneyline":
                continue
            outcomes, prices, tokens = _j(m.get("outcomes")), _j(m.get("outcomePrices")), _j(m.get("clobTokenIds"))
            if len(outcomes) != 2 or len(prices) != 2 or len(tokens) != 2:
                continue
            if {o.lower() for o in outcomes} & {"yes", "no", "over", "under"}:
                continue
            q = m.get("question", "")
            if any(k in q.lower() for k in ("spread", "handicap", "o/u", "total", "set ", "games")):
                continue
            out.append(Market(
                id=str(m["id"]), sport=sport, event_title=ev.get("title", ""), question=q,
                outcomes=outcomes, prices=[float(p) for p in prices], token_ids=tokens,
                start=_dt(m.get("gameStartTime") or ev.get("startTime") or m.get("endDate")),
                liquidity=float(m.get("liquidityNum") or m.get("liquidity") or 0),
            ))
    return out


def best_ask(token_id):
    """(лучшая цена покупки, объём на ней в шерах) или (None, 0)."""
    r = requests.get(f"{CLOB}/book", params={"token_id": token_id}, timeout=20)
    r.raise_for_status()
    asks = r.json().get("asks", [])
    if not asks:
        return None, 0.0
    a = min(asks, key=lambda x: float(x["price"]))
    return float(a["price"]), float(a["size"])


def get_market_result(market_id):
    """Индекс победившего исхода, 'void' или None (ещё не решён)."""
    r = requests.get(f"{GAMMA}/markets/{market_id}", timeout=20)
    r.raise_for_status()
    m = r.json()
    prices = [float(p) for p in _j(m.get("outcomePrices"))]
    if not m.get("closed") or len(prices) != 2:
        return None
    if max(prices) >= 0.99:
        return prices.index(max(prices))
    if all(abs(p - 0.5) < 0.02 for p in prices):
        return "void"
    return None

# ======================= strategy.py =======================
"""Edge + дробный Келли + лимиты банка."""


def adjusted_prob(p_model, price, model_weight):
    """Смешиваем модель с рынком: рынок эффективен, модели не доверяем на 100%."""
    return model_weight * p_model + (1 - model_weight) * price


def edge(p_model, price, rk):
    return adjusted_prob(p_model, price, rk["model_weight"]) - price


def kelly_stake(p_model, price, rk, free_budget_sport, free_exposure, total_bankroll):
    """Размер ставки в $ (0 если ставить не надо)."""
    if not (rk["min_price"] <= price <= rk["max_price"]):
        return 0.0
    e = edge(p_model, price, rk)
    if e < rk["min_edge"]:
        return 0.0
    f = e / (1 - price)                  # Келли для бинарного контракта
    stake = f * rk["kelly_fraction"] * total_bankroll
    stake = min(stake, rk["max_bet_pct"] * total_bankroll, free_budget_sport, free_exposure)
    stake = round(stake, 2)
    if stake < rk["min_stake"] or stake / price < rk["min_shares"]:
        return 0.0
    return stake

# ======================= db.py =======================

SCHEMA = """
CREATE TABLE IF NOT EXISTS bets(
 id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, settled_ts TEXT, market_id TEXT, sport TEXT,
 question TEXT, outcome_idx INTEGER, outcome TEXT, token_id TEXT, price REAL, stake REAL,
 shares REAL, p_model REAL, edge REAL, mode TEXT, status TEXT DEFAULT 'open', pnl REAL DEFAULT 0);
"""


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class DB:
    def __init__(self, path):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        self.c = sqlite3.connect(path)
        self.c.row_factory = sqlite3.Row
        self.c.executescript(SCHEMA)

    def has_bet(self, market_id):
        return self.c.execute("SELECT 1 FROM bets WHERE market_id=?", (market_id,)).fetchone() is not None

    def add_bet(self, **k):
        k["ts"] = now()
        cols = ",".join(k)
        self.c.execute(f"INSERT INTO bets({cols}) VALUES({','.join('?' * len(k))})", tuple(k.values()))
        self.c.commit()

    def open_bets(self):
        return self.c.execute("SELECT * FROM bets WHERE status='open'").fetchall()

    def open_stake(self, sport=None):
        q, a = "SELECT COALESCE(SUM(stake),0) FROM bets WHERE status='open'", ()
        if sport:
            q += " AND sport=?"; a = (sport,)
        return self.c.execute(q, a).fetchone()[0]

    def realized(self):
        return self.c.execute("SELECT COALESCE(SUM(pnl),0) FROM bets WHERE status!='open'").fetchone()[0]

    def realized_today(self):
        return self.c.execute("SELECT COALESCE(SUM(pnl),0) FROM bets WHERE status!='open' AND date(settled_ts)=date('now')").fetchone()[0]

    def settle(self, bet_id, status, pnl):
        self.c.execute("UPDATE bets SET status=?, pnl=?, settled_ts=? WHERE id=?", (status, pnl, now(), bet_id))
        self.c.commit()

    def summary(self):
        return self.c.execute("""SELECT sport, COUNT(*) n, SUM(status='won') w, SUM(status='lost') l,
            COALESCE(SUM(stake),0) staked, COALESCE(SUM(pnl),0) pnl FROM bets GROUP BY sport""").fetchall()

# ======================= executor.py =======================


class PaperExecutor:
    mode = "paper"

    def buy(self, token_id, price, shares):
        return {"success": True, "paper": True}


class LiveExecutor:
    mode = "live"

    def __init__(self):
        if os.environ.get("CONFIRM_LIVE") != "YES":
            raise SystemExit("Live-режим выключен. Поставь CONFIRM_LIVE=YES в .env, если уверен.")
        from py_clob_client.client import ClobClient
        key = os.environ.get("POLYMARKET_PRIVATE_KEY")
        if not key:
            raise SystemExit("Нет POLYMARKET_PRIVATE_KEY в .env")
        self.client = ClobClient("https://clob.polymarket.com", key=key, chain_id=137,
                                 signature_type=int(os.environ.get("POLYMARKET_SIGNATURE_TYPE", "1")),
                                 funder=os.environ.get("POLYMARKET_FUNDER") or None)
        self.client.set_api_creds(self.client.create_or_derive_api_creds())

    def buy(self, token_id, price, shares):
        from py_clob_client.clob_types import OrderArgs, OrderType
        from py_clob_client.order_builder.constants import BUY
        tick = float(self.client.get_tick_size(token_id))
        price = round(math.ceil(price / tick - 1e-9) * tick, 4)
        args = OrderArgs(token_id=token_id, price=price, size=round(shares, 2), side=BUY)
        resp = self.client.post_order(self.client.create_order(args), OrderType.FOK)
        ok = bool(resp.get("success")) and resp.get("status") in ("matched", "MATCHED", None)
        return {"success": ok, "raw": resp}

# ======================= notify.py =======================



def send(text):
    """Сообщение в Telegram (если заданы TELEGRAM_BOT_TOKEN и TELEGRAM_CHAT_ID)."""
    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json={"chat_id": chat, "text": text}, timeout=15)
    except Exception as e:
        log.warning("telegram: %s", e)

class notify:
    send = staticmethod(send)


# ======================= main.py =======================



SURFACE_HINTS = {"roland garros": "Clay", "french open": "Clay", "wimbledon": "Grass", "monte carlo": "Clay",
                 "madrid": "Clay", "rome": "Clay", "italian open": "Clay", "barcelona": "Clay", "halle": "Grass",
                 "queen": "Grass", "hamburg": "Clay", "us open": "Hard", "australian open": "Hard"}


def load_models(cfg):
    tp, np_ = paths(cfg)
    t, n = TennisModel.load(tp), NBAModel.load(np_)
    t.adj, n.adj = cfg["adjustments"].get("tennis") or {}, cfg["adjustments"].get("nba") or {}
    min_date = int((datetime.now() - timedelta(days=730)).strftime("%Y%m%d"))
    idx = {"tennis": NameIndex(t.active_names(min_date)), "nba": NameIndex(list(n.t))}
    return {"tennis": t, "nba": n}, idx


def surface_for(market, cfg):
    text = (market.event_title + " " + market.question).lower()
    for k, v in SURFACE_HINTS.items():
        if k in text:
            return v
    return cfg["sports"]["tennis"]["default_surface"]


def evaluate(m, models, idx, cfg):
    """Возвращает кандидата (dict) или None. Модель считает вероятность исхода 0."""
    sport = m.sport
    e0, e1 = idx[sport].find(m.outcomes[0]), idx[sport].find(m.outcomes[1])
    if not e0 or not e1 or e0 == e1:
        return None
    if sport == "tennis":
        p0 = models["tennis"].prob(e0, e1, surface=surface_for(m, cfg))
    else:
        first_home = cfg["sports"]["nba"]["first_team_is_home"]
        p0 = models["nba"].prob(e0, e1, a_home=first_home)
    return {"m": m, "ents": (e0, e1), "p": (p0, 1 - p0)}


def settle(db, cfg):
    for b in db.open_bets():
        try:
            res = get_market_result(b["market_id"])
        except Exception as e:
            log.warning("settle %s: %s", b["market_id"], e)
            continue
        if res is None:
            continue
        if res == "void":
            db.settle(b["id"], "void", 0.0)
        elif res == b["outcome_idx"]:
            db.settle(b["id"], "won", round(b["shares"] - b["stake"], 2))
        else:
            db.settle(b["id"], "lost", -b["stake"])
        log.info("Рассчитана ставка #%s: %s", b["id"], res)
        row = db.c.execute("SELECT status, pnl FROM bets WHERE id=?", (b["id"],)).fetchone()
        notify.send(f"Итог: {b['outcome']} ({b['question']}) -> {row['status']} {row['pnl']:+.2f}$")


def cycle(cfg, models, idx, db, execu):
    rk = cfg["risk"]
    settle(db, cfg)
    total = cfg["bankroll"] + db.realized()
    if db.realized_today() <= -rk["daily_stop_pct"] * total:
        log.warning("Дневной стоп-лосс сработал, ставок сегодня больше нет.")
        notify.send("Дневной стоп-лосс сработал, ставок сегодня больше нет.")
        return
    now = datetime.now(timezone.utc)
    horizon = now + timedelta(hours=cfg["hours_ahead"])
    cands = []
    for sport, sc in cfg["sports"].items():
        if not sc["enabled"]:
            continue
        try:
            markets = fetch_markets(sc["tag_slug"], sport)
        except Exception as e:
            log.warning("fetch %s: %s", sport, e)
            continue
        for m in markets:
            if db.has_bet(m.id) or m.liquidity < rk["min_liquidity"]:
                continue
            if not m.start or not (now < m.start <= horizon):
                continue
            c = evaluate(m, models, idx, cfg)
            if c:
                cands.append(c)
    # лучший вариант по каждому рынку и сортировка по преимуществу
    scored = []
    for c in cands:
        m = c["m"]
        i = max((0, 1), key=lambda k: edge(c["p"][k], m.prices[k], rk))
        scored.append((edge(c["p"][i], m.prices[i], rk), i, c))
    scored.sort(key=lambda x: -x[0])

    placed = 0
    for ed, i, c in scored:
        if placed >= rk["max_bets_per_cycle"] or ed < rk["min_edge"]:
            break
        m = c["m"]
        total = cfg["bankroll"] + db.realized()
        share = cfg["sports"][m.sport]["share"]
        free_sport = total * share - db.open_stake(m.sport)
        free_expo = total * rk["max_exposure_pct"] - db.open_stake()
        if free_sport <= 0 or free_expo <= 0:
            continue
        try:
            ask, size = best_ask(m.token_ids[i])
        except Exception as e:
            log.warning("book %s: %s", m.id, e)
            continue
        if ask is None:
            continue
        stake = kelly_stake(c["p"][i], ask, rk, free_sport, free_expo, total)
        if stake <= 0:
            continue
        shares = stake / ask
        if size < shares:                      # не хватает глубины на лучшей цене
            shares = size
            stake = round(shares * ask, 2)
            if stake < rk["min_stake"] or shares < rk["min_shares"]:
                continue
        resp = execu.buy(m.token_ids[i], ask, shares)
        if not resp.get("success"):
            log.warning("Ордер не прошёл: %s", resp)
            continue
        db.add_bet(market_id=m.id, sport=m.sport, question=m.question, outcome_idx=i, outcome=m.outcomes[i],
                   token_id=m.token_ids[i], price=ask, stake=stake, shares=shares, p_model=c["p"][i],
                   edge=edge(c["p"][i], ask, rk), mode=execu.mode)
        placed += 1
        log.info("[%s] СТАВКА %s | %s @ %.3f | $%.2f | модель %.1f%% | edge %.1f п.п.",
                 execu.mode, m.sport, m.outcomes[i], ask, stake, 100 * c["p"][i], 100 * edge(c["p"][i], ask, rk))
        notify.send(f"[{execu.mode}] Ставка {m.sport}: {m.outcomes[i]} ({m.question}) @ {ask:.2f}, ${stake:.2f}, "
                    f"модель {100 * c['p'][i]:.0f}%, edge {100 * edge(c['p'][i], ask, rk):.1f} п.п.")
    log.info("Цикл завершён: кандидатов %d, поставлено %d, банк $%.2f", len(scored), placed, total)
    STATE["last_cycle"] = datetime.now().strftime("%d.%m %H:%M") + f" (кандидатов {len(scored)}, ставок {placed})"


def refresh(cfg):
    """Скачать свежие данные и переобучить рейтинги. Теннис и NBA независимы: сбой одного не ломает другое."""
    tp, np_ = paths(cfg)
    ok = False
    try:
        download_tennis(cfg); train_tennis(cfg).save(tp); ok = True
        log.info("Рейтинги тенниса обновлены")
    except (Exception, SystemExit) as e:
        log.warning("Теннис: обновление не удалось: %s", e)
        notify.send(f"Теннис: не удалось обновить рейтинги: {e}")
    try:
        download_nba(cfg); train_nba(cfg).save(np_); ok = True
        log.info("Рейтинги NBA обновлены")
    except (Exception, SystemExit) as e:
        log.warning("NBA: обновление не удалось: %s", e)
        notify.send(f"NBA: не удалось обновить рейтинги: {e}")
    return ok


def cmd_scan(cfg):
    models, idx = load_models(cfg)
    for sport, sc in cfg["sports"].items():
        if not sc["enabled"]:
            continue
        ms = fetch_markets(sc["tag_slug"], sport)
        print(f"\n=== {sport}: найдено рынков 1v1: {len(ms)} ===")
        for m in ms[:40]:
            c = evaluate(m, models, idx, cfg)
            tag = f"{c['ents'][0]} {c['p'][0]:.2f} / {c['ents'][1]} {c['p'][1]:.2f}" if c else "НЕ СОПОСТАВЛЕНО"
            print(f"{m.start} | {m.outcomes} цены {m.prices} | {tag}")


def cmd_stats(cfg):
    db = DB(os.path.join(cfg["data_dir"], "bets.db"))
    for r in db.summary():
        print(dict(r))
    print("Банк:", round(cfg["bankroll"] + db.realized(), 2), "| открыто на $", round(db.open_stake(), 2))



# ======================= dashboard =======================
import threading, base64, html as _html
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG_BUF = deque(maxlen=80)
STATE = {"last_cycle": "ещё не было", "mode": "paper"}


class _BufHandler(logging.Handler):
    def emit(self, record):
        try:
            LOG_BUF.append(self.format(record))
        except Exception:
            pass


def _render(cfg):
    db = DB(os.path.join(cfg["data_dir"], "bets.db"))
    e = _html.escape
    total = cfg["bankroll"] + db.realized()
    rows = lambda q: db.c.execute(q).fetchall()
    open_b = rows("SELECT * FROM bets WHERE status='open' ORDER BY id DESC")
    last_b = rows("SELECT * FROM bets WHERE status!='open' ORDER BY settled_ts DESC LIMIT 30")
    summ = db.summary()
    pnl = db.realized()
    tr = lambda b: ("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%.2f</td><td>$%.2f</td><td>%.0f%%</td><td>%s</td></tr>" % (
        e(str(b["ts"])[5:16]), e(b["sport"]), e(b["question"][:60]), e(b["outcome"]), b["price"], b["stake"],
        100 * b["p_model"], (e(b["status"]) + (" %+.2f$" % b["pnl"] if b["status"] != "open" else ""))))
    head = "<tr><th>Время</th><th>Спорт</th><th>Рынок</th><th>Ставка на</th><th>Цена</th><th>Сумма</th><th>Модель</th><th>Статус</th></tr>"
    sm = "".join("<tr><td>%s</td><td>%d</td><td>%d</td><td>%d</td><td>$%.2f</td><td>%+.2f$</td></tr>" % (
        e(r["sport"]), r["n"], r["w"] or 0, r["l"] or 0, r["staked"], r["pnl"]) for r in summ)
    color = "#1a9850" if pnl >= 0 else "#d73027"
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30"><title>Sports Bot</title><style>
:root{{--bg:#fff;--fg:#1c1c1e;--card:#f2f2f7;--line:#d0d0d5}}
@media(prefers-color-scheme:dark){{:root{{--bg:#111;--fg:#eee;--card:#1c1c1e;--line:#333}}}}
body{{font-family:-apple-system,system-ui,sans-serif;background:var(--bg);color:var(--fg);margin:0;padding:14px;max-width:900px;margin:auto}}
.card{{background:var(--card);border-radius:12px;padding:12px;margin:10px 0}} .big{{font-size:28px;font-weight:700}}
.wrap{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{padding:5px 7px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}
pre{{font-size:11px;white-space:pre-wrap;margin:0}}</style></head><body>
<h2>Sports Bot <small>({e(STATE['mode'])})</small></h2>
<div class="card"><div class="big">${total:,.2f}</div>
Стартовый банк ${cfg['bankroll']:,.2f} · результат <b style="color:{color}">{pnl:+.2f}$</b> · в открытых ставках ${db.open_stake():.2f}<br>
Сегодня: {db.realized_today():+.2f}$ · Последний цикл: {e(STATE['last_cycle'])}</div>
<div class="card"><b>По видам спорта</b><div class="wrap"><table><tr><th>Спорт</th><th>Ставок</th><th>Win</th><th>Loss</th><th>Поставлено</th><th>PnL</th></tr>{sm or '<tr><td colspan=6>пока нет</td></tr>'}</table></div></div>
<div class="card"><b>Открытые ставки ({len(open_b)})</b><div class="wrap"><table>{head}{''.join(map(tr, open_b)) or '<tr><td colspan=8>нет</td></tr>'}</table></div></div>
<div class="card"><b>Последние закрытые</b><div class="wrap"><table>{head}{''.join(map(tr, last_b)) or '<tr><td colspan=8>нет</td></tr>'}</table></div></div>
<div class="card"><b>Лог</b><pre>{e(chr(10).join(list(LOG_BUF)[-40:][::-1]))}</pre></div></body></html>"""


def start_dashboard(cfg):
    pwd = os.getenv("DASH_PASSWORD", "")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if pwd:
                try:
                    given = base64.b64decode(self.headers.get("Authorization", "Basic ")[6:]).decode().split(":", 1)[1]
                except Exception:
                    given = None
                if given != pwd:
                    self.send_response(401)
                    self.send_header("WWW-Authenticate", 'Basic realm="bot"')
                    self.end_headers()
                    return
            try:
                body = _render(cfg).encode("utf-8")
                self.send_response(200)
            except Exception as ex:
                body = ("Ошибка: %s" % ex).encode("utf-8")
                self.send_response(500)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

    port = int(os.getenv("PORT", "8080"))
    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log.info("Дашборд запущен на порту %d", port)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    _h = _BufHandler(); _h.setFormatter(logging.Formatter("%(asctime)s %(message)s")); logging.getLogger().addHandler(_h)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    cfg = load_cfg()
    if cmd == "download":
        download_tennis(cfg); download_nba(cfg)
    elif cmd == "train":
        tp, np_ = paths(cfg)
        train_tennis(cfg).save(tp); train_nba(cfg).save(np_)
        print("Рейтинги сохранены в data/")
    elif cmd == "scan":
        cmd_scan(cfg)
    elif cmd == "stats":
        cmd_stats(cfg)
    elif cmd in ("once", "run"):
        tp, np_ = paths(cfg)
        if not (os.path.exists(tp) or os.path.exists(np_)):
            log.info("Рейтингов нет, первая загрузка данных (несколько минут)...")
            while not refresh(cfg):
                log.warning("Не удалось построить ни один рейтинг, повтор через 10 минут")
                time.sleep(600)
        models, idx = load_models(cfg)
        last_refresh = time.time()
        db = DB(os.path.join(cfg["data_dir"], "bets.db"))
        execu = LiveExecutor() if cfg["mode"] == "live" else PaperExecutor()
        log.info("Старт в режиме %s", execu.mode)
        STATE["mode"] = execu.mode
        if cmd == "run":
            start_dashboard(cfg)
        notify.send(f"Бот запущен, режим: {execu.mode}, банк ${cfg['bankroll'] + db.realized():.2f}")
        while True:
            try:
                if time.time() - last_refresh > cfg["retrain_hours"] * 3600:
                    if refresh(cfg):
                        models, idx = load_models(cfg)
                    last_refresh = time.time()
                cycle(cfg, models, idx, db, execu)
            except Exception:
                log.exception("Ошибка цикла")
            if cmd == "once":
                break
            time.sleep(cfg["loop_seconds"])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()