"""
Kaggriculture agent — town-demand driven.

Strategy
--------
Merit (final bank) is profit per tile-day: a tile is the scarce resource, not
actions. Labour is nearly free (hire cost is fib(n), so eight hands cost $54/day
and buy 192 extra actions), so the binding constraints are tiles, the shed's
100-item cap, and the market price curve.

What earns a tile is decided every day by the town, not hardcoded, because the
town is the only thing that pulls product *out* of the market and so the only
thing that makes a price recover. `plan_allocation` reads
`obs["town"]["unlocked_shops"]`, converts it into units/day of real demand per
product (`town_demand_per_day`, validated exact against the environment), and
prices every crop and animal against the market it projects at harvest time.
Since shops are drawn with replacement, a season with three yarn stores wants
sheep and a season with two pet cafes wants carrots — the same code reaches both.

Two structural facts drive most of the money:

  1. FERTILIZER. `_daily_refresh_animals` sets `fertilizer_available = True` on
     every *surviving* animal every day, fed or not, and one action converts that
     into a ~$100 unit on the most glut-resistant curve in the game. Critically,
     no shop and not the town centre consumes fertilizer, so its price only ever
     falls — it is always sold immediately, never held. Animals also produce
     their base yield whether or not they were fed, so feeding every *other* day
     is enough: it only has to beat the `consecutive_unfed >= 2` escape rule.
  2. The price cliffs. Premium goods (melon, strawberry, milk, wool) have
     `above_target > 1`, so a modest glut drives them to the $1 floor, while
     staples absorb the same volume almost unmoved. Crop tile counts are
     therefore chosen by marginal value — keep adding tiles only while the next
     one still beats an animal on the same square — which is what stops the
     agent from collapsing its own price.

An unplaced animal is the most expensive mistake available: $300 of dead stock
that also occupies a shed slot and so destroys incoming produce. Purchases are
capped to placement throughput for exactly that reason.

Structure
---------
Each turn: re-plan (cached per day), scan the board once into a priority-ordered
task list, reserve carriers for the tasks that need an item in hand (FEED needs
wheat, PLACE needs an animal), then greedily assign each unit to the nearest task
it can perform. Market orders are built separately under the 10-per-turn cap.

`actTimeout` is 1 second; worst observed turn is ~3ms.
"""

import math

# --- Mirrored from kaggle_environments/envs/kaggriculture/kaggriculture.py ---
# Inlined rather than imported so the agent runs even if the competition image
# ships a different version of the package.

CROPS = {
    "WHEAT":      {"seed": 10, "first_yield_day": 2, "max_yield_day": 4, "interval": 0, "max_yield": 6, "ongoing": False},
    "CARROT":     {"seed": 20, "first_yield_day": 2, "max_yield_day": 3, "interval": 0, "max_yield": 4, "ongoing": False},
    "TOMATO":     {"seed": 50, "first_yield_day": 8, "max_yield_day": 8, "interval": 1, "max_yield": 4, "ongoing": True},
    "STRAWBERRY": {"seed": 100, "first_yield_day": 10, "max_yield_day": 10, "interval": 2, "max_yield": 4, "ongoing": True},
    "MELON":      {"seed": 80, "first_yield_day": 10, "max_yield_day": 12, "interval": 0, "max_yield": 6, "ongoing": False},
}

ANIMALS = {
    "GOOSE": {"cost": 300, "structure": "COOP",    "first_yield_day": 4, "interval": 1, "max_held": 4, "product": "EGG"},
    "COW":   {"cost": 400, "structure": "PASTURE", "first_yield_day": 8, "interval": 2, "max_held": 6, "product": "MILK"},
    "SHEEP": {"cost": 500, "structure": "PASTURE", "first_yield_day": 6, "interval": 3, "max_held": 6, "product": "WOOL"},
}

PRODUCTS = ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON", "EGG", "MILK", "WOOL", "FERTILIZER"]

MARKET_I0 = 10000
PRICE_FLOOR = 1

MARKET_PARAMS = {
    "WHEAT":      {"base":  25, "I0": MARKET_I0, "T": 400, "below_func": "sqrt",   "below_target": 0.80, "above_func": "log",    "above_target": 0.20},
    "CARROT":     {"base":  35, "I0": MARKET_I0, "T": 450, "below_func": "log",    "below_target": 0.20, "above_func": "sqrt",   "above_target": 0.70},
    "TOMATO":     {"base":  60, "I0": MARKET_I0, "T": 200, "below_func": "linear", "below_target": 0.40, "above_func": "sqrt",   "above_target": 0.60},
    "STRAWBERRY": {"base": 120, "I0": MARKET_I0, "T": 100, "below_func": "sqrt",   "below_target": 0.70, "above_func": "linear", "above_target": 1.60},
    "MELON":      {"base": 250, "I0": MARKET_I0, "T": 300, "below_func": "log",    "below_target": 0.20, "above_func": "sq",     "above_target": 3.60},
    "EGG":        {"base":  50, "I0": MARKET_I0, "T": 332, "below_func": "linear", "below_target": 0.40, "above_func": "log",    "above_target": 0.20},
    "MILK":       {"base": 160, "I0": MARKET_I0, "T": 122, "below_func": "sqrt",   "below_target": 0.60, "above_func": "linear", "above_target": 1.60},
    "WOOL":       {"base": 200, "I0": MARKET_I0, "T": 105, "below_func": "log",    "below_target": 0.20, "above_func": "sq",     "above_target": 3.20},
    "FERTILIZER": {"base": 100, "I0": MARKET_I0, "T": 200, "below_func": "linear", "below_target": 0.40, "above_func": "linear", "above_target": 0.40},
}

LAND_PRICES = [1000, 2000, 4000]

# ----------------------------- tunable policy -------------------------------

MAX_CROP_TILES     = 14    # ceiling the town-demand planner allocates crop tiles inside
LAST_ANIMAL_BUFFER = 1     # a day is needed to build the structure and place the animal
LAST_ANIMAL_DAY    = 23    # a goose needs ~3 days of fertilizer to repay $300
MAX_HANDS          = 8     # fib cost: 1+1+2+3+5+8+13+21 = $54/day for 192 extra actions
WHEAT_PER_ANIMAL   = 0.75  # feed every other day, plus slack
SHED_CAP           = 100
SHED_PRESSURE      = 60    # above this, relax sell thresholds — shed overflow is destroyed
MAX_ORDERS         = 10
SEASON_DAYS        = 30
ENDGAME_DAYS       = 2     # final days: liquidate everything, unsold stock scores $0

# Minimum acceptable price as a fraction of base, per product. Glut-resistant
# goods can be sold freely; cliff-edged goods are held for a better print.
SELL_FLOOR_FRAC = {
    "FERTILIZER": 0.62, "EGG": 0.72, "MELON": 0.80, "WHEAT": 0.70,
    "MILK": 0.70, "WOOL": 0.70, "STRAWBERRY": 0.70, "TOMATO": 0.65, "CARROT": 0.65,
}

SHED_ACCESS = [(4, 4), (5, 4), (4, 5), (5, 5)]


def _shape(func, x):
    x = max(0.0, x)
    if func == "linear": return x
    if func == "sq":     return x * x
    if func == "sqrt":   return math.sqrt(x)
    if func == "log":    return math.log(1.0 + x)
    if func == "log10":  return math.log10(1.0 + x)
    return x


def market_price(item, inventory):
    """Exact reimplementation of the environment's price function."""
    p = MARKET_PARAMS[item]
    base, I0, T = p["base"], p["I0"], p["T"]
    if inventory < I0:
        f = p["below_func"]
        amp = p["below_target"] * base / _shape(f, T)
        price = base + amp * _shape(f, I0 - inventory)
    else:
        f = p["above_func"]
        amp = p["above_target"] * base / _shape(f, T)
        price = base - amp * _shape(f, inventory - I0)
    return max(PRICE_FLOOR, int(round(price)))


def _sellable_qty(item, inv, have, floor_price, cap):
    """How many units can be sold before the price drops below floor_price."""
    n = 0
    cur = inv
    while n < have and n < cap:
        if market_price(item, cur) < floor_price:
            break
        cur += 1
        n += 1
    return n


def _g(o, key, default):
    """Observations arrive as dicts or as kaggle-environments Structs."""
    if isinstance(o, dict):
        return o.get(key, default)
    return getattr(o, key, default)


def _step_toward(fx, fy, tx, ty):
    if fx < tx: return "EAST"
    if fx > tx: return "WEST"
    if fy < ty: return "SOUTH"
    if fy > ty: return "NORTH"
    return None


# ------------------------- town demand & allocation -------------------------
# The town is the only thing that pulls product *out* of the market, so it is
# the only thing that makes a price recover. Which shops rolled therefore
# decides which crop and which animal are worth a tile this season.

SHOPS = {
    "BAKERY":         ["EGG", "WHEAT"],
    "PIZZA_SHOP":     ["MILK", "TOMATO", "WHEAT"],
    "BRUNCH_SPOT":    ["EGG", "WHEAT", "STRAWBERRY"],
    "YARN_STORE":     ["WOOL"],
    "ICE_CREAM_SHOP": ["STRAWBERRY", "MILK", "WHEAT"],
    "PET_CAFE":       ["CARROT"],
    "SMOOTHIE_SHOP":  ["STRAWBERRY", "MILK"],
    "FARMERS_MARKET": ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY"],
}

TURNS_PER_DAY          = 24
SHOP_SELL_INTERVAL     = 4     # turns between each shop instance's consumption tick
CENTER_SELL_INTERVAL   = 24    # turns between town-centre ticks
SHOP_UNLOCK_INTERVAL   = 3     # days between unlocks
MAX_SHOP_INSTANCES     = 8
# How much credit to give shops that have not rolled yet. Unlocks are drawn with
# replacement, so a season may contain zero yarn stores; betting on the average
# mis-ranks animals whose product sits in only a few shops at high volume.
# 0 = plan only on the shops that actually exist, and re-plan as they appear.
FUTURE_UNLOCK_WEIGHT   = 0.25

# Mean units/day a *future* unlock adds, averaged over the shop table: each of
# the 8 shops is equally likely, so this is the expected demand a not-yet-rolled
# instance will bring. Used to value a crop that only pays out later.
_SHOP_TICKS_PER_DAY = TURNS_PER_DAY / SHOP_SELL_INTERVAL
EXPECTED_UNLOCK_DEMAND = {}
for _p in PRODUCTS:
    _tot = 0.0
    for _prods in SHOPS.values():
        if _p in _prods:
            _tot += _SHOP_TICKS_PER_DAY * (2 if len(_prods) == 1 else 1)
    EXPECTED_UNLOCK_DEMAND[_p] = _tot / len(SHOPS)


def town_demand_per_day(unlocked_shops):
    """Units of each product the town removes from the market each day.

    A shop instance consumes one of every product it demands every
    `SHOP_SELL_INTERVAL` turns — six a day at the defaults — and a shop with a
    single product consumes double. Duplicates count independently, so three
    bakeries really is three times the wheat. The town centre adds a flat one
    per day of everything except fertilizer, which nothing ever consumes.
    """
    demand = {p: 0.0 for p in PRODUCTS}
    for name in unlocked_shops or ():
        prods = SHOPS.get(name)
        if not prods:
            continue
        mult = 2 if len(prods) == 1 else 1
        for p in prods:
            demand[p] += _SHOP_TICKS_PER_DAY * mult
    center = TURNS_PER_DAY / CENTER_SELL_INTERVAL
    for p in PRODUCTS:
        if p != "FERTILIZER":
            demand[p] += center
    return demand


def projected_demand(unlocked_shops, day, days_ahead):
    """Demand per day, averaged over the window, allowing for unlocks still to come."""
    now = town_demand_per_day(unlocked_shops)
    n_now = len(unlocked_shops or ())
    if n_now >= MAX_SHOP_INSTANCES or days_ahead <= 0:
        return now
    # Unlocks land every SHOP_UNLOCK_INTERVAL days; count the ones inside the
    # window and credit them for half of it on average.
    future = 0
    for d in range(day + 1, day + int(days_ahead) + 1):
        if d % SHOP_UNLOCK_INTERVAL == 0 and n_now + future < MAX_SHOP_INSTANCES:
            future += 1
    if not future:
        return now
    w = FUTURE_UNLOCK_WEIGHT
    if w <= 0:
        return now
    return {p: now[p] + EXPECTED_UNLOCK_DEMAND[p] * future * w for p in PRODUCTS}


def expected_revenue(item, n, inv, demand, days_ahead):
    """Revenue from selling n units into the market we expect at harvest time.

    Town drain over `days_ahead` lifts the price; our own units push it back
    down one at a time, exactly as the market processes an order.
    """
    n = int(n)
    if n <= 0:
        return 0.0
    cur = inv - demand.get(item, 0.0) * days_ahead
    total = 0.0
    for _ in range(n):
        p = market_price(item, int(round(cur)))
        total += p
        if p > 1:
            cur += 1
    return total


def crop_cycle(crop, water_daily=True):
    """(units, days_occupied, actions) for one tile-cycle of `crop`.

    Mirrors the environment: a one-time crop starts at 1 unit and gains one per
    watered day inside [ (max_yield_day+1)//2 , max_yield_day ], capped at
    max_yield; an ongoing crop fires max_yield scheduled productions of 1.
    """
    cd = CROPS[crop]
    if not cd["ongoing"]:
        ws = (cd["max_yield_day"] + 1) // 2
        y, harvest_day, waters = 1, cd["max_yield_day"], 0
        found = False
        for d in range(0, cd["max_yield_day"] + 1):
            watered = water_daily or d % 2 == 0
            if watered:
                waters += 1
                if d >= ws:
                    y = min(cd["max_yield"], y + 1)
            if not found and d >= cd["first_yield_day"] and y >= cd["max_yield"]:
                harvest_day, found = d, True
        waters = sum(1 for d in range(harvest_day + 1) if water_daily or d % 2 == 0)
        return y, harvest_day + 1, 1 + waters + 1
    last = cd["first_yield_day"] + cd["interval"] * (cd["max_yield"] - 1)
    waters = sum(1 for d in range(last + 1) if water_daily or d % 2 == 0)
    return cd["max_yield"], last + 1, 1 + waters + cd["max_yield"]


def crop_plan_net(crop, tiles, market_inv, demand, days_left):
    """(total net, tile-days used) from dedicating `tiles` tiles to `crop`.

    Priced as one combined sale, so a bigger plan walks further down its own
    price curve — that self-glut is the whole point of costing it this way.
    """
    units, days, _ = crop_cycle(crop)
    if days > days_left:
        return None
    cycles = max(1, int(days_left // days))
    total_units = units * tiles * cycles
    rev = expected_revenue(crop, total_units, market_inv.get(crop, MARKET_I0),
                           demand, days)
    net = rev - CROPS[crop]["seed"] * tiles * cycles
    return net, days * cycles * tiles


def score_animal(animal, count, market_inv, demand, days_left, wheat_price):
    """Net $/tile-day of running `count` of `animal` for the rest of the season."""
    a = ANIMALS[animal]
    hold = days_left - 1                      # a day goes to building and placing
    if hold < a["first_yield_day"]:
        return None
    productions = (hold - a["first_yield_day"]) // a["interval"] + 1
    product_units = productions * count
    fert_units = hold * count
    prod_rev = expected_revenue(a["product"], product_units,
                                market_inv.get(a["product"], MARKET_I0),
                                demand, a["first_yield_day"])
    fert_rev = expected_revenue("FERTILIZER", fert_units,
                                market_inv.get("FERTILIZER", MARKET_I0),
                                demand, hold / 2.0)
    feeds = math.ceil(hold / 2.0) * count     # every other day survives
    net = prod_rev + fert_rev - a["cost"] * count - feeds * wheat_price
    return net / (hold * count)


_PLAN = {"key": None, "plan": None}


def plan_allocation(market_inv, unlocked_shops, day, days_left, wheat_price,
                    workable_tiles, player=0):
    """Pick this season's crop and animal from the shops that actually unlocked.

    Returns {"crop", "crop_tiles", "animal"}. The crop tile count is chosen by
    marginal value: keep adding tiles while the next one still beats what the
    same tile would earn under an animal. That is what stops the agent from
    planting so much of one crop that it collapses its own price.
    """
    # Key on the shop *composition*, not just the count: three bakeries and
    # three yarn stores are the same length and want opposite farms.
    key = (player, day, tuple(sorted(unlocked_shops or ())), int(workable_tiles))
    if _PLAN["key"] == key:
        return _PLAN["plan"]

    demand = projected_demand(unlocked_shops, day, days_left)

    best_animal, best_animal_merit = None, 0.0
    for an in ANIMALS:
        m = score_animal(an, max(4, workable_tiles // 2), market_inv, demand,
                         days_left, wheat_price)
        if m is not None and m > best_animal_merit:
            best_animal, best_animal_merit = an, m

    cap = max(1, min(MAX_CROP_TILES, workable_tiles))
    best = {"crop": None, "crop_tiles": 0, "animal": best_animal}
    best_total = 0.0
    for crop in CROPS:
        prev_net, prev_td = 0.0, 0.0
        tiles_at_best, crop_best_total = 0, 0.0
        for t in range(1, cap + 1):
            res = crop_plan_net(crop, t, market_inv, demand, days_left)
            if res is None:
                break
            net, td = res
            marginal = (net - prev_net) / max(1e-9, td - prev_td)
            prev_net, prev_td = net, td
            # Stop where one more tile of this crop stops beating an animal on
            # the same square — this is what caps a self-glut.
            if marginal < best_animal_merit:
                break
            tiles_at_best, crop_best_total = t, net
        if crop_best_total > best_total:
            best_total = crop_best_total
            best = {"crop": crop, "crop_tiles": tiles_at_best, "animal": best_animal}

    if best["animal"] is None:
        best["animal"] = "GOOSE"
    _PLAN["key"] = key
    _PLAN["plan"] = best
    return best


def _restock(ux, uy, inv, shed, want, animal="GOOSE"):
    """Walk to the shed and pick up `want`; drop produce while standing there."""
    target = min(SHED_ACCESS, key=lambda p: abs(p[0] - ux) + abs(p[1] - uy))
    if (ux, uy) != target:
        mv = _step_toward(ux, uy, target[0], target[1])
        if mv:
            return [mv]
    keep = ("WHEAT",) + tuple(ANIMALS)
    # Standing at the shed: hand in produce first so it can be sold, then load.
    if sum(v for k, v in inv.items() if k not in keep) > 0:
        return ["DROP"]
    if want in ANIMALS and shed.get(want, 0) > 0:
        return ["PICKUP", want, min(3, shed[want])]
    if shed.get("WHEAT", 0) > 0 and inv.get("WHEAT", 0) < 8:
        return ["PICKUP", "WHEAT", min(8, shed["WHEAT"])]
    if shed.get(animal, 0) > 0 and inv.get(animal, 0) == 0:
        return ["PICKUP", animal, min(3, shed[animal])]
    return ["PASS"]


# --------------------------------- agent ------------------------------------

def agent(obs, config=None):
    farms = _g(obs, "farms", []) or []
    player = _g(obs, "player", 0)
    if not farms or player >= len(farms):
        return {"farmer": ["PASS"], "hands": [], "market": []}

    farm = farms[player]
    private = _g(obs, "private", {}) or {}
    day = _g(obs, "day", 0)
    hour = _g(obs, "hour", 0)
    tiles = farm["tiles"]
    board = len(tiles)
    money = farm["money"]
    shed = dict(private.get("shed", {}) or {})
    seeds = private.get("seeds", {}) or {}
    inventories = private.get("inventories", [{}]) or [{}]
    market_state = _g(obs, "market", {}) or {}
    minv = market_state.get("inventory", {}) or {}
    hands = farm.get("hands", []) or []

    days_left = SEASON_DAYS - day
    endgame = days_left <= ENDGAME_DAYS
    shed_total = sum(shed.values())

    # Units: index 0 is the main farmer, 1..n are today's hands in order.
    units = [(0, farm["farmer"][0], farm["farmer"][1], dict(inventories[0] if inventories else {}))]
    for i, pos in enumerate(hands):
        inv = dict(inventories[i + 1]) if i + 1 < len(inventories) else {}
        units.append((i + 1, pos[0], pos[1], inv))

    # ---------------------- choose what to farm this season -----------------
    # Town demand is the only force that lifts prices, so the shops that
    # actually unlocked decide which crop and which animal earn a tile.
    wheat_price_now = market_price("WHEAT", minv.get("WHEAT", MARKET_I0))
    workable = sum(1 for row in tiles for t in row if t != "LOCKED")
    plan = plan_allocation(minv, _g(_g(obs, "town", {}) or {}, "unlocked_shops", []) or [],
                           day, max(1, days_left), wheat_price_now, workable, player)
    focus_crop = plan["crop"]
    crop_tiles = plan["crop_tiles"]
    focus_animal = plan["animal"]

    # ------------------------- scan the board once --------------------------
    tasks = []          # (prio, x, y, op_list, need_item)
    empty_tiles = []
    n_animals = 0
    n_coops_empty = 0
    n_focus_crop = 0

    for y in range(board):
        row = tiles[y]
        for x in range(board):
            t = row[x]
            if t is None:
                empty_tiles.append((x, y))
                continue
            if t == "LOCKED" or not isinstance(t, dict):
                continue
            kind = t.get("kind")

            if kind == "WEED":
                tasks.append((11, x, y, ["DIG"], None))

            elif kind == "PLANT":
                crop = t["crop"]
                cd = CROPS[crop]
                if crop == focus_crop:
                    n_focus_crop += 1
                age = day - t["planted_day"]
                ripe = t.get("yield_units", 0) > 0 and age >= cd["first_yield_day"]
                at_max = t.get("yield_units", 0) >= cd["max_yield"]
                # Harvest a one-time crop once it has hit max yield (melon
                # reaches 6 on day 10 under daily watering, so there is no
                # reason to wait for max_yield_day=12 and risk decay).
                if ripe and (at_max or age >= cd["max_yield_day"] or endgame):
                    tasks.append((4, x, y, ["HARVEST"], None))
                elif not t["watered_today"]:
                    dying = t.get("consecutive_unwatered", 0) >= 1
                    window_start = (cd["max_yield_day"] + 1) // 2
                    in_window = (not cd["ongoing"]) and window_start <= age <= cd["max_yield_day"]
                    if dying:
                        tasks.append((1, x, y, ["WATER"], None))
                    elif in_window and not at_max:
                        tasks.append((5, x, y, ["WATER"], None))

            elif kind in ("COOP", "PASTURE"):
                if "animal" in t:
                    n_animals += 1
                    a = ANIMALS[t["animal"]]
                    if t.get("consecutive_unfed", 0) >= 1 and not t.get("fed_today"):
                        tasks.append((0, x, y, ["FEED"], "WHEAT"))
                    if t.get("fertilizer_available"):
                        tasks.append((3, x, y, ["COLLECT_FERTILIZER"], None))
                    yu = t.get("yield_units", 0)
                    if yu >= a["max_held"] - 1 or (yu > 0 and endgame):
                        tasks.append((2, x, y, ["HARVEST"], None))
                    elif yu >= 2:
                        tasks.append((6, x, y, ["HARVEST"], None))
                else:
                    n_coops_empty += 1
                    # Only place the animal this structure actually accepts.
                    want = focus_animal if ANIMALS[focus_animal]["structure"] == kind else None
                    if want is None:
                        want = next((a for a in ANIMALS
                                     if ANIMALS[a]["structure"] == kind
                                     and shed.get(a, 0) > 0), None)
                    if want and shed.get(want, 0) > 0:
                        tasks.append((8, x, y, ["PLACE", want], want))

    # Planting / building on empty land. The focus crop outranks structures: it
    # has to go in early enough to ripen, and the planner only picked it because
    # its tile beats an animal's.
    crop_budget = 0
    if focus_crop and seeds.get(focus_crop, 0) > 0:
        _, cyc_days, _ = crop_cycle(focus_crop)
        if cyc_days <= days_left:
            crop_budget = min(seeds.get(focus_crop, 0), crop_tiles - n_focus_crop)
    animals_on_hand = sum(shed.get(a, 0) for a in ANIMALS) + sum(
        sum(u[3].get(a, 0) for a in ANIMALS) for u in units)
    # Build a little ahead of the flock so placement never waits on a structure.
    build_budget = animals_on_hand + 2 - n_coops_empty
    build_op = "BUILD_COOP" if ANIMALS[focus_animal]["structure"] == "COOP" else "BUILD_PASTURE"
    can_still_stock = days_left - LAST_ANIMAL_BUFFER >= ANIMALS[focus_animal]["first_yield_day"]
    for (x, y) in empty_tiles:
        if crop_budget > 0:
            tasks.append((7, x, y, ["PLANT", focus_crop], None))
            crop_budget -= 1
        elif build_budget > 0 and can_still_stock:
            tasks.append((9, x, y, [build_op], None))
            build_budget -= 1

    # ------------------------- provisioning pre-pass ------------------------
    # FEED needs WHEAT and PLACE needs a GOOSE in the acting unit's own
    # inventory. Without an explicit pickup those tasks can never be claimed,
    # so reserve carriers here before general assignment.
    wheat_carried = sum(u[3].get("WHEAT", 0) for u in units)
    animal_carried = sum(u[3].get(focus_animal, 0) for u in units)
    feed_pending = sum(1 for t in tasks if t[4] == "WHEAT")
    place_pending = sum(1 for t in tasks if t[4] in ANIMALS)

    def _shed_dist(u):
        return min(abs(p[0] - u[1]) + abs(p[1] - u[2]) for p in SHED_ACCESS)

    fetch = {}   # unit index -> item to fetch
    if feed_pending > wheat_carried and shed.get("WHEAT", 0) > 0:
        short = feed_pending - wheat_carried
        cands = sorted((i for i, u in enumerate(units) if u[3].get("WHEAT", 0) == 0),
                       key=lambda i: _shed_dist(units[i]))
        for i in cands[:max(1, min(len(cands), (short + 7) // 8))]:
            fetch[i] = "WHEAT"
    if place_pending > animal_carried and shed.get(focus_animal, 0) > 0:
        cands = sorted((i for i, u in enumerate(units) if i not in fetch
                        and u[3].get(focus_animal, 0) == 0),
                       key=lambda i: _shed_dist(units[i]))
        # Placement throughput caps the whole flock: one carrier at a time
        # leaves coops standing empty while geese pile up in the shed.
        need = min(len(cands), max(1, (place_pending - animal_carried + 2) // 3), 4)
        for i in cands[:need]:
            fetch[i] = focus_animal

    # ------------------------- assign units to tasks ------------------------
    claimed = set()
    actions = [["PASS"] for _ in units]
    wheat_need = int(math.ceil(n_animals * WHEAT_PER_ANIMAL))

    for u_i, (idx, ux, uy, inv) in enumerate(units):
        if u_i in fetch:
            actions[u_i] = _restock(ux, uy, inv, shed, fetch[u_i], focus_animal)
            continue
        best = None
        best_key = None
        for t_i, (prio, tx, ty, op, need) in enumerate(tasks):
            if t_i in claimed:
                continue
            if need and inv.get(need, 0) <= 0:
                continue
            key = (prio, abs(tx - ux) + abs(ty - uy))
            if best_key is None or key < best_key:
                best_key, best = key, t_i
        if best is None:
            actions[u_i] = _restock(ux, uy, inv, shed, "WHEAT", focus_animal)
            continue

        prio, tx, ty, op, need = tasks[best]
        claimed.add(best)
        if (ux, uy) == (tx, ty):
            actions[u_i] = list(op)
        else:
            mv = _step_toward(ux, uy, tx, ty)
            actions[u_i] = [mv] if mv else list(op)

    # ------------------------------ market ----------------------------------
    orders = []
    wheat_price = market_price("WHEAT", minv.get("WHEAT", MARKET_I0))
    # Cash we must not spend: three days of feed. Starving the herd to buy one
    # more goose is how the whole engine collapses.
    reserve = n_animals * WHEAT_PER_ANIMAL * wheat_price * 3

    # Hire at the top of the day; hands last one day and are re-hired each dawn.
    # Split across two turns so the first turn keeps slots free for selling.
    # Eight hands cost $54 total, so the only gate worth having is near-zero
    # cash — labour starvation early on is what stalls the whole ramp.
    if days_left >= 1 and hour in (0, 1) and money > 80:
        n = 5 if hour == 0 else MAX_HANDS - 5
        for _ in range(n):
            orders.append(["HIRE"])

    # Sells first — they fund everything below, and orders resolve in sequence.
    pressure = shed_total >= SHED_PRESSURE
    sellables = [(p, shed.get(p, 0)) for p in PRODUCTS
                 if shed.get(p, 0) > 0 and (p != "WHEAT" or endgame)]
    sellables.sort(key=lambda kv: -MARKET_PARAMS[kv[0]]["base"] * kv[1])
    for item, have in sellables:
        if len(orders) >= MAX_ORDERS - 2:
            break
        inv = minv.get(item, MARKET_I0)
        if endgame or item == "FERTILIZER":
            # Nothing consumes fertilizer but us, so its price never recovers:
            # holding it can only lose money. Same logic at end of season, when
            # unsold stock scores zero.
            qty = have
        else:
            frac = SELL_FLOOR_FRAC.get(item, 0.7)
            if pressure:
                frac *= 0.55
            floor_price = MARKET_PARAMS[item]["base"] * frac
            cap = max(2, have // 2) if not pressure else have
            qty = _sellable_qty(item, inv, have, floor_price, cap)
        if qty > 0:
            orders.append(["SELL", item, qty])

    # Melon seeds before anything else: at $80 a seed for ~6 melons near $240
    # each, this is the highest-return purchase in the game, and a melon must be
    # in the ground early enough to ripen.
    if focus_crop and len(orders) < MAX_ORDERS:
        _, cyc_days, _ = crop_cycle(focus_crop)
        if cyc_days <= days_left:
            want = crop_tiles - n_focus_crop - seeds.get(focus_crop, 0)
            want = min(want, max(0, int(money - 200) // CROPS[focus_crop]["seed"]))
            if want > 0:
                orders.append(["BUY_SEED", focus_crop, want])
                money -= CROPS[focus_crop]["seed"] * want

    # Wheat for feed — bought, never grown: the tile is worth more under a goose.
    # Count wheat already carried by units, or the shed silently fills with it
    # and destroys incoming produce against the 100-item cap.
    if not endgame and len(orders) < MAX_ORDERS:
        on_hand = shed.get("WHEAT", 0) + wheat_carried
        short = min(wheat_need + 4, 14) - on_hand
        short = min(short, max(0, SHED_CAP - shed_total - 20))
        if short > 0 and money >= wheat_price * short:
            orders.append(["BUY_PRODUCT", "WHEAT", short])
            money -= wheat_price * short

    # Land: 25 more tiles at ~$110/tile-day under a goose. This is the main
    # scaling lever, so buy it as soon as the current quadrant is full rather
    # than hoarding cash.
    n_extra = len(farm.get("unlocked_quadrants", ["NW"])) - 1
    # Only expand once the land we already own is genuinely worked out —
    # otherwise a new quadrant just sits empty while cash drains.
    if (not endgame and n_extra < len(LAND_PRICES) and days_left >= 8
            and len(orders) < MAX_ORDERS
            and len(empty_tiles) <= 3 and n_coops_empty <= 2):
        cost = LAND_PRICES[n_extra]
        if money >= cost + reserve:
            orders.append(["BUY_LAND"])
            money -= cost

    # Geese: the fertilizer engine. Each pays back its $300 in ~3 days while
    # fertilizer is near base, but the price never recovers, so late birds earn
    # eggs alone and barely clear their cost.
    #
    # Buy strictly to placement throughput. An unplaced goose is $300 of dead
    # stock that also occupies one of the shed's 100 slots and so destroys
    # incoming produce — the single most expensive mistake available here.
    if can_still_stock and len(orders) < MAX_ORDERS:
        cost = ANIMALS[focus_animal]["cost"]
        want = int(money - reserve) // cost
        want = min(want, max(0, n_coops_empty + 2 - animals_on_hand),
                   max(0, 6 - animals_on_hand), 6)
        if want > 0:
            orders.append(["BUY_ANIMAL", focus_animal, want])
            money -= want * cost

    return {
        "farmer": actions[0] if actions else ["PASS"],
        "hands": actions[1:],
        "market": orders[:MAX_ORDERS],
    }
