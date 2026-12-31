"""Recommendations at Binance's prices, for spot and for futures.

Nothing here touches the internet. The pretend answers have the layout from
Binance's own documentation, with its trading rules split over several filters
as the real service sends them.

Three mistakes would be expensive and invisible, so they are tested hardest: a
stop on the wrong side or at the wrong distance, funding with the wrong sign,
and the price of a different coin that happens to have the same name.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import httpx
import numpy as np
import pytest
from sqlalchemy import select

from alpha_engine.config.settings import BinanceParams, DisplayParams, load_parameters
from alpha_engine.core.display import format_price
from alpha_engine.core.side import Side
from alpha_engine.database.models import Asset, PaperTrade
from alpha_engine.market_data.binance import BinanceReader
from alpha_engine.market_data.schemas import BinanceMarket, FuturesContract, Listing
from alpha_engine.notifications.cards import CardWriter
from alpha_engine.pipeline import Pipeline
from alpha_engine.scoring.engine import ScoringEngine
from alpha_engine.signals.generator import SignalGenerator
from alpha_engine.signals.paper import PaperTrader
from alpha_engine.signals.rules import at_live_price, side_score
from alpha_engine.signals.venues import binance_offer, max_leverage, short_problem
from tests.test_notifications import sample_signal, zro_short
from tests.test_pipeline import (
    CapturingNotifier,
    _best_coin,
    _Ingestion,
    _live_params,
    _midnight,
    _today_candle,
    seed_bull,
)
from tests.test_shorts import make_short, seed_market, short_params

FOREVER = 4133404800000          # Binance's way of saying "no end date"

# ---------------------------------------------------------------- a pretend Binance


def described(symbol: str, base: str, **changes) -> dict:
    """One entry of exchangeInfo."""
    rules = {"tick": "0.0001", "step": "1", "min_qty": "1", "notional": "5"}
    rules |= {k: changes.pop(k) for k in list(changes) if k in rules}
    return {
        "symbol": symbol, "pair": symbol, "contractType": "PERPETUAL",
        "deliveryDate": FOREVER, "onboardDate": 1569398400000, "status": "TRADING",
        "baseAsset": base, "quoteAsset": "USDT", "marginAsset": "USDT",
        "underlyingType": "COIN",
        "filters": [
            {"filterType": "PRICE_FILTER", "minPrice": "0.0001", "maxPrice": "9999999",
             "tickSize": rules["tick"]},
            {"filterType": "LOT_SIZE", "minQty": rules["min_qty"], "maxQty": "1000000",
             "stepSize": rules["step"]},
            {"filterType": "MARKET_LOT_SIZE", "minQty": rules["min_qty"], "maxQty": "50000",
             "stepSize": rules["step"]},
            {"filterType": "MAX_NUM_ORDERS", "limit": 200},
            {"filterType": "MIN_NOTIONAL", "notional": rules["notional"]},
            {"filterType": "PERCENT_PRICE", "multiplierUp": "1.05", "multiplierDown": "0.95",
             "multiplierDecimal": "4"},
        ],
    } | changes


def priced(symbol: str, price: str, funding: str = "0.00010000") -> dict:
    """One entry of premiumIndex."""
    return {"symbol": symbol, "markPrice": price, "indexPrice": price,
            "lastFundingRate": funding, "nextFundingTime": 1798761600000, "time": 1798750000000}


CONTRACTS = [
    described("BTCUSDT", "BTC", tick="0.10", step="0.001", min_qty="0.001", notional="100"),
    described("ZROUSDT", "ZRO", step="0.1", min_qty="0.1"),
    described("TAOUSDT", "TAO", tick="0.01", step="0.001", min_qty="0.05"),
    described("1000PEPEUSDT", "1000PEPE", tick="0.0000001"),
]
PRICES = [
    priced("BTCUSDT", "51090.40000000"),
    priced("ZROUSDT", "0.60213000", "-0.00040000"),
    priced("TAOUSDT", "300.00000000"),
    priced("1000PEPEUSDT", "0.00495310", "0.00005000"),
]
SPOT = [
    {"symbol": "BTCUSDT", "price": "51100.10000000"},
    {"symbol": "ETHBTC", "price": "0.05900000"},
    {"symbol": "1000SATSUSDT", "price": "0.00012000"},
]


class PretendBinance:
    """Answers like Binance does, and remembers what it was asked."""

    def __init__(self, **replies) -> None:
        self.replies = {
            "/fapi/v1/exchangeInfo": {"symbols": CONTRACTS},
            "/fapi/v1/premiumIndex": PRICES,
            "/fapi/v1/fundingInfo": [{"symbol": "ZROUSDT", "fundingIntervalHours": 4}],
            "/api/v3/ticker/price": SPOT,
        } | {f"/{path.replace('__', '/')}": reply for path, reply in replies.items()}
        self.asked: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(request)
        reply = self.replies[request.url.path]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json=reply)

    def read(self, params) -> BinanceMarket:
        client = httpx.Client(transport=httpx.MockTransport(self))
        return BinanceReader(params, client).read()


# ---------------------------------------------------------------- reading


def test_a_contract_is_read_with_everything_a_card_needs(params) -> None:
    market = PretendBinance().read(params)
    zro = market.futures["ZRO"]
    assert (zro.symbol, zro.units, zro.price) == ("ZROUSDT", 1, 0.60213)
    assert zro.tick == Decimal("0.0001")
    assert (zro.funding_rate, zro.funding_hours) == (-0.0004, 4.0)
    assert zro.ends_at.year == 2100
    assert market.futures["BTC"].funding_hours == 8.0         # not listed, so the usual 8
    assert (market.spot_problem, market.futures_problem) == ("", "")


def test_the_smallest_order_obeys_every_rule_at_once(params) -> None:
    futures = PretendBinance().read(params).futures
    # At least $100, in steps of 0.001 BTC: 0.002 BTC, because 0.001 is only $51.
    assert futures["BTC"].min_order_usd == pytest.approx(102.1808)
    # At least $5, in steps of 0.1: 8.4 coins, because 8.3 are worth $4.998.
    assert futures["ZRO"].min_order_usd == pytest.approx(8.4 * 0.60213)
    # $5 would do, but at least 0.05 coins must be traded.
    assert futures["TAO"].min_order_usd == pytest.approx(15.0)


def test_coins_sold_in_bundles_are_found_under_their_own_name(params) -> None:
    market = PretendBinance().read(params)
    assert (market.futures["PEPE"].symbol, market.futures["PEPE"].units) == ("1000PEPEUSDT", 1000)
    assert (market.spot["SATS"].symbol, market.spot["SATS"].units) == ("1000SATSUSDT", 1000)
    assert set(market.spot) == {"BTC", "SATS"}                # and nothing priced in Bitcoin


@pytest.mark.parametrize(("name", "coin", "units"), [
    ("ETH", "ETH", 1), ("1000BONK", "BONK", 1_000), ("10000LADYS", "LADYS", 10_000),
    ("1000000MOG", "MOG", 1_000_000), ("1MBABYDOGE", "BABYDOGE", 1_000_000),
    ("1INCH", "1INCH", 1), ("1000", "1000", 1),
])
def test_bundle_names_are_taken_apart_correctly(params, name, coin, units) -> None:
    symbol = f"{name}USDT"
    market = PretendBinance(
        fapi__v1__exchangeInfo={"symbols": [described(symbol, name)]},
        fapi__v1__premiumIndex=[priced(symbol, "2")],
    ).read(params)
    assert {c: x.units for c, x in market.futures.items()} == {coin: units}


def test_a_coin_listed_twice_keeps_its_simpler_price(params) -> None:
    pair = [described("1000BONKUSDT", "1000BONK"), described("BONKUSDT", "BONK")]
    prices = [priced("1000BONKUSDT", "0.02"), priced("BONKUSDT", "0.00002")]
    for entries in (pair, pair[::-1]):
        market = PretendBinance(
            fapi__v1__exchangeInfo={"symbols": entries}, fapi__v1__premiumIndex=prices,
        ).read(params)
        assert market.futures["BONK"].symbol == "BONKUSDT"


@pytest.mark.parametrize("change", [
    {"contractType": "CURRENT_QUARTER"},                      # ends soon by design
    {"contractType": "TRADIFI_PERPETUAL"},                    # shares and metals
    {"status": "SETTLING"},                                   # being closed
    {"quoteAsset": "USDC"},
    {"filters": []},                                          # cannot be described
    {"baseAsset": None},
])
def test_what_cannot_be_traded_is_left_out(params, change) -> None:
    odd = described("ODDUSDT", "ODD") | change
    market = PretendBinance(
        fapi__v1__exchangeInfo={"symbols": [odd, *CONTRACTS]},
        fapi__v1__premiumIndex=[priced("ODDUSDT", "1"), *PRICES],
    ).read(params)
    assert set(market.futures) == {"BTC", "ZRO", "TAO", "PEPE"}


@pytest.mark.parametrize("price", ["0.00000000", "", "NaN", "Infinity", None])
def test_a_contract_without_a_real_price_is_left_out(params, price) -> None:
    market = PretendBinance(
        fapi__v1__premiumIndex=[priced("BTCUSDT", price), *PRICES[1:]],
        api__v3__ticker__price=[{"symbol": "BTCUSDT", "price": price}, *SPOT[1:]],
    ).read(params)
    assert set(market.futures) == {"ZRO", "TAO", "PEPE"}
    assert set(market.spot) == {"SATS"}


def test_a_contract_without_a_real_funding_rate_is_left_out(params) -> None:
    for rate in ("", "NaN", "Infinity"):
        prices = [priced("BTCUSDT", "51090.4", rate), *PRICES[1:]]
        market = PretendBinance(fapi__v1__premiumIndex=prices).read(params)
        assert set(market.futures) == {"ZRO", "TAO", "PEPE"}


# ---------------------------------------------------------------- when it cannot be read


@pytest.mark.parametrize(("reply", "said"), [
    (httpx.Response(451, json={"msg": "restricted location"}), "does not serve the place"),
    (httpx.Response(403), "refuses this computer"),
    (httpx.Response(429), "asked too often"),
    (httpx.Response(418), "blocked this computer"),
    (httpx.Response(500), "had an error (code 500)"),
    (httpx.Response(302), "had an error (code 302)"),
    (httpx.ConnectTimeout("slow"), "did not answer"),
    (httpx.DecodingError("garbled"), "made no sense"),
    (httpx.Response(200, text="<html>maintenance</html>"), "made no sense"),
    ({"code": -1, "msg": "?"}, "made no sense"),
    ([], "made no sense"),
    (["surprise"], "made no sense"),
])
def test_each_half_can_fail_alone_and_says_why(params, reply, said) -> None:
    no_futures = PretendBinance(fapi__v1__exchangeInfo=reply).read(params)
    assert no_futures.futures is None
    assert said in no_futures.futures_problem
    assert no_futures.spot is not None and no_futures.spot_problem == ""

    no_spot = PretendBinance(api__v3__ticker__price=reply).read(params)
    assert no_spot.spot is None
    assert said in no_spot.spot_problem
    assert no_spot.futures is not None and no_spot.futures_problem == ""


@pytest.mark.parametrize("path", ["fapi__v1__premiumIndex", "fapi__v1__fundingInfo"])
def test_half_an_answer_about_futures_is_no_answer(params, path) -> None:
    """A contract without its price, or a daily cost that may be wrong by half."""
    for reply in (httpx.Response(500), ["surprise"]):
        assert PretendBinance(**{path: reply}).read(params).futures is None


def test_only_silence_is_asked_again(params) -> None:
    """Repeating a question that was refused is how a computer gets blocked."""
    params.market_data.retry.max_attempts = 3
    silent = PretendBinance(fapi__v1__exchangeInfo=httpx.ConnectTimeout("slow"))
    silent.read(params)
    assert sum(r.url.path == "/fapi/v1/exchangeInfo" for r in silent.asked) == 3
    refused = PretendBinance(fapi__v1__exchangeInfo=httpx.Response(429))
    refused.read(params)
    assert sum(r.url.path == "/fapi/v1/exchangeInfo" for r in refused.asked) == 1


def test_it_only_reads_and_never_identifies_anybody(params) -> None:
    binance = PretendBinance()
    binance.read(params)
    assert {(r.method, r.url.host) for r in binance.asked} == {
        ("GET", "data-api.binance.vision"), ("GET", "fapi.binance.com"),
    }
    for request in binance.asked:
        assert not any("key" in h.lower() or "auth" in h.lower() for h in request.headers)
        assert request.url.query in (b"", b"symbolStatus=TRADING")


# ---------------------------------------------------------------- the same trade on each market


def contract(price: float, **changes) -> FuturesContract:
    fields = {
        "symbol": "XUSDT", "price": price, "tick": Decimal("0.0001"), "min_order_usd": 5.0,
        "funding_rate": 0.0001, "funding_hours": 8,
        "ends_at": datetime(2100, 12, 25, tzinfo=timezone.utc),
    }
    return FuturesContract(**fields | changes)


def test_a_short_keeps_its_shape_at_the_futures_price(params) -> None:
    """Scanned at 100 with the stop 10 above and the target 20 below."""
    market = BinanceMarket(spot={"AAA": Listing(symbol="AAAUSDT", price=101.0)},
                           futures={"AAA": contract(101.0)})
    offer = binance_offer(market, make_short(), params)
    trade = offer.futures.trade
    assert (trade.entry, trade.stop, trade.target) == (
        101.0, pytest.approx(111.0), pytest.approx(81.0))
    assert offer.spot.trade is None                           # although the coin is sold there
    assert "you can only buy" in offer.spot.refusal


def test_a_buy_is_offered_on_both_markets_at_their_own_prices(params) -> None:
    market = BinanceMarket(spot={"BTC": Listing(symbol="BTCUSDT", price=50_100.0)},
                           futures={"BTC": contract(49_950.0)})
    offer = binance_offer(market, sample_signal(), params)
    assert (offer.spot.trade.entry, offer.spot.trade.stop, offer.spot.trade.target) == (
        50_100.0, 47_100.0, 56_100.0)
    futures = offer.futures.trade
    assert (futures.entry, futures.stop, futures.target) == (49_950.0, 46_950.0, 55_950.0)


@pytest.mark.parametrize("signal", [make_short(entry=0.00001), None])
def test_a_bundle_has_bundle_sized_prices(params, signal) -> None:
    signal = signal or make_short(entry=0.00001).model_copy(update={
        "side": Side.LONG, "stop_price": 0.000009, "target_price": 0.000012})
    bundle = contract(0.0101, units=1000)
    offer = binance_offer(BinanceMarket(futures={"AAA": bundle}), signal, params)
    trade, sign = offer.futures.trade, signal.side.sign
    assert trade.entry == 0.0101
    assert trade.stop == pytest.approx(0.0101 - sign * 0.001)
    assert trade.target == pytest.approx(0.0101 + sign * 0.002)


def test_another_coin_with_the_same_name_is_refused(params) -> None:
    """Luna on one exchange is a different coin from Luna on the next."""
    market = BinanceMarket(spot={"BTC": Listing(symbol="BTCUSDT", price=40_000.0)},
                           futures={"BTC": contract(60_000.0)})
    offer = binance_offer(market, sample_signal(), params)
    assert offer.spot.trade is None and offer.futures.trade is None
    assert "BTC costs 20% more or less on Binance" in offer.spot.refusal
    assert "different coin" in offer.futures.refusal
    # The limit itself: 5% either way is still the same coin.
    for price, same in ((104.9, True), (105.1, False), (95.1, True), (94.9, False)):
        market = BinanceMarket(futures={"AAA": contract(price)})
        assert (short_problem(market, "AAA", 100.0, params) == "") is same, price


def test_a_contract_about_to_disappear_is_refused(params) -> None:
    """Binance would close the trade itself, at whatever the price is that day."""
    now = datetime.now(timezone.utc)
    longest = params.risk.max_holding_bars
    soon = contract(100.0, ends_at=now + timedelta(days=longest - 1))
    later = contract(100.0, ends_at=now + timedelta(days=longest + 1))
    problem = short_problem(BinanceMarket(futures={"AAA": soon}), "AAA", 100.0, params)
    assert problem == f"Binance removes its AAA contract on {soon.ends_at:%d %b %Y}"
    assert short_problem(BinanceMarket(futures={"AAA": later}), "AAA", 100.0, params) == ""


def test_unknown_is_not_the_same_as_impossible(params) -> None:
    unread = BinanceMarket(spot_problem="it did not answer", futures_problem="it had an error")
    assert short_problem(unread, "AAA", 100.0, params) == ""
    offer = binance_offer(unread, sample_signal(), params)
    assert (offer.spot.unread, offer.futures.unread) == ("it did not answer", "it had an error")
    assert offer.spot.refusal == offer.futures.refusal == ""

    empty = BinanceMarket(spot={}, futures={})
    assert short_problem(empty, "AAA", 100.0, params) == "Binance has no futures contract for AAA"
    offer = binance_offer(empty, sample_signal(), params)
    assert offer.spot.refusal == "BTC is not sold on Binance spot"
    assert offer.futures.refusal == "Binance has no futures contract for BTC"


def test_a_price_beyond_the_stop_on_binance_is_refused(params) -> None:
    """A very tight stop can lie inside the difference between two exchanges."""
    tight = make_short().model_copy(update={"stop_price": 102.0, "target_price": 96.0})
    offer = binance_offer(BinanceMarket(futures={"AAA": contract(103.0)}), tight, params)
    assert offer.futures.refusal == "On Binance, the price has already passed the stop"


@pytest.mark.parametrize(("side", "rate", "hours", "per_day"), [
    (Side.SHORT, 0.0001, 8, 0.0003),          # above zero, short sellers receive it
    (Side.LONG, 0.0001, 8, -0.0003),          # ... from the buyers
    (Side.SHORT, -0.0004, 4, -0.0024),        # below zero, short sellers pay, six times a day
    (Side.LONG, -0.0004, 4, 0.0024),
])
def test_funding_has_the_right_sign_and_size(params, side, rate, hours, per_day) -> None:
    signal = make_short() if side is Side.SHORT else sample_signal().model_copy(
        update={"symbol": "AAA", "entry_price": 100.0, "stop_price": 90.0, "target_price": 120.0})
    listed = contract(100.0, funding_rate=rate, funding_hours=hours)
    trade = binance_offer(BinanceMarket(futures={"AAA": listed}), signal, params).futures.trade
    assert trade.funding_per_day == pytest.approx(per_day)
    assert trade.funding_counted == (pytest.approx(0.0003) if side is Side.SHORT else 0.0)


def test_the_money_needed_makes_the_smallest_order_the_right_share(params) -> None:
    signal = make_short(size=500.0)                           # 5% of $10,000
    trade = binance_offer(
        BinanceMarket(futures={"AAA": contract(100.0, min_order_usd=5.4)}), signal, params
    ).futures.trade
    assert trade.min_capital_usd == pytest.approx(108.0)


# ---------------------------------------------------------------- leverage


def forced_close(side: Side, entry: float, leverage: float, margin_rate: float) -> float:
    """Where Binance closes an isolated trade, from the formula in its help pages."""
    money = entry / leverage
    return (money - side.sign * entry) / (margin_rate - side.sign)


@pytest.mark.parametrize("side", list(Side))
def test_at_the_named_leverage_the_stop_still_comes_first(side) -> None:
    """Checked against Binance's own formula, on stops from 1% to 60% away."""
    params = BinanceParams()
    sign, too_much = side.sign, 0
    for distance in np.linspace(0.01, 0.60, 200):
        leverage = max_leverage(distance, params)
        closed_at = forced_close(side, 100.0, leverage, params.maintenance_margin)
        away = -sign * (closed_at / 100.0 - 1)
        assert away > distance, (distance, leverage)
        if leverage > 1:                                      # and with room to spare
            assert away > 1.4 * distance
        twice = forced_close(side, 100.0, 2 * leverage + 1, params.maintenance_margin)
        too_much += -sign * (twice / 100.0 - 1) < distance
    assert too_much > 150                                     # the limit is not empty words


def test_a_far_stop_allows_no_leverage_at_all() -> None:
    assert max_leverage(0.80, BinanceParams()) == 1
    assert max_leverage(0.179, BinanceParams()) == 3
    assert max_leverage(0.05, BinanceParams()) == 8


# ---------------------------------------------------------------- what the owner reads


def card(signal, price: float, market: BinanceMarket, params, entry: float | None = None) -> str:
    """The card of one evening, read on a phone in India."""
    p = params.model_copy(deep=True)
    p.display = DisplayParams(timezone="Asia/Kolkata", label="India time")
    p.signals.warning = p.shorts.warning = "Paper test only."
    evening = datetime(2026, 12, 31, 12, 19, tzinfo=timezone.utc)
    live, _ = at_live_price(signal.model_copy(update={"created_at": evening}), price)
    return CardWriter(p, source="Kraken", market=market).for_signal(live, entry)


def test_a_short_card_reads_like_this(params) -> None:
    """The coin that started it, on a phone, word for word."""
    market = PretendBinance().read(params)
    assert card(zro_short(), 0.602, market, params, entry=0.602 * 0.9995) == """\
PAPER TEST — SHORT ZRO
Paper test only.
A short earns if the price falls and loses if it rises.

SPOT: no trade. On spot you can only buy, and this trade earns when the price falls.

BINANCE FUTURES: ZROUSDT, short (sell first)
entry   0.6021  (price at 31 Dec, 5:49 PM India time)
stop    0.7101  (17.9% above entry: take the loss)
target  0.3861  (35.9% below entry: take the profit)
leverage  1x, which means none. Above 3x, Binance may close the trade before your stop.
funding  you pay about 0.24% of the trade a day. It changes often. My record counts only 0.03%.
smallest order  $5.06. To keep to the size below you need at least $96 set aside.

size  5% of the money you set aside for this.
hold  about 20 days
why:
  - Short score 75 of 100
  - Chosen from the last daily close, 0.5680; the price has risen 6.0% since

My own record follows Kraken's prices: entry 0.6017, stop 0.7097, target 0.3857, size $526 of paper money.
Research signal, not financial advice."""


def test_a_buy_card_has_two_halves_and_says_to_take_one(params) -> None:
    text = card(sample_signal(), 51_000.0, PretendBinance().read(params), params)
    spot, futures = text.split("SPOT: buy BTC")[1].split("BINANCE FUTURES: BTCUSDT, long")
    assert "entry   51,100.1000" in spot and "stop    48,100.1000  (5.9% below entry" in spot
    assert "entry   51,090.4" in futures and "stop    48,090.4  (5.9% below entry" in futures
    assert "target  57,090.4  (11.7% above entry: take the profit)" in futures
    assert "you pay about 0.03% of the trade a day" in futures
    assert "My record does not count it." in futures
    assert "Take spot or futures, not both." in futures
    assert text.startswith("PAPER TEST — BUY BTC\nPaper test only.")
    assert "leverage" not in spot and "funding" not in spot


def test_a_bundle_says_that_its_price_is_for_many_coins(params) -> None:
    pepe = zro_short().model_copy(update={
        "symbol": "PEPE", "entry_price": 5.1e-6, "stop_price": 5.9e-6, "target_price": 3.5e-6})
    text = card(pepe, 4.95e-6, PretendBinance().read(params), params)
    assert "BINANCE FUTURES: 1000PEPEUSDT, short (sell first)\n(its prices are for 1,000 PEPE)" in text
    assert "entry   0.0049531" in text
    assert "stop    0.0057531  (16.2% above entry" in text
    assert "you receive about 0.02% of the trade a day" in text
    assert "My record counts" not in text                     # it costs less than assumed
    assert "entry 0.000004950" in text                        # the record stays in single coins


def test_an_unreadable_market_never_leaves_old_numbers_standing(params) -> None:
    unread = BinanceMarket(spot_problem="it did not answer", futures_problem="it had an error")
    text = card(zro_short(), 0.602, unread, params)
    half = text.split("BINANCE FUTURES: ZRO, short (sell first)\n")[1].split("\n\n")[0]
    assert half == (
        "I could not read the price on Binance: it had an error. The last lines of this "
        "message have the numbers from another exchange. Check them against your app."
    )
    assert "follows Kraken's prices: entry 0.6020, stop 0.7100, target 0.3860" in text
    buy = card(sample_signal(), 51_000.0, unread, params)
    assert "SPOT: buy BTC\nI could not read the price on Binance: it did not answer." in buy
    assert "not both" not in buy


# ---------------------------------------------------------------- choosing coins that can be shorted


def test_a_coin_that_cannot_be_shorted_gives_its_place_to_the_next(session, params) -> None:
    seed_market(session, btc_drift=0.985)
    p = short_params(params)
    scan = ScoringEngine(p).scan(session, persist=False)
    ranked = [s.symbol for s in sorted(scan.scores, key=lambda s: -side_score(s, p, Side.SHORT))]
    generator = SignalGenerator(p)
    banned = ranked[0]
    signals = generator.generate(session, scan, lambda s: "no contract" if s == banned else "")
    assert [s.symbol for s in signals] == ranked[1:3]
    assert generator.last_passed_over == [(banned, "no contract")]
    # Without anybody objecting, nothing changes and nothing is remembered.
    assert [s.symbol for s in generator.generate(session, scan)] == ranked[:2]
    assert generator.last_passed_over == []


def test_the_closest_coin_is_one_that_could_be_shorted(session, params) -> None:
    seed_market(session, btc_drift=0.985)
    p = short_params(params)
    p.shorts.min_score = {"bull": 101.0, "neutral": 99.9, "bear": 99.9}
    scan = ScoringEngine(p).scan(session, persist=False)
    ranked = [s.symbol for s in sorted(scan.scores, key=lambda s: -side_score(s, p, Side.SHORT))]
    generator = SignalGenerator(p)
    why = generator.why_no_shorts(session, scan, lambda s: "no" if s == ranked[0] else "")
    assert f"The closest is {ranked[1]} " in why
    assert "can be shorted" in generator.why_no_shorts(session, scan, lambda s: "no")


def test_buys_are_never_held_back_by_binance(session, params) -> None:
    """The buy record must stay the record of the buy rule."""
    seed_bull(session)
    p = _live_params(params)
    scan = ScoringEngine(p).scan(session, persist=False)
    generator = SignalGenerator(p)
    free = [s.symbol for s in generator.generate(session, scan)]
    assert free
    assert [s.symbol for s in generator.generate(session, scan, lambda s: "no")] == free


# ---------------------------------------------------------------- the whole cycle


class _Binance:
    """Stands in for the reader with a fixed answer."""

    def __init__(self, market: BinanceMarket) -> None:
        self.market = market
        self.reads = 0

    def read(self) -> BinanceMarket:
        self.reads += 1
        return self.market


def falling_market(session, params):
    """(parameters, today's prices) of a market in which two coins are shorted."""
    seed_market(session, btc_drift=0.985)
    p = short_params(params)
    p.display = _live_params(params).display
    p.market_data.max_price_age_hours = 1e9                   # these pretend prices are old
    p.shorts.warning = "Paper test only."
    scan = ScoringEngine(p).scan(session, persist=False)
    closes = {s.symbol: s.entry_price for s in SignalGenerator(
        p.model_copy(deep=True, update={"shorts": p.shorts.model_copy(update={"top_n": 9})})
    ).generate(session, scan)}
    return p, {c: _today_candle(_midnight(), x, x) for c, x in closes.items()}


def on_futures(today, *leave_out: str, premium: float = 1.01) -> BinanceMarket:
    """Contracts for all these coins at 1% above the scanned price."""
    return BinanceMarket(spot={}, futures={
        coin: contract(candle.close * premium, symbol=f"{coin}USDT")
        for coin, candle in today.items() if coin not in leave_out
    })


def run(session, p, today, market: BinanceMarket, status: str = "success"):
    notifier, binance = CapturingNotifier(), _Binance(market)
    summary = Pipeline(
        ingestion=_Ingestion(status, today), notifier=notifier, params=p, binance=binance,
    ).run(session)
    return summary, notifier.messages, binance


def test_a_cycle_recommends_at_binances_price_and_records_at_its_own(session, params) -> None:
    p, today = falling_market(session, params)
    summary, messages, binance = run(session, p, today, on_futures(today))
    assert (summary.n_shorts_opened, binance.reads) == (2, 1)
    trades = list(session.scalars(select(PaperTrade)))
    cards = [m for m in messages if m.startswith("PAPER TEST — SHORT")]
    assert len(trades) == len(cards) == 2
    for text in cards:
        coin = text.split("\n")[0].removeprefix("PAPER TEST — SHORT ")
        assert f"BINANCE FUTURES: {coin}USDT, short" in text
        assert f"entry   {today[coin].close * 1.01:,.4f}  (price at " in text
        assert "hold  about 20 days" in text
    # The record keeps following the prices that its stops are judged by.
    prices = {round(c.close * 0.9995, 9) for c in today.values()}
    assert {round(t.entry_price, 9) for t in trades} <= prices


def test_the_summary_has_a_spot_half_and_a_futures_half(session, params) -> None:
    p, today = falling_market(session, params)
    text = run(session, p, today, on_futures(today))[1][0]
    head, rest = text.split("\n\nSPOT (you can only buy)\n")
    spot, futures = rest.split("\n\nBINANCE FUTURES (you can buy, or sell first)\n")
    assert "cycle complete" in head and "regime" in head
    assert spot.startswith("NOT BUYING: the market is falling.")
    assert "ledger: 0 open" in spot and "short" not in spot
    assert futures.startswith("long: none, for the same reason as spot.\nshorts (paper test only): 2 open")
    assert futures.count(": entry ") == 2                     # every open short with its levels
    assert "WARNING" not in text


def test_a_coin_without_a_contract_is_passed_over_and_named(session, params) -> None:
    p, today = falling_market(session, params)
    everything = run(session, p, today, on_futures(today))[1]
    first = everything[1].split("\n")[0].removeprefix("PAPER TEST — SHORT ")
    from tests.conftest import _fresh_factory

    with _fresh_factory()() as other:
        p, today = falling_market(other, params)
        summary, messages, _ = run(other, p, today, on_futures(today, first))
        assert summary.n_shorts_opened == 2                   # the next coin took the place
        assert not any(m.startswith(f"PAPER TEST — SHORT {first}\n") for m in messages)
        assert (f"weak, but cannot be shorted: {first} "
                f"(Binance has no futures contract for {first})") in messages[0]


def test_an_open_short_that_binance_no_longer_offers_is_marked(session, params) -> None:
    p, today = falling_market(session, params)
    first = run(session, p, today, on_futures(today))[1][1].split("\n")[0].split()[-1]
    text = run(session, p, today, on_futures(today, first))[1][0]
    line = next(x for x in text.split("\n") if x.startswith(f"  {first}: entry"))
    assert line.endswith(f"(Binance has no futures contract for {first})")


def test_without_binance_the_trades_go_on_and_the_message_says_so(session, params) -> None:
    p, today = falling_market(session, params)
    down = BinanceMarket(spot_problem="it did not answer", futures_problem="it had an error")
    summary, messages, _ = run(session, p, today, down)
    assert summary.n_shorts_opened == 2
    assert "WARNING: Binance's spot prices could not be read: it did not answer." in messages[0]
    assert "WARNING: Binance's futures prices could not be read: it had an error." in messages[0]
    assert "I could not read the price on Binance: it had an error." in messages[1]


def test_binance_is_not_asked_when_there_are_no_new_prices(session, params) -> None:
    """Without a price from the scanned exchange there is nothing to compare."""
    p, today = falling_market(session, params)
    summary, messages, binance = run(session, p, today, on_futures(today), status="failed")
    assert (binance.reads, summary.n_shorts_opened) == (0, 0)
    assert "Binance's" not in messages[0]                     # one warning is enough
    assert "WARNING: new prices could not be downloaded" in messages[0]


def test_a_buy_is_recommended_for_spot_and_for_futures(session, params) -> None:
    seed_bull(session)
    p = _live_params(params)
    p.signals.warning = "This rule has been losing."
    symbol, close = _best_coin(session, p)
    today = {symbol: _today_candle(_midnight(), close, close)}
    market = on_futures(today).model_copy(
        update={"spot": {symbol: Listing(symbol=f"{symbol}USDT", price=close * 1.002)}})
    messages = run(session, p, today, market)[1]
    assert f"long: {symbol}. Same trades as spot, so take one or the other." in messages[0]
    text = messages[1]
    assert text.startswith(f"PAPER TEST — BUY {symbol}\nThis rule has been losing.\n")
    assert f"SPOT: buy {symbol}\nentry   {close * 1.002:,.4f}" in text
    assert f"BINANCE FUTURES: {symbol}USDT, long (buy first)\nentry   {close * 1.01:,.4f}" in text
    assert len(list(session.scalars(select(PaperTrade)))) == 1        # one trade, not two


def waiting_short(session, params) -> tuple:
    """A short from before live prices, and the parameters it was chosen with."""
    p, today = falling_market(session, params)
    Pipeline(notifier=CapturingNotifier(), params=p).run(session)
    trade = session.scalars(select(PaperTrade)).first()
    assert (trade.status, trade.side) == ("pending", "short")
    return p, today, trade, session.get(Asset, trade.asset_id).symbol


def next_morning(today, symbol, open_: float, now: float) -> dict:
    """The first day after the signal, with one coin at these prices."""
    tomorrow = _midnight() + timedelta(days=1)
    return {c: _today_candle(tomorrow, k.close, k.close) for c, k in today.items()} | {
        symbol: _today_candle(tomorrow, open_, now)}


def test_a_short_that_waited_is_recommended_when_it_begins(session, params) -> None:
    """Five were waiting on the evening Binance's prices arrived.

    Their first message had no real numbers in it, so the one that says they
    have begun must be as good as a new recommendation.
    """
    p, today, trade, symbol = waiting_short(session, params)
    close = today[symbol].close
    morning = next_morning(today, symbol, close * 0.99, close * 0.98)
    messages = run(session, p, morning, on_futures(morning))[1]
    assert not any(m.startswith("STARTED") for m in messages)
    text = next(m for m in messages if m.startswith(f"PAPER TEST — SHORT {symbol}\n"))

    # What is offered is the price now. What is recorded is the morning's open.
    distance = trade.stop_price - trade.entry_price
    now = close * 0.98 * 1.01
    assert f"BINANCE FUTURES: {symbol}USDT, short (sell first)\nentry   {now:,.4f}" in text
    assert f"stop    {now + distance:,.4f}  (" in text
    assert f"target  {now - 2 * distance:,.4f}  (" in text
    assert trade.entry_price == pytest.approx(close * 0.99 * 0.9995)
    assert (f"entry {format_price(trade.entry_price)}, stop {format_price(trade.stop_price)}, "
            f"target {format_price(trade.target_price)}, size ${trade.size_usd:,.0f}") in text
    assert f"size  {trade.size_usd / 10_000:.0%} of the money you set aside for this." in text
    assert "It began at " in text and "5:30 AM India time." in text
    assert "Short score" in text                              # why it was chosen
    assert "Chosen from the last daily close" not in text     # not true of this price


@pytest.mark.parametrize("now", [1.6, None])
def test_a_trade_that_cannot_be_followed_any_more_is_only_reported(session, params, now) -> None:
    """The price already ran past the stop, or there is no price at all."""
    p, today, trade, symbol = waiting_short(session, params)
    close = today[symbol].close
    morning = next_morning(today, symbol, close, close * (now or 1.0))
    cards = CardWriter(p, source="Kraken", market=on_futures(morning))
    PaperTrader(p, today=morning).update(session)
    assert trade.status == "open"
    price = None if now is None else close * now
    text = cards.for_started(session, trade, symbol, morning[symbol].ts, price)
    assert text.startswith(f"STARTED {symbol} short (paper test)")
    assert "BINANCE" not in text


def test_a_trade_that_began_and_ended_unseen_is_not_recommended(session, params) -> None:
    """After two days without a scan, one update can both open and close it."""
    p, today, trade, symbol = waiting_short(session, params)
    price = today[symbol].close
    trade.entry_price, trade.stop_price, trade.target_price = price, price * 1.1, price * 0.8
    cards = CardWriter(p, source="Kraken", market=on_futures(today))
    for status, start in (("open", "PAPER TEST"), ("closed", "STARTED")):
        trade.status = status
        text = cards.for_started(session, trade, symbol, _midnight(), price)
        assert text.startswith(start), status


def test_the_watchlist_is_never_dressed_up_as_a_recommendation(session, params) -> None:
    """Those coins did not qualify. Binance's prices would make them look as if they had."""
    p, today = falling_market(session, params)
    p.signals.watchlist_min_composite = 0.0
    p.signals.warning = "This rule has been losing."
    messages = run(session, p, today, on_futures(today))[1]
    watched = [m for m in messages if m.startswith("[WATCHLIST]")]
    assert len(watched) == sum("not actionable" in m for m in messages) > 0
    assert not any("BINANCE" in m or "This rule" in m for m in watched)
    # The next message only says that the list is still the same.
    assert f"watchlist: {len(watched)} | " in messages[0]
    again = run(session, p, today, on_futures(today))[1]
    assert f"watchlist: {len(watched)} (unchanged) | " in again[0]
    assert not any(m.startswith("[WATCHLIST]") for m in again)


def test_a_buy_that_binance_futures_does_not_have_says_so(session, params) -> None:
    seed_bull(session)
    p = _live_params(params)
    symbol, close = _best_coin(session, p)
    today = {symbol: _today_candle(_midnight(), close, close)}
    market = BinanceMarket(spot={symbol: Listing(symbol=f"{symbol}USDT", price=close)}, futures={})
    messages = run(session, p, today, market)[1]
    assert "long: none this time." in messages[0]
    assert f"SPOT: buy {symbol}\nentry" in messages[1]
    assert f"BINANCE FUTURES: no trade. Binance has no futures contract for {symbol}." in messages[1]
    assert "not both" not in messages[1]


def test_a_refused_buy_gets_no_offer(session, params) -> None:
    seed_bull(session)
    p = _live_params(params)
    p.risk.max_concurrent_positions = 0
    symbol, close = _best_coin(session, p)
    today = {symbol: _today_candle(_midnight(), close, close)}
    messages = run(session, p, today, on_futures(today))[1]
    assert "long: none this time." in messages[0]
    refused = next(m for m in messages if m.startswith("[NOT TAKEN]"))
    assert "BINANCE" not in refused and "NOT OPENED" in refused


# ---------------------------------------------------------------- the shipped settings and commands


def test_the_shipped_settings_use_binance() -> None:
    shipped = load_parameters().binance
    assert shipped.enabled
    assert shipped.unit_prefixes == BinanceParams().unit_prefixes
    assert shipped.spot_url.startswith("https://") and shipped.futures_url.startswith("https://")
    assert "lost money" in load_parameters().signals.warning


@pytest.mark.parametrize("broken", [False, True])
def test_the_check_command_shows_what_can_be_read(session, params, capsys, monkeypatch, broken):
    import typer

    from alpha_engine.cli import cmd_binance
    from tests.test_paper import _patched_session

    p, today = falling_market(session, params)
    run(session, p, today, on_futures(today))                 # two shorts are now open
    shorted = {t.symbol for t in PaperTrader(p).open_trades(session, Side.SHORT)}
    assert len(shorted) == 2
    pretend = PretendBinance(**({"fapi__v1__exchangeInfo": httpx.Response(451)} if broken else {}))
    offline = httpx.Client(transport=httpx.MockTransport(pretend))
    monkeypatch.setattr("alpha_engine.market_data.binance.httpx.Client", lambda **_: offline)
    with _patched_session(session):
        if broken:
            with pytest.raises(typer.Exit) as caught:
                cmd_binance()
            assert caught.value.exit_code == 1
        else:
            cmd_binance()
    out = capsys.readouterr().out
    assert "spot     OK, 2 coins" in out
    if broken:
        assert "futures  FAILED: it does not serve the place this computer is in (code 451)" in out
    else:
        assert "futures  OK, 4 coins" in out
        assert "BTCUSDT" in out and "+0.030%" in out and "$102.18" in out
        for coin in shorted - {"BTC"}:
            assert f"{coin:<8}no futures contract on Binance" in out
