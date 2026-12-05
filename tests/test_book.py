from hypothesis import given, strategies as st

from mm.book import OrderBook, Side

OWNERS = ["A", "B", "C"]

op = st.one_of(
    st.tuples(
        st.just("submit"),
        st.sampled_from(OWNERS),
        st.booleans(),            # is_buy
        st.integers(90, 110),     # price
        st.integers(1, 10),       # qty
        st.booleans(),            # rest
    ),
    st.tuples(st.just("cancel_all"), st.sampled_from(OWNERS)),
)
ops = st.lists(op, max_size=150)


def apply(book, o):
    if o[0] == "submit":
        _, owner, is_buy, price, qty, rest = o
        return book.submit(owner, Side.BUY if is_buy else Side.SELL, price, qty, rest)[1]
    book.cancel_all(o[1])
    return []


@given(ops)
def test_book_never_crossed(seq):
    book = OrderBook()
    for o in seq:
        apply(book, o)
        bb, ba = book.best_bid(), book.best_ask()
        if bb is not None and ba is not None:
            assert bb < ba


@given(ops)
def test_quantity_conserved(seq):
    # every submitted unit is filled (counted on both sides), resting, cancelled or discarded
    book = OrderBook()
    for o in seq:
        apply(book, o)
        assert book.submitted_qty == (
            2 * book.filled_qty + book.resting_qty() + book.cancelled_qty + book.discarded_qty
        )


@given(ops)
def test_no_self_trades_and_no_overfill(seq):
    book = OrderBook()
    for o in seq:
        for f in apply(book, o):
            assert f.maker_owner != f.taker_owner
            assert f.qty > 0
        assert all(x.qty > 0 for x in book._orders.values())


@given(ops)
def test_fills_at_maker_price_within_limit(seq):
    book = OrderBook()
    for o in seq:
        fills = apply(book, o)
        if o[0] == "submit":
            _, _, is_buy, price, _, _ = o
            for f in fills:
                assert f.price <= price if is_buy else f.price >= price


def test_price_time_priority():
    book = OrderBook()
    a, _ = book.submit("A", Side.SELL, 100, 5)
    b, _ = book.submit("B", Side.SELL, 100, 5)
    _, fills = book.submit("C", Side.BUY, 100, 7)
    assert [(f.maker_id, f.qty) for f in fills] == [(a, 5), (b, 2)]


def test_better_price_matches_first():
    book = OrderBook()
    book.submit("A", Side.SELL, 101, 5)
    book.submit("B", Side.SELL, 100, 5)
    _, fills = book.submit("C", Side.BUY, 101, 5)
    assert [(f.price, f.maker_owner) for f in fills] == [(100, "B")]


def test_self_trade_cancels_resting_order():
    book = OrderBook()
    book.submit("A", Side.SELL, 100, 5)
    _, fills = book.submit("A", Side.BUY, 100, 3)
    assert fills == []
    assert book.self_trade_cancels == 1
    assert book.best_ask() is None and book.best_bid() == 100


def test_ioc_remainder_never_rests():
    book = OrderBook()
    book.submit("A", Side.SELL, 100, 2)
    _, fills = book.submit("B", Side.BUY, 105, 5, rest=False)
    assert sum(f.qty for f in fills) == 2
    assert book.best_bid() is None
    assert book.discarded_qty == 3


def test_cancel_all_only_touches_owner():
    book = OrderBook()
    book.submit("A", Side.BUY, 99, 1)
    book.submit("A", Side.SELL, 101, 1)
    book.submit("B", Side.BUY, 98, 1)
    assert book.cancel_all("A") == 2
    assert book.best_bid() == 98 and book.best_ask() is None