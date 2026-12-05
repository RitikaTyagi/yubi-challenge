"""Limit order book with price-time priority.

Prices are integer ticks (no floats, so comparisons are exact).
Self-trade prevention: if an incoming order would match a resting order of the
same owner, the resting order is cancelled and matching continues.
"""
from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple


class Side(Enum):
    BUY = 1
    SELL = -1


@dataclass
class Order:
    id: int
    owner: str
    side: Side
    price: int  # integer ticks
    qty: int
    ts: int = 0


@dataclass(frozen=True)
class Fill:
    price: int  # always the resting (maker) order's price
    qty: int
    maker_id: int
    maker_owner: str
    taker_id: int
    taker_owner: str
    taker_side: Side
    ts: int


class OrderBook:
    def __init__(self) -> None:
        self._bids: Dict[int, Deque[Order]] = {}
        self._asks: Dict[int, Deque[Order]] = {}
        self._bid_heap: List[int] = []  # negated prices -> max-heap
        self._ask_heap: List[int] = []
        self._orders: Dict[int, Order] = {}  # resting orders by id
        self._next_id = 1
        self._clock = 0
        # accounting counters (used by the conservation invariant)
        self.submitted_qty = 0
        self.filled_qty = 0
        self.cancelled_qty = 0
        self.discarded_qty = 0  # unfilled remainder of IOC orders
        self.self_trade_cancels = 0

    # ---- queries -------------------------------------------------
    def best_bid(self) -> Optional[int]:
        while self._bid_heap:
            p = -self._bid_heap[0]
            if p in self._bids:
                return p
            heapq.heappop(self._bid_heap)
        return None

    def best_ask(self) -> Optional[int]:
        while self._ask_heap:
            p = self._ask_heap[0]
            if p in self._asks:
                return p
            heapq.heappop(self._ask_heap)
        return None

    def mid(self) -> Optional[float]:
        bb, ba = self.best_bid(), self.best_ask()
        return None if bb is None or ba is None else (bb + ba) / 2

    def resting_qty(self) -> int:
        return sum(o.qty for o in self._orders.values())

    def orders_of(self, owner: str) -> List[Order]:
        return [o for o in self._orders.values() if o.owner == owner]

    def depth(self, n: int = 5) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Top-n price levels as (price, total_qty): bids high->low, asks low->high."""
        bids = sorted(self._bids, reverse=True)[:n]
        asks = sorted(self._asks)[:n]
        return (
            [(p, sum(o.qty for o in self._bids[p])) for p in bids],
            [(p, sum(o.qty for o in self._asks[p])) for p in asks],
        )

    # ---- actions -------------------------------------------------
    def submit(
        self, owner: str, side: Side, price: int, qty: int, rest: bool = True
    ) -> Tuple[int, List[Fill]]:
        """Submit a limit order. Matches while it crosses; if rest is True any
        remainder rests in the book, otherwise it is discarded (IOC / market-like).
        Returns (order_id, fills)."""
        if qty <= 0:
            raise ValueError("qty must be positive")
        oid = self._next_id
        self._next_id += 1
        self._clock += 1
        self.submitted_qty += qty
        order = Order(oid, owner, side, price, qty, self._clock)
        fills: List[Fill] = []
        book = self._asks if side is Side.BUY else self._bids

        while order.qty > 0:
            best = self.best_ask() if side is Side.BUY else self.best_bid()
            if best is None:
                break
            if side is Side.BUY and price < best:
                break
            if side is Side.SELL and price > best:
                break
            level = book[best]
            maker = level[0]
            if maker.owner == owner:  # self-trade prevention: cancel the resting order
                level.popleft()
                del self._orders[maker.id]
                self.cancelled_qty += maker.qty
                self.self_trade_cancels += 1
                if not level:
                    del book[best]
                continue
            traded = min(order.qty, maker.qty)
            order.qty -= traded
            maker.qty -= traded
            self.filled_qty += traded
            fills.append(Fill(best, traded, maker.id, maker.owner, oid, owner, side, self._clock))
            if maker.qty == 0:
                level.popleft()
                del self._orders[maker.id]
                if not level:
                    del book[best]

        if order.qty > 0:
            if rest:
                self._rest(order)
            else:
                self.discarded_qty += order.qty
        return oid, fills

    def cancel(self, order_id: int) -> bool:
        order = self._orders.pop(order_id, None)
        if order is None:
            return False
        book = self._bids if order.side is Side.BUY else self._asks
        level = book[order.price]
        level.remove(order)
        if not level:
            del book[order.price]
        self.cancelled_qty += order.qty
        return True

    def cancel_all(self, owner: str, side: Optional[Side] = None) -> int:
        """Cancel every resting order of owner (optionally only one side)."""
        ids = [o.id for o in self._orders.values()
               if o.owner == owner and (side is None or o.side is side)]
        for oid in ids:
            self.cancel(oid)
        return len(ids)

    def _rest(self, order: Order) -> None:
        if order.side is Side.BUY:
            book, heap, key = self._bids, self._bid_heap, -order.price
        else:
            book, heap, key = self._asks, self._ask_heap, order.price
        if order.price not in book:
            book[order.price] = deque()
            heapq.heappush(heap, key)
        book[order.price].append(order)
        self._orders[order.id] = order