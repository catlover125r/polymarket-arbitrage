"""
Cross-Platform Arbitrage Executor
===================================

Executes two-legged trades across Polymarket and Kalshi simultaneously.

Strategy:
  - Leg A: Buy YES (or NO) on the cheaper platform
  - Leg B: Buy the complementary token on the other platform
  - Together they pay $1.00 at resolution, so cost < $1.00 = guaranteed profit

Execution:
  Both orders are fired in parallel (asyncio.gather) to minimize legging risk.
  If leg B fails after leg A fills, the position is logged for manual review
  (the leg-A position is still directionally profitable if the market resolves
  in the expected direction, but the arb guarantee is lost).
"""

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from core.cross_platform_arb import CrossPlatformOpportunity
from kalshi_client.models import KalshiOrder

logger = logging.getLogger(__name__)


@dataclass
class CrossPlatformTrade:
    """Result of a cross-platform arbitrage execution attempt."""
    opportunity_id: str
    market_pair_id: str

    # Leg A: the "buy" leg (cheaper platform)
    leg_a_platform: str        # "polymarket" or "kalshi"
    leg_a_side: str            # "yes" or "no"
    leg_a_order_id: str = ""
    leg_a_filled: bool = False
    leg_a_price: float = 0.0
    leg_a_size: float = 0.0

    # Leg B: the complementary leg (other platform)
    leg_b_platform: str = ""
    leg_b_side: str = ""
    leg_b_order_id: str = ""
    leg_b_filled: bool = False
    leg_b_price: float = 0.0
    leg_b_size: float = 0.0

    # Outcome
    both_filled: bool = False
    gross_cost: float = 0.0    # Total spent across both legs
    expected_payout: float = 0.0
    expected_profit: float = 0.0
    error: str = ""
    executed_at: datetime = field(default_factory=datetime.utcnow)

    @property
    def status(self) -> str:
        if self.error:
            return "error"
        if self.both_filled:
            return "complete"
        if self.leg_a_filled:
            return "partial"  # Leg A filled, leg B pending/failed
        return "failed"


class CrossPlatformExecutor:
    """
    Executes cross-platform arbitrage opportunities.

    Takes a CrossPlatformOpportunity, determines what to buy on each side,
    and fires both orders simultaneously.
    """

    def __init__(
        self,
        polymarket_client,     # PolymarketClient
        kalshi_client,         # KalshiClient
        dry_run: bool = True,
    ):
        self.polymarket_client = polymarket_client
        self.kalshi_client = kalshi_client
        self.dry_run = dry_run
        self._trades: list[CrossPlatformTrade] = []
        self._partial_positions: list[CrossPlatformTrade] = []

    async def execute(
        self,
        opportunity: CrossPlatformOpportunity,
        size_dollars: float,
    ) -> CrossPlatformTrade:
        """
        Execute a cross-platform arbitrage trade.

        For a given opportunity:
          - buy_platform / token: what to buy and where
          - The other leg is: buy the COMPLEMENT token on sell_platform

        Both legs are submitted in parallel to minimize the time gap.

        Args:
            opportunity: The detected arb opportunity
            size_dollars: Dollar amount to trade (e.g. $50)

        Returns:
            CrossPlatformTrade with full execution details
        """
        opp = opportunity
        pair = opp.market_pair

        # Determine what each leg buys:
        # Leg A: buy `opp.token` on `opp.buy_platform` at buy_price
        # Leg B: buy the COMPLEMENT token on `opp.sell_platform` at (1 - sell_price)
        #
        # Example: buy YES on Polymarket @ 0.45, sell YES on Kalshi @ 0.53
        # → Leg A: buy YES on Polymarket @ 0.45
        # → Leg B: buy NO on Kalshi @ (1 - 0.53) = 0.47
        # Total cost: 0.45 + 0.47 = 0.92, payout: 1.00, profit: 0.08

        complement_token = "no" if opp.token.lower() == "yes" else "yes"
        complement_price = 1.0 - opp.sell_price

        # Number of contracts on Kalshi (each contract costs ~price dollars)
        # On Kalshi, count = number of shares; min price $0.01
        leg_a_contracts = max(1, int(size_dollars / max(opp.buy_price, 0.01)))
        leg_b_contracts = max(1, int(size_dollars / max(complement_price, 0.01)))

        trade = CrossPlatformTrade(
            opportunity_id=opp.opportunity_id,
            market_pair_id=pair.pair_id,
            leg_a_platform=opp.buy_platform,
            leg_a_side=opp.token.lower(),
            leg_b_platform=opp.sell_platform,
            leg_b_side=complement_token,
        )

        logger.info(
            f"Executing cross-platform arb [{opp.opportunity_id}]: "
            f"Buy {opp.token} on {opp.buy_platform} @ {opp.buy_price:.3f} | "
            f"Buy {complement_token.upper()} on {opp.sell_platform} @ {complement_price:.3f} | "
            f"Net edge: {opp.edge_pct:.2%}"
        )

        # Fire both legs in parallel
        leg_a_task = asyncio.create_task(
            self._execute_leg_a(trade, pair, opp, leg_a_contracts, size_dollars)
        )
        leg_b_task = asyncio.create_task(
            self._execute_leg_b(trade, pair, opp, complement_token, complement_price, leg_b_contracts, size_dollars)
        )

        await asyncio.gather(leg_a_task, leg_b_task, return_exceptions=True)

        trade.both_filled = trade.leg_a_filled and trade.leg_b_filled
        trade.gross_cost = trade.leg_a_price * trade.leg_a_size + trade.leg_b_price * trade.leg_b_size
        trade.expected_payout = max(trade.leg_a_size, trade.leg_b_size)
        trade.expected_profit = trade.expected_payout - trade.gross_cost

        if trade.both_filled:
            logger.info(
                f"Cross-platform arb COMPLETE: cost=${trade.gross_cost:.2f}, "
                f"expected profit=${trade.expected_profit:.2f}"
            )
        elif trade.leg_a_filled:
            logger.warning(
                f"Cross-platform arb PARTIAL: Leg A filled, Leg B FAILED. "
                f"Holding {opp.token} position on {opp.buy_platform} — monitor manually."
            )
            self._partial_positions.append(trade)
        else:
            logger.error(f"Cross-platform arb FAILED: neither leg filled.")

        self._trades.append(trade)
        return trade

    async def _execute_leg_a(
        self,
        trade: CrossPlatformTrade,
        pair,
        opp: CrossPlatformOpportunity,
        contracts: int,
        size_dollars: float,
    ) -> None:
        """Execute the buy leg on the cheaper platform."""
        try:
            if opp.buy_platform == "polymarket":
                order = await self._buy_polymarket(
                    market_id=pair.polymarket_id,
                    token=opp.token,
                    price=opp.buy_price,
                    size=size_dollars,
                )
                if order:
                    trade.leg_a_order_id = str(order)
                    trade.leg_a_filled = True
                    trade.leg_a_price = opp.buy_price
                    trade.leg_a_size = size_dollars / opp.buy_price

            elif opp.buy_platform == "kalshi":
                order = await self._buy_kalshi(
                    ticker=pair.kalshi_ticker,
                    side=opp.token.lower(),
                    count=contracts,
                    price=opp.buy_price,
                )
                if order and (order.is_filled or self.dry_run):
                    trade.leg_a_order_id = order.order_id
                    trade.leg_a_filled = True
                    trade.leg_a_price = order.avg_price or opp.buy_price
                    trade.leg_a_size = order.filled_count

        except Exception as e:
            trade.error = f"Leg A error: {e}"
            logger.error(f"Leg A execution error: {e}")

    async def _execute_leg_b(
        self,
        trade: CrossPlatformTrade,
        pair,
        opp: CrossPlatformOpportunity,
        complement_token: str,
        complement_price: float,
        contracts: int,
        size_dollars: float,
    ) -> None:
        """Execute the complementary leg on the other platform."""
        try:
            if opp.sell_platform == "kalshi":
                order = await self._buy_kalshi(
                    ticker=pair.kalshi_ticker,
                    side=complement_token,
                    count=contracts,
                    price=complement_price,
                )
                if order and (order.is_filled or self.dry_run):
                    trade.leg_b_order_id = order.order_id
                    trade.leg_b_filled = True
                    trade.leg_b_price = order.avg_price or complement_price
                    trade.leg_b_size = order.filled_count

            elif opp.sell_platform == "polymarket":
                order = await self._buy_polymarket(
                    market_id=pair.polymarket_id,
                    token=complement_token,
                    price=complement_price,
                    size=size_dollars,
                )
                if order:
                    trade.leg_b_order_id = str(order)
                    trade.leg_b_filled = True
                    trade.leg_b_price = complement_price
                    trade.leg_b_size = size_dollars / max(complement_price, 0.01)

        except Exception as e:
            if not trade.error:
                trade.error = f"Leg B error: {e}"
            logger.error(f"Leg B execution error: {e}")

    async def _buy_polymarket(
        self,
        market_id: str,
        token: str,
        price: float,
        size: float,
    ):
        """Place a market buy order on Polymarket."""
        from polymarket_client.models import OrderSide

        if self.dry_run:
            logger.info(
                f"[DRY RUN] Polymarket: buy {token.upper()} on {market_id} "
                f"@ {price:.3f} size=${size:.2f}"
            )
            return f"dry_poly_{market_id}_{token}"

        side = OrderSide.BUY
        # Use the Polymarket client's order placement
        order_id = await self.polymarket_client.place_market_order(
            market_id=market_id,
            token_id=token.upper(),
            side=side,
            size=size,
            price=price,
        )
        return order_id

    async def _buy_kalshi(
        self,
        ticker: str,
        side: str,
        count: int,
        price: float,
    ) -> Optional[KalshiOrder]:
        """Place a market buy order on Kalshi."""
        price_cents = int(price * 100)
        order = await self.kalshi_client.place_order(
            ticker=ticker,
            side=side,
            action="buy",
            count=count,
            order_type="market",
        )
        return order

    def get_trades(self) -> list[CrossPlatformTrade]:
        """All executed trades."""
        return self._trades.copy()

    def get_partial_positions(self) -> list[CrossPlatformTrade]:
        """Trades where only leg A filled — need monitoring."""
        return self._partial_positions.copy()

    def get_stats(self) -> dict:
        complete = [t for t in self._trades if t.both_filled]
        partial = [t for t in self._trades if t.leg_a_filled and not t.leg_b_filled]
        failed = [t for t in self._trades if not t.leg_a_filled]

        total_profit = sum(t.expected_profit for t in complete)

        return {
            "total_trades": len(self._trades),
            "complete": len(complete),
            "partial": len(partial),
            "failed": len(failed),
            "total_expected_profit": total_profit,
        }
