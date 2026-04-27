# execution/execution_simulator.py
# ─────────────────────────────────────────────────────────────────────────────
# Handles everything that happens AFTER a fill occurs.
#
# When the bid gets hit: we bought stock. Inventory goes up, cash goes down.
# When the ask gets hit: we sold stock. Inventory goes down, cash goes up.
#
# Extensions handled here:
#   - Transaction costs: each fill costs a small fee
#   - Latency: quotes are stale by N time steps (we're quoting old prices)
# ─────────────────────────────────────────────────────────────────────────────

from collections import deque
from config import TRANSACTION_COST, LATENCY_STEPS, Q_MAX


class ExecutionSimulator:
    """
    Manages fills, inventory updates, cash tracking, and execution frictions.

    Parameters
    ----------
    transaction_cost : float
        Cost per fill as a fraction of fill price. Default 0.1%.
    latency_steps : int
        Number of time steps by which quotes are delayed.
        0 = no latency (baseline model).
    use_transaction_costs : bool
        Toggle transaction costs on/off for comparison.
    use_latency : bool
        Toggle latency on/off for comparison.
    """

    def __init__(
        self,
        transaction_cost=TRANSACTION_COST,
        latency_steps=LATENCY_STEPS,
        use_transaction_costs=False,
        use_latency=False,
    ):
        self.transaction_cost = transaction_cost
        self.latency_steps = latency_steps
        self.use_transaction_costs = use_transaction_costs
        self.use_latency = use_latency

        # Quote buffer for latency simulation
        # Stores (bid, ask) pairs — we serve quotes from latency_steps ago
        self.quote_buffer = deque(maxlen=latency_steps + 1)

    def apply_latency(self, bid, ask):
        """
        Apply latency by buffering quotes and serving stale ones.

        If latency is disabled, returns the current quotes immediately.
        If latency is enabled, adds current quotes to buffer and returns
        the quote from `latency_steps` ago.

        Parameters
        ----------
        bid : float
            Current computed bid.
        ask : float
            Current computed ask.

        Returns
        -------
        effective_bid : float
            The bid quote actually seen by the market.
        effective_ask : float
            The ask quote actually seen by the market.
        """
        if not self.use_latency or self.latency_steps == 0:
            return bid, ask

        self.quote_buffer.append((bid, ask))

        if len(self.quote_buffer) < self.latency_steps + 1:
            # Not enough history yet — use current quotes
            return bid, ask

        # Serve the oldest quote in the buffer
        return self.quote_buffer[0]

    def process_fill(self, side, fill_price, inventory, cash):
        """
        Process a fill — update inventory and cash.

        Parameters
        ----------
        side : str
            'bid' if we bought (someone sold to us).
            'ask' if we sold (someone bought from us).
        fill_price : float
            Price at which the fill occurred.
        inventory : float
            Current inventory before fill.
        cash : float
            Current cash before fill.

        Returns
        -------
        new_inventory : float
        new_cash : float
        cost_paid : float
            Transaction cost paid on this fill (0 if disabled).
        """
        cost_paid = 0.0

        if side == 'bid':
            # We bought: inventory up, cash down
            # Check inventory constraint
            if inventory >= Q_MAX:
                return inventory, cash, cost_paid  # Refuse fill at max long

            new_inventory = inventory + 1
            new_cash = cash - fill_price

            if self.use_transaction_costs:
                cost_paid = self.transaction_cost * fill_price
                new_cash -= cost_paid

        elif side == 'ask':
            # We sold: inventory down, cash up
            if inventory <= -Q_MAX:
                return inventory, cash, cost_paid  # Refuse fill at max short

            new_inventory = inventory - 1
            new_cash = cash + fill_price

            if self.use_transaction_costs:
                cost_paid = self.transaction_cost * fill_price
                new_cash -= cost_paid

        else:
            raise ValueError(f"Unknown fill side: {side}")

        return new_inventory, new_cash, cost_paid

    def mark_to_market_pnl(self, cash, inventory, current_price):
        """
        Compute total PnL: cash + mark-to-market value of inventory.

        PnL = cash + inventory * current_price

        This is the true economic value of the portfolio at any point.
        If inventory = +5 and price = $100, that's $500 in stock value.

        Parameters
        ----------
        cash : float
        inventory : float
        current_price : float

        Returns
        -------
        pnl : float
        """
        return cash + inventory * current_price
