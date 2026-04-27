# strategy/as_strategy.py
# ─────────────────────────────────────────────────────────────────────────────
# The heart of the project — implements the Avellaneda-Stoikov (2008) model.
#
# Three equations from the paper drive everything:
#
#   1. Reservation Price:
#      r = S - q * gamma * sigma^2 * (T - t)
#
#      This is the market maker's "true" fair value for the asset,
#      adjusted downward when long (want to sell) and upward when short
#      (want to buy). It's NOT the mid price — it's the mid price corrected
#      for your inventory position.
#
#   2. Optimal Spread:
#      delta* = (1/gamma) * ln(1 + gamma/k) + gamma * sigma^2 * (T - t) / 2
#
#      How wide to make the bid-ask gap. Widens as:
#        - volatility increases (more risk per fill)
#        - time remaining increases (more exposure ahead)
#        - risk aversion increases
#
#   3. Optimal Quotes:
#      bid = r - delta*/2
#      ask = r + delta*/2
#
#      Symmetric around the reservation price, NOT the mid price.
#      This is the key insight: quotes skew automatically with inventory.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
from config import GAMMA, K, SIGMA, T, DT, Q_MAX


class AvellanedaStoikovStrategy:
    """
    Implements the Avellaneda-Stoikov optimal market making model.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient. Controls how aggressively quotes
        skew in response to inventory. Higher gamma = tighter inventory
        control but narrower participation.
    k : float
        Order arrival rate sensitivity. Controls how quickly fill
        probability drops as quotes move away from mid.
    sigma : float
        Volatility estimate. In the baseline model this is fixed.
        In extensions it can be updated dynamically.
    """

    def __init__(self, gamma=GAMMA, k=K, sigma=SIGMA):
        self.gamma = gamma
        self.k = k
        self.sigma = sigma

    def reservation_price(self, S, q, t):
        """
        Compute the reservation price.

        r = S - q * gamma * sigma^2 * (T - t)

        Parameters
        ----------
        S : float
            Current mid price.
        q : float
            Current inventory (positive = long, negative = short).
        t : float
            Current time (0 to T).

        Returns
        -------
        r : float
            Reservation price.

        Intuition
        ---------
        If q > 0 (long): r < S — we value the asset less than mid because
            we already hold too much. Our quotes shift down to attract sellers.
        If q < 0 (short): r > S — we value the asset more than mid because
            we need to buy. Our quotes shift up to attract buyers.
        If q = 0: r = S — no inventory, quotes are symmetric around mid.
        """
        time_remaining = T - t
        return S - q * self.gamma * self.sigma ** 2 * time_remaining

    def optimal_spread(self, t):
        """
        Compute the optimal bid-ask spread.

        delta* = (1/gamma) * ln(1 + gamma/k) + (gamma * sigma^2 * (T-t)) / 2

        Parameters
        ----------
        t : float
            Current time (0 to T).

        Returns
        -------
        spread : float
            Total optimal spread (full width, not half).

        Intuition
        ---------
        The spread has two components:
          - (1/gamma)*ln(1 + gamma/k): the "base" spread from order flow.
            This is constant — it's determined by how sensitive arrivals are
            to your quote distance.
          - gamma*sigma^2*(T-t)/2: the "inventory risk" component.
            This grows with volatility and time remaining. The more uncertain
            the future, the wider you need to quote to protect yourself.
        """
        time_remaining = T - t
        base = (1.0 / self.gamma) * np.log(1.0 + self.gamma / self.k)
        risk = (self.gamma * self.sigma ** 2 * time_remaining) / 2.0
        return base + risk

    def compute_quotes(self, S, q, t):
        """
        Compute optimal bid and ask quotes.

        bid = r - delta*/2
        ask = r + delta*/2

        Parameters
        ----------
        S : float
            Current mid price.
        q : float
            Current inventory.
        t : float
            Current time.

        Returns
        -------
        bid : float
            Optimal bid quote.
        ask : float
            Optimal ask quote.
        r : float
            Reservation price (for logging/analysis).
        spread : float
            Full spread (for logging/analysis).
        """
        r = self.reservation_price(S, q, t)
        spread = self.optimal_spread(t)

        # If at inventory limit, force quotes to reduce position
        if q >= Q_MAX:
            # At max long: only post ask (want to sell), no bid
            ask = r + spread / 2.0
            bid = -np.inf  # Effectively disabled
        elif q <= -Q_MAX:
            # At max short: only post bid (want to buy), no ask
            bid = r - spread / 2.0
            ask = np.inf  # Effectively disabled
        else:
            bid = r - spread / 2.0
            ask = r + spread / 2.0

        return bid, ask, r, spread

    def update_sigma(self, new_sigma):
        """
        Update the volatility estimate dynamically.
        Used in the volatility regime extension.

        Parameters
        ----------
        new_sigma : float
            New volatility estimate.
        """
        self.sigma = new_sigma
