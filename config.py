# config.py
# ─────────────────────────────────────────────────────────────────────────────
# Central configuration for the Avellaneda-Stoikov market making system.
# All parameters live here. Change them here, everything else updates.
# ─────────────────────────────────────────────────────────────────────────────

# ── Market Parameters ─────────────────────────────────────────────────────────
S0          = 100.0     # Initial stock price
SIGMA       = 2.0      # Volatility (per unit time). Higher = wider spreads
T           = 1.0       # Total trading horizon (1 = full day)
DT          = 0.005     # Time step size (0.005 = 200 steps per day)

# ── AS Model Parameters ───────────────────────────────────────────────────────
GAMMA       = 0.1       # Risk aversion coefficient — matches AS (2008) paper
K           = 1.5       # Order arrival rate sensitivity. Higher = fills drop off faster with distance

# ── Execution Parameters ──────────────────────────────────────────────────────
LAMBDA      = 140.0       # Base order arrival rate (orders per time step)

# ── Inventory Parameters ──────────────────────────────────────────────────────
Q_MAX       = 10        # Maximum inventory allowed (±10 shares)
Q_INIT      = 0         # Starting inventory

# ── Transaction Cost Parameters ───────────────────────────────────────────────
TRANSACTION_COST = 0.001  # Cost per fill as fraction of price (0.1%)

# ── Latency Parameters ────────────────────────────────────────────────────────
LATENCY_STEPS = 3         # Number of time steps quotes are delayed

# ── Volatility Regime Parameters ──────────────────────────────────────────────
SIGMA_LOW   = 1.0      # Low volatility regime
SIGMA_HIGH  = 4.0      # High volatility regime
REGIME_SWITCH_PROB = 0.02  # Probability of switching regime each step

# ── Simulation Parameters ─────────────────────────────────────────────────────
N_SIMULATIONS = 100     # Number of Monte Carlo runs
RANDOM_SEED   = 42      # For reproducibility

# ── Output Paths ──────────────────────────────────────────────────────────────
RESULTS_DIR = "results/"
