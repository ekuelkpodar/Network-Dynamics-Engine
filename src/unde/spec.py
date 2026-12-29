"""Declarative model specifications.

A :class:`ModelSpec` is data.  It names the engine that executes it and carries
an engine-specific *rule* payload; it contains no simulation loop.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SubstrateKind = Literal["none", "static", "temporal", "multilayer", "higher-order", "adaptive"]
Status = Literal["implemented-verified", "implemented-unverified", "blocked", "not-started"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ParamSpec(_Frozen):
    """One model parameter.

    ``default_origin`` says where the default comes from: ``source`` (taken from
    the source paper, with ``default_reason`` giving the location), ``chosen``
    (picked by the implementers, with the reason), or ``none`` (no default; the
    caller must supply a value).
    """

    name: str
    symbol: str
    meaning: str
    unit: str = ""
    kind: Literal["scalar", "scalar-or-node-vector", "vector", "choice"] = "scalar"
    lower: float | None = None
    upper: float | None = None
    choices: tuple[str, ...] = ()
    default: float | str | tuple[float, ...] | None = None
    default_origin: Literal["source", "chosen", "none"] = "none"
    default_reason: str = ""
    source_symbol: str = ""

    @model_validator(mode="after")
    def _check(self) -> ParamSpec:
        if self.default_origin == "none" and self.default is not None:
            raise ValueError(f"{self.name}: a default needs an origin")
        if self.default_origin != "none":
            if self.default is None:
                raise ValueError(f"{self.name}: origin given without a default")
            if not self.default_reason:
                raise ValueError(f"{self.name}: a default needs a stated reason or location")
        if self.kind == "choice" and not self.choices:
            raise ValueError(f"{self.name}: a choice parameter needs choices")
        return self


class SourceRef(_Frozen):
    """Where the implementation comes from and how much of it was read."""

    registry_source: str
    implemented_from: str
    url: str
    read: Literal["full", "sections"]
    locations: str
    substitute: bool = False
    notes: str = ""


# ---------------------------------------------------------------- E1 rules
class Spontaneous(_Frozen):
    """A node in ``src`` moves to ``dst`` at a constant rate."""

    src: str
    dst: str
    rate: str


class Contact(_Frozen):
    """A node in ``src`` moves to ``dst`` at ``rate`` per in-neighbour in state ``by``."""

    src: str
    dst: str
    by: str
    rate: str


class CompartmentalRule(_Frozen):
    """Continuous-time Markov compartmental dynamics on node states (engine E1).

    A transition's ``rate`` names a parameter, or a product of parameters
    written ``"a*b"``.  The initial nodes are put in ``seed_state``; when
    ``seed_states`` is given (it must start with ``seed_state``) they take
    those states in turn instead: the first initial node the first state, the
    second the second, and so on round the list.
    """

    kind: Literal["compartmental"] = "compartmental"
    states: tuple[str, ...]
    transitions: tuple[Spontaneous | Contact, ...]
    seed_state: str
    activation_state: str
    seed_states: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> CompartmentalRule:
        known = set(self.states)
        for t in self.transitions:
            used = {t.src, t.dst} | ({t.by} if isinstance(t, Contact) else set())
            if not used <= known:
                raise ValueError(f"transition uses unknown state: {sorted(used - known)}")
            if t.src == t.dst:
                raise ValueError("a transition must change the state")
        if {self.seed_state, self.activation_state} - known:
            raise ValueError("seed_state and activation_state must be states")
        if self.seed_states:
            if self.seed_states[0] != self.seed_state or set(self.seed_states) - known:
                raise ValueError("seed_states must be states and start with seed_state")
            if self.states[0] in self.seed_states:
                raise ValueError("the first state is the state of the nodes that are not seeded")
        return self


# ---------------------------------------------------------------- E2 rules
class ActivationRule(_Frozen):
    """Monotone activation in discrete rounds (engine E2).

    ``edge-probability``: a newly active node gets one chance to activate each
    inactive out-neighbour, succeeding with probability ``probability``.

    ``threshold``: a node activates once the influence of its active
    in-neighbours is at least its threshold.  Influence is either the fraction
    of in-neighbours that are active (``inverse-in-degree``) or the sum of
    in-edge weights (``edge-weight``), fixed by the spec or selected by the
    choice parameter ``influence_param``.  For ``edge-probability`` the choice
    parameter ``probability_source_param`` selects a uniform probability or
    the edge weights.  Thresholds are drawn uniformly on [0, 1]
    per node per realisation (``uniform01``) or given by a parameter.  With
    ``threshold_denominator_param`` the threshold of a node is the ratio of two
    parameters, ``threshold_param / threshold_denominator_param`` (each one
    number or one per node); a ratio above 1 means the node never activates.
    A node whose influence equals such a ratio exactly activates, unless the
    choice parameter ``threshold_tie_param`` is given and has a value other
    than ``threshold_tie_activates``.
    With ``threshold_counts`` the threshold parameter is the number of active
    in-neighbours a node needs, whatever its degree.

    ``edge-weight-cutoff``: a newly active node activates every inactive
    out-neighbour it is linked to with a weight strictly greater than the
    parameter ``cutoff``; nothing is random.  ``default_steps`` is the number
    of rounds of a run that gives no limit of its own.
    """

    kind: Literal["activation"] = "activation"
    mechanism: Literal["edge-probability", "threshold", "edge-weight-cutoff"]
    cutoff: str | None = None
    default_steps: int | None = None
    probability: str | None = None
    influence: Literal["inverse-in-degree", "edge-weight", "parameter"] | None = None
    influence_param: str | None = None
    probability_source_param: str | None = None
    thresholds: Literal["uniform01", "parameter"] | None = None
    threshold_param: str | None = None
    threshold_denominator_param: str | None = None
    threshold_tie_param: str | None = None
    threshold_tie_activates: str = "activates"
    #: topic-aware rules (Barbieri, Bonchi, Manco 2013): the names of the vector
    #: parameters holding the item's topic distribution and the strength of
    #: every topic.  When set, the probability (``edge-probability``) or the
    #: influence weight (``threshold``) of a link is the average over the topics
    #: of its topic-wise values, weighted by the item's topic distribution; see
    #: :mod:`unde.engines.e2_topics`.
    topic_mix: str | None = None
    topic_strength: str | None = None
    #: thresholds given as a number of active in-neighbours (a whole number of
    #: at least 1) instead of a share of them; with ``inverse-in-degree``
    #: influence and parameter thresholds only
    threshold_counts: bool = False
    #: name of a choice parameter; when its value is ``seed_neighbours_value``
    #: every initially chosen node is activated together with all the nodes it
    #: has a link to
    seed_neighbours_param: str | None = None
    seed_neighbours_value: str = "node-and-neighbours"

    @model_validator(mode="after")
    def _check(self) -> ActivationRule:
        if self.threshold_counts and (self.mechanism != "threshold" or self.influence != "inverse-in-degree"
                                      or self.thresholds != "parameter"
                                      or self.threshold_denominator_param is not None):
            raise ValueError("count thresholds need the threshold mechanism with inverse-in-degree "
                             "influence and a threshold parameter without a denominator")
        if (self.topic_mix is None) != (self.topic_strength is None):
            raise ValueError("a topic-aware rule names both topic_mix and topic_strength")
        if self.topic_mix is not None and self.mechanism == "edge-weight-cutoff":
            raise ValueError("topic-aware rules are defined for edge-probability and threshold")
        if self.mechanism == "edge-weight-cutoff":
            if self.cutoff is None:
                raise ValueError("edge-weight-cutoff needs a cutoff parameter")
        elif self.mechanism == "edge-probability":
            if self.probability is None:
                raise ValueError("edge-probability needs a probability parameter")
        else:
            if self.influence is None or self.thresholds is None:
                raise ValueError("threshold mechanism needs influence and thresholds")
            if self.thresholds == "parameter" and self.threshold_param is None:
                raise ValueError("parameter thresholds need threshold_param")
        if self.threshold_denominator_param is not None and self.thresholds != "parameter":
            raise ValueError("a threshold denominator needs parameter thresholds")
        if self.threshold_tie_param is not None and self.threshold_denominator_param is None:
            raise ValueError("a tie rule is defined for thresholds given as a ratio")
        return self


# ---------------------------------------------------------------- E3 rules
class LinearRule(_Frozen):
    """Linear dynamics of a node vector (engine E3).

    ``operator`` names a matrix M built from the graph (A is the adjacency
    matrix with A[i, j] the weight of edge i -> j, D the diagonal of
    out-strengths):

    * ``T-left``      x <- x T, with T = D^-1 A; stored as M = T^T (column-stochastic).
    * ``W-row``       x <- W x, with W = D^-1 A (row-stochastic).
    * ``W-sym``       x <- W x, with W = D^-1/2 A D^-1/2.
    * ``L-left``      x <- x L, with L = D - A; stored as M = L^T.
    * ``A-left``      x <- x A; stored as M = A^T (the adjacency matrix itself).
    * ``holdings``    a two-sided graph of holders and things held: every edge
      i -> k of weight h says that holder i has the amount h of k.  A node has
      outgoing edges (a holder) or incoming edges (a thing held), not both.
      One iteration takes the holders' values r to
      f_k = impact_k * sum_i h_ik * leverage_i * r_i on the things held and to
      r_i = sum_k (h_ik / a_i) f_k on the holders, a_i being the out-strength
      of i.  ``leverage`` and ``impact`` name per-node parameters.  The start
      vector e is first turned into r_i = e_i + sum_k (h_ik / a_i) e_k.
    * ``parameter``   one of T-left, W-row and W-sym, selected by the choice
      parameter ``operator_param`` (``random-walk`` = T-left, ``row`` = W-row,
      ``symmetric`` = W-sym).

    ``mode``:

    * ``iterate``  x(n+1) = gain * M x(n) + source_gain * x(0)
    * ``flow``     dx/dt = -rate * M x
    * ``walker``   sample one walker moving with T (restart to its start node
      with probability ``restart``, if given)

    ``gain`` and ``source_gain`` are a number, a parameter name, or
    ``"1-<parameter>"``.

    ``growth`` reverses the sign of a flow: dx/dt = +rate * M x.  ``horizon`` is
    the time at which a flow ends when the run gives no ``max_time`` (a flow
    without a horizon has no natural end).

    ``reweight`` replaces the graph by a derived weighted graph before the
    operator is built or the walker sampled:

    * ``leading-eigenvector``  each edge i-j gets weight psi_i psi_j, with psi
      the eigenvector of the largest eigenvalue of A; the walk with T = D^-1 A
      on these weights has T_ij = A_ij psi_j / (lambda psi_i).
    * ``distance-power``  every pair i != j gets weight d_ij^-a, with d_ij the
      shortest-path distance and a the parameter named by ``reweight_param``.
    * ``fractional-laplacian``  every pair i != j gets weight -(L^g)_ij, with
      L = D - A the Laplacian matrix and g (0 < g <= 1) the parameter named by
      ``reweight_param``; the Laplacian of these weights is L^g.

    ``simple_graph`` restricts the rule to undirected, unweighted graphs.

    ``default_steps`` is the number of iterations of an ``iterate`` run that
    gives no step limit (without it the engine's general limit applies).

    ``no_return`` makes the walk non-backtracking: a walker that came from u to
    v moves on to a neighbour of v other than u, all equally likely (any
    neighbour at its first step).  The ``walker`` mode samples it; the
    ``iterate`` mode follows the probability of every directed link (the state
    of the chain is the link last used) and reports the probability of every
    node.  Needs an undirected, unweighted graph in which every node has at
    least two neighbours; ``operator`` must be ``T-left``.

    ``coherent`` turns a ``flow`` into the evolution of complex amplitudes,
    d psi/dt = -i * rate * M psi, started with amplitude 1 on one node; the
    values reported are the probabilities |psi|^2.  Needs a symmetric M (an
    undirected graph).

    ``nonnegative_weights`` refuses a graph with a negative link weight.
    """

    kind: Literal["linear"] = "linear"
    operator: Literal["T-left", "W-row", "W-sym", "L-left", "A-left", "parameter", "holdings"]
    operator_param: str | None = None
    mode: Literal["iterate", "flow", "walker"]
    gain: str = "1"
    source_gain: str = "0"
    rate: str | None = None
    restart: str | None = None
    conserves_sum: bool = False
    growth: bool = False
    horizon: float | None = None
    reweight: Literal["none", "leading-eigenvector", "distance-power",
                      "fractional-laplacian"] = "none"
    reweight_param: str | None = None
    simple_graph: bool = False
    leverage: str | None = None
    impact: str | None = None
    default_steps: int | None = None
    no_return: bool = False
    coherent: bool = False
    nonnegative_weights: bool = False


# ---------------------------------------------------------------- E4 rules
class OdeRule(_Frozen):
    """A system of ordinary differential equations (engine E4).

    ``system`` names a right-hand side registered in the engine:

    * ``bass``  dF/dT = (p + q F)(1 - F), F(0) = 0, for the fraction F of the
      eventual ``m`` buyers who have bought by time T.
    * ``kuramoto``  one phase per node of a static graph,
      d theta_i / dt = omega_i + k sum_j A_ij sin(theta_j - theta_i), with k the
      coupling divided by 1, the number of nodes or the mean degree.
    * ``swing``  a phase and a velocity per node of a static graph,
      d2 theta_i / dt2 = P_i - alpha_i d theta_i / dt + K sum_j A_ij sin(theta_j - theta_i),
      with the power P_i of one node lowered by a fixed amount during one
      interval of time (Filatrella, Nielsen, Pedersen 2008, Eqs. 16, 20-21).
    * ``replicator``  no network; shares s_i of n strategies with payoff matrix A,
      d s_i / dt = s_i [(A s)_i - s A s] (Taylor and Jonker 1978, Eq. 2 for a
      linear game).
    * ``wilson-cowan``  no network; the activities E and I of an excitatory and an
      inhibitory population, tau_e dE/dt = -E + (k_e - r_e E) S_e(c1 E - c2 I + P),
      tau_i dI/dt = -I + (k_i - r_i I) S_i(c3 E - c4 I + Q) (Wilson and Cowan
      1972, Eqs. 11, 12 and 15).
    * ``morris-lecar``  no network; the potential V of one patch of membrane with
      a calcium and a potassium conductance, C dV/dt = I - g_L (V - V_L)
      - g_Ca M (V - V_Ca) - g_K N (V - V_K), with the fractions M and N of open
      channels relaxing to their steady values (Morris and Lecar 1981, Eqs. 1-2),
      or with M at its steady value (their Eq. 9).
    * ``hodgkin-huxley``  no network; the potential V of one patch of membrane
      with a sodium, a potassium and a leak conductance and the variables m, h, n
      (Hodgkin and Huxley 1952, Eq. 26 and its subsidiary equations).
    * ``gompertz``  no network; the number L of persons living at age x, with a
      death rate per person that grows geometrically with age,
      dL/dx = -a q^x L, whose solution is L = d g^(q^x) (Gompertz 1825, Art. 5).
    * ``bouchaud-mezard``  one wealth W_i per node of a static graph,
      dW_i/dt = eta_i(t) W_i + sum_j J_ij W_j - sum_j J_ji W_i, with eta_i a
      Gaussian white noise of mean m and variance 2 sigma^2, in the Stratonovich
      sense (Bouchaud and Mezard 2000, Eq. 2).  A stochastic equation: integrated
      with a fixed step by the scheme of ``unde.engines.sde``.
    * ``car-following``  no network; vehicles in a single lane, each with a
      position x and a speed v, dv/dt = a [1 - (v/v0)^delta - (s*/s)^2], where s
      is the gap to the vehicle in front and s* = s0 + s1 sqrt(v/v0) + T v
      + v dv / (2 sqrt(a b)) the gap the driver wants, dv being the rate of
      approach (Treiber, Hennecke, Helbing 2000, Eqs. 6-7).
    * ``qif-network``  no network of links: N quadratic integrate-and-fire neurons,
      dV_j/dt = V_j^2 + eta_j + J s(t) + I(t), each reset from +infinity to
      -infinity when it fires, all driven by the mean synaptic activation s
      (Montbrio, Pazo, Roxin 2015, Eqs. 1-3), integrated with the fixed-step
      scheme of their Appendix A.
    * ``qif-rate``  no network; the firing rate r and mean membrane potential v of
      that population in the limit of infinitely many neurons,
      dr/dt = Delta/pi + 2 r v, dv/dt = v^2 + eta + J r + I(t) - pi^2 r^2
      (their Eq. 12).
    * ``ross-macdonald``  no network; the share x of humans infected and the share
      z of mosquitoes infectious, dx/dt = m a b z (1 - x) - r x with one of three
      mosquito equations (Smith et al. 2012, Box 7).
    * ``vaccination-sir``  no network; susceptible and infectious shares with a
      share p of newborns vaccinated, dS/dt = f (1 - p) - R0 (1 + f) S I - f S,
      dI/dt = R0 (1 + f) S I - (1 + f) I (Bauch and Earn 2004, Eqs. 10-11).
    * ``kinase-cascade``  no network; the 22 species of a three-tier kinase
      cascade with mass-action enzyme reactions (Huang and Ferrell 1996, Eqs. 1-28).
    * ``attention-competition``  no network; N topics with content volume L_i and
      memory Y_i, dL_i/dt = r_p L_i (1 - (r_c/K) Y_i - c sum_{j != i} L_j),
      dY_i/dt = L_i - alpha Y_i (Lorenz-Spreen et al. 2019, Eqs. 1-3).
    * ``fire-diffuse-fire``  no network; release sites on a line in a medium in
      which calcium diffuses, each releasing a fixed amount once when the
      concentration at it reaches a threshold (Dawson, Keizer, Pearson 1999, Eq. 9).
      Advanced from firing to firing with the exact solution between firings.
    * ``lateral-inhibition``  two levels per node of a static graph, Notch activity
      n_i and Delta activity d_i, dn_i/dt = f(mean of d over the neighbours) - n_i,
      dd_i/dt = v (g(n_i) - d_i), with f(x) = x^k / (a + x^k) and
      g(x) = 1 / (1 + b x^h) (Collier, Monk, Maini, Lewis 1996, Eqs. 2 and 4).
    * ``log-periodic``  no network; one quantity y (a price or its logarithm)
      before a critical time t_c, dy/dt = -(t_c - t)^(m - 1) [B m + C (m cos u
      - omega sin u)] with u = omega ln(t_c - t) + phi, whose solution is
      y = A + B (t_c - t)^m + C (t_c - t)^m cos u (Johansen, Ledoit, Sornette
      2000, Eqs. 3, 17 and 18).
    * ``epileptor``  no network; five variables (x1, y1), z and (x2, y2) on three
      time scales that produce seizure-like events, with an optional white noise
      on the two fast pairs (Jirsa, Stacey, Quilichini, Ivanov, Bernard 2014,
      section 'The Epileptor'; the equations are in ``unde.engines.e4_seizure``).
    * ``interface-growth``  no network; the height h of an interface above the
      sites of a ring, dh/dt = nu h'' + (lambda/2) (h')^2 + eta, with eta a
      Gaussian white noise of strength 2D (Kardar, Parisi, Zhang 1986, Eq. 1,
      in one dimension), the derivatives replaced by differences between
      neighbouring sites.  A stochastic equation: integrated with a fixed step
      by the scheme of ``unde.engines.sde``.
    * ``lorenz96``  no network of links; J variables at sites around a circle,
      dX_j/dt = (X_{j+1} - X_{j-2}) X_{j-1} - X_j + F (Lorenz and Emanuel 1998,
      Eq. 1).
    * ``stommel``  no network; salinity x and temperature y of one of two vessels
      that exchange water at the rate |f|, dy/dtau = 1 - y - |f| y,
      dx/dtau = delta (1 - x) - |f| x, lambda f = -y + R x (Stommel 1961).
    * ``izhikevich-network``  no network to give: excitatory and inhibitory
      neurons with dv/dt = 0.04 v^2 + 5 v + 140 - u + I, du/dt = a (b v - u) and
      the reset v <- c, u <- u + d at v = 30 mV, every neuron coupled to every
      neuron by random weights, advanced with the fixed 1 ms scheme of the
      source's program (Izhikevich 2003, Eqs. 1-3 and Section IV).
    * ``seiz``  no network; susceptible, exposed, infected and skeptic numbers of
      a mixed population (Jin, Dougherty, Saraf, Cao, Ramakrishnan 2013, Eq. 2).
    * ``rate-control-primal``  a network of routes and resources; the rate of a
      route rises in proportion to what its user pays and falls in proportion
      to the congestion prices of its resources,
      dx_r/dt = kappa (w_r - x_r sum_{j in r} p_j(load_j)) (Kelly, Maulloo and
      Tan 1998, Eqs. 5-6).
    * ``rate-control-dual``  the same network; the price of a resource follows
      its excess load, dmu_j/dt = kappa (load_j - q_j(mu_j)), with rates
      x_r = w_r / sum_{k in r} mu_k (the same source, Eqs. 9-10).
    * ``replicator-mutator``  no network; shares x_i of n types,
      dx_i/dt = sum_j x_j f_j Q_ji - phi x_i with f = F x, F = (a + a^T)/2 and
      phi = x . f (Nowak, Komarova, Niyogi 2001, Eq. 1); the matrix Q is built
      in ``unde.engines.e4_mutation`` from the parameter ``learning``.
    * ``repressilator``  no network; three genes in a ring, each repressing the
      next: dm_i/dt = -m_i + alpha / (1 + p_j^n) + alpha0, dp_i/dt = -beta (p_i - m_i)
      (Elowitz and Leibler 2000, Box 1).
    * ``synfire-chain``  no network; groups of leaky integrate-and-fire neurons
      in a row with background input, started by a pulse packet (Diesmann,
      Gewaltig and Aertsen 1999); advanced in ``unde.engines.e4_circuits``.
    * ``language-competition``  no network; the share x speaking one of two
      languages, dx/dt = (1 - x) c x^a s - x c (1 - x)^a (1 - s) (Abrams and
      Strogatz 2003, Eq. 1).
    * ``siwr``  no network; the SIR model with a water compartment w,
      ds/dt = mu - beta_W w s - beta_I s i - mu s, di/dt = beta_W w s + beta_I s i
      - (gamma + mu) i, dw/dt = xi (i - w) (Tien and Earn 2010, Eq. 2).
    * ``mutualistic-network``  one abundance per node of a two-sided static
      graph of plants and animals, with competition inside a group and a
      saturating benefit from the linked species of the other group (Bastolla
      et al. 2009, Eq. 7; the equations are in ``unde.engines.e4_ecology``).
    * ``pulse-coupled``  no network; identical oscillators whose state rises
      along a concave curve to a threshold, fires and pulls all the others up
      by a fixed amount, advanced exactly from firing to firing (Mirollo and
      Strogatz 1990; ``unde.engines.e4_neurons2``).
    * ``balanced-binary``  no network to give: excitatory and inhibitory
      two-state units with sparse random strong connections drawn inside,
      updated one at a time in random order (van Vreeswijk and Sompolinsky
      1996).
    * ``lif-network``  no network to give: leaky integrate-and-fire neurons
      with instantaneous pulses, a transmission delay, random wiring with a
      fixed number of inputs and independent Poisson external input, advanced
      exactly from pulse to pulse (Brunel 2000, model A).
    * ``random-community``  one disturbance per node of a static graph,
      dx/dt = (B - I) x, where b_jk is a random number of mean zero and mean
      square alpha^2 for every link from k to j, drawn once per realisation
      (May 1972, Eqs. 1-2; ``unde.engines.e4_foodwebs``).
    * ``frenkel-kontorova``  no network to give: a closed chain of atoms in a
      sinusoidal substrate potential, joined by harmonic springs,
      d2u_n/dt2 + eta du_n/dt + sin u_n - g (u_(n+1) + u_(n-1) - 2 u_n) = 0
      (Braun and Kivshar 1998, Eqs. 2.13, 2.15 and 5.7; ``unde.engines.e4_chains``).
    * ``stuart-landau``  no network to give: N limit-cycle oscillators z_j in the
      complex plane, each coupled equally to all the others,
      dz_j/dt = (1 - |z_j|^2 + i omega_j) z_j + (K/N) sum_i (z_i - z_j), with
      natural frequencies at the quantiles of a distribution (Matthews, Mirollo
      and Strogatz 1991, Eq. 2.2 and Table 1).
    * ``morphogens``  the concentrations X_i, Y_i of two substances in every node
      (cell) of a static graph, dX_i/dt = f(X_i, Y_i) + mu sum_j A_ij (X_j - X_i),
      dY_i/dt = g(X_i, Y_i) + nu sum_j A_ij (Y_j - Y_i), never negative (Turing
      1952, Eq. 6.1 and the reaction systems of Secs. 6 and 10;
      ``unde.engines.e4_lattices``).
    * ``two-factor-worm``  no network; hosts that are susceptible, infectious,
      removed after infection (R) or removed while susceptible (Q), with an
      infection rate that falls as the infectious hosts grow,
      beta(t) = beta0 (1 - I/N)^eta, dR/dt = gamma I, dQ/dt = mu S (I + R)
      (Zou, Gong and Towsley 2002, Eq. 17; ``unde.engines.e4_worm``).
    * ``patch-occupancy``  no network; the number N of local populations among
      T sites, dN/dt = m N (1 - N/T) - E N (Levins 1969, Eq. 1).
    * ``macroparasite``  no network; hosts H and parasites P of a mixed
      population, the hosts dying faster the more parasites they carry
      (Anderson and May 1978, Eqs. 7-8, 18-20; ``unde.engines.e4_ecology2``).
    """

    kind: Literal["ode"] = "ode"
    system: Literal["bass", "kuramoto", "swing", "replicator", "wilson-cowan", "morris-lecar",
                    "hodgkin-huxley", "gompertz", "bouchaud-mezard", "car-following",
                    "qif-network", "qif-rate",
                    "ross-macdonald", "vaccination-sir", "kinase-cascade",
                    "multi-strain",
                    "attention-competition",
                    "fire-diffuse-fire",
                    "lateral-inhibition",
                    "log-periodic",
                    "epileptor",
                    "interface-growth",
                    "lorenz96", "stommel",
                    "izhikevich-network", "seiz",
                    "rate-control-primal", "rate-control-dual",
                    "replicator-mutator",
                    "repressilator", "synfire-chain",
                    "language-competition", "siwr", "mutualistic-network",
                    "pulse-coupled", "balanced-binary", "lif-network",
                    "random-community",
                    "frenkel-kontorova",
                    "stuart-landau",
                    "morphogens",
                    "two-factor-worm",
                    "patch-occupancy", "macroparasite"]
    variables: tuple[str, ...]


class TemporalOdeRule(_Frozen):
    """Differential equations for node values on a network that is redrawn at
    every time step, possibly depending on the values themselves (engine E4).

    * ``radicalization``  dx_i/dt = -x_i + K sum_j A_ij(t) tanh(alpha x_j), where
      A_ij(t) = 1 when node i receives input from node j during the step.  The
      contacts come from an activity-driven network: an active node i contacts
      ``m`` others, choosing j with probability proportional to
      |x_i - x_j|^-beta; each contact carries input from i to j, and with
      probability r also from j to i (Baumann et al. 2020, Eqs. 1-2).
    """

    kind: Literal["temporal-ode"] = "temporal-ode"
    system: Literal["radicalization"]


# ---------------------------------------------------------------- E5 rules
class PointProcessRule(_Frozen):
    """A self-exciting point process simulated event by event (engine E5).

    * ``hawkesn``  intensity (1 - N_t / N) [mu + sum_j kappa theta exp(-theta (t - t_j))]
      over earlier events j, where N_t counts the events so far.
    * ``hawkes``  one stream, or one stream per node of a static graph: the
      intensity of stream i is lam_i + sum over earlier events (of stream j at
      time s) of a_ij exp(-beta (t - s)), with a_ii = alpha and a_ij =
      alpha_cross times the weight of edge i-j.
    """

    kind: Literal["point-process"] = "point-process"
    process: Literal["hawkesn", "hawkes"]


# ---------------------------------------------------------------- E6 rules
class BranchingRule(_Frozen):
    """A branching process in generations (engine E6): every individual of a
    generation independently has k offspring with probability ``offspring[k]``."""

    kind: Literal["branching"] = "branching"
    offspring: str


# ---------------------------------------------------------------- E7 rules
class LoadRule(_Frozen):
    """Load redistribution after failures (engine E7).

    * ``shortest-path``  a node's load is the number of shortest paths through
      it; its capacity is (1 + tolerance) times its initial load; nodes whose
      load exceeds their capacity are removed and loads are recomputed.
    """

    kind: Literal["load"] = "load"
    load: Literal["shortest-path"]
    tolerance: str


class SandpileRule(_Frozen):
    """A threshold toppling automaton on an open square lattice (engine E7).

    A site whose integer variable exceeds ``threshold`` loses 4 units and each of
    its nearest neighbours gains one; units sent over the edge of the lattice are
    lost.  A run prepares an array (random values up to ``initial_excess`` above
    the threshold, relaxed), adds one unit at one site and relaxes again.
    ``piles`` is the number of prepared arrays a run can draw and ``pile_seed``
    fixes them.  Each field names a parameter.
    """

    kind: Literal["sandpile"] = "sandpile"
    threshold: str
    initial_excess: str
    piles: str
    pile_seed: str


class ThresholdReleaseRule(_Frozen):
    """A slowly driven threshold automaton with a continuous variable and a
    partial, non-conservative release (engine E7; an open square lattice).

    Every site carries a real number F.  All sites are raised by the same
    amount until the largest reaches ``threshold``.  A site with
    F >= ``threshold`` is set to 0 and each of its nearest neighbours gains
    ``alpha`` times the value it had; what is sent over the edge of the lattice
    is lost.  This is repeated, all such sites at once, until no site is at the
    threshold; then the drive resumes.  One step of a run is one such event.
    ``warmup`` is the number of events carried out before the run is recorded.
    Each field names a parameter.
    """

    kind: Literal["threshold-release"] = "threshold-release"
    alpha: str
    threshold: str
    warmup: str


# ---------------------------------------------------------------- E10 rules
class StructuralRule(_Frozen):
    """A structural process: what remains connected after removals (engine E10).

    * ``site-percolation``    keep each node with probability ``occupation``
    * ``bond-percolation``    keep each edge with probability ``occupation``
    * ``k-core``              keep each node with probability ``occupation``, then
      repeatedly remove nodes with fewer than ``k`` remaining neighbours
    * ``mutual-percolation``  two layers whose nodes depend on each other one to
      one; keep each node with probability ``occupation``, then alternately cut,
      in each layer, the edges that join different clusters of the other layer
    * ``leaf-removal``        no random removal (``occupation`` is not used): repeatedly
      remove a node with exactly one neighbour together with that neighbour, then
      drop the nodes left without neighbours; what remains is the core
    * ``limited-path``        keep each edge with probability ``occupation``; from
      each of ``origins`` nodes drawn from the largest remaining cluster, count the
      nodes whose distance along kept edges is at most ``stretch`` times their
      distance in the intact network
    """

    kind: Literal["structural"] = "structural"
    process: Literal["site-percolation", "bond-percolation", "k-core", "mutual-percolation",
                     "leaf-removal", "limited-path"]
    occupation: str | None = None
    k: str | None = None
    #: limited-path only: parameters holding the length factor and the number of origins
    stretch: str | None = None
    origins: str | None = None

    @model_validator(mode="after")
    def _check(self) -> StructuralRule:
        if (self.occupation is None) != (self.process == "leaf-removal"):
            raise ValueError(f"{self.process}: occupation is needed by every process except leaf-removal")
        if (self.process == "limited-path") != (self.stretch is not None and self.origins is not None):
            raise ValueError("stretch and origins are needed by limited-path and by no other process")
        return self


class DirectedPercolationRule(_Frozen):
    """Percolation along the arrows of a directed graph (engine E10).

    Every element (``bond``: arc, ``site``: node) is open with probability
    ``occupation``, independently.  Starting from the initial nodes, a node is
    reached if an arc leads to it from a reached node and the arc (bond version)
    or the node itself (site version) is open.  Stage t reaches the nodes that
    are t arcs away along open paths.
    """

    kind: Literal["directed-percolation"] = "directed-percolation"
    element: Literal["bond", "site"]
    occupation: str


class InvasionRule(_Frozen):
    """Invasion percolation: growth at the point of least resistance (engine E10).

    Every element (``site``: node, ``bond``: edge) carries an independent uniform
    random number.  The invader starts on the initial nodes and at each step
    takes the element with the smallest number on its boundary.  ``sink`` names
    the parameter listing the nodes through which the displaced defender
    leaves, ``stop_at`` the parameter choosing where the run ends and
    ``trapping`` the parameter that switches on the rule that defender nodes
    cut off from the sink can no longer be invaded.
    """

    kind: Literal["invasion"] = "invasion"
    element: Literal["site", "bond"]
    sink: str
    stop_at: str
    trapping: str


class ExtinctionRule(_Frozen):
    """Removal of nodes one at a time from a directed network of dependence,
    each followed by the loss of every node left without support (engine E10).

    An arc u -> v means that v lives on u.  A node that has at least one
    supporter in the intact network disappears as soon as all its supporters
    are gone (a secondary loss); nodes without supporters can only be removed
    directly.  ``order`` names the choice parameter that selects which node is
    removed next, ``level`` the parameter holding the share of nodes lost
    (removed or secondary) at which the number of removals is recorded.
    """

    kind: Literal["co-extinction"] = "co-extinction"
    order: str
    level: str


class ClusterDemandRule(_Frozen):
    """Clusters of a random graph that act as one (engine E10, no input network).

    In every period a new random graph on ``agents`` nodes is drawn, each pair
    linked with probability ``coordination`` / ``agents``.  Each connected
    cluster, independently, takes the value +1 or -1 with probability a each
    and 0 otherwise, a = ``orders`` / (2 ``agents``); the period's aggregate is
    the sum of cluster size times value, and the recorded variable moves by
    the aggregate divided by ``depth``.
    """

    kind: Literal["cluster-demand"] = "cluster-demand"
    agents: str
    coordination: str
    orders: str
    depth: str


# ------------------------------------------------- E1 rules: group updates
class GroupUpdateRule(_Frozen):
    """All members of a group update together (engine E1, on a hypergraph
    in which every node belongs to exactly one hyperedge).

    * ``majority``  one step: the opinions are shuffled uniformly at random over
      the nodes, then all members of every hyperedge take the opinion held by
      more than half of them; in a hyperedge split exactly in half all take
      ``tie``.  All hyperedges update at the same time.

    ``states`` are the two opinions; the initially chosen nodes hold ``states[1]``.
    """

    kind: Literal["group-update"] = "group-update"
    update: Literal["majority"]
    states: tuple[str, str]
    tie: str

    @model_validator(mode="after")
    def _check(self) -> GroupUpdateRule:
        if self.states[0] == self.states[1] or self.tie not in self.states:
            raise ValueError("needs two different states, and tie must be one of them")
        return self


# ---------------------------------------------- E1 rules: pair influence
class PairInfluenceRule(_Frozen):
    """A pair of linked nodes sets the states of the nodes next to it (engine
    E1, on a chain: a path graph, each node linked to the next).

    One update: a link (u, v) is drawn uniformly at random.

    * If u and v hold the same state, every other neighbour of u and of v
      takes that state.
    * If they differ and ``disagreement`` is ``oppose``, every other neighbour
      of u takes the state of v and every other neighbour of v takes the state
      of u (each ends up disagreeing with the member of the pair next to it).
      With ``nothing`` a disagreeing pair changes nothing.

    A run ends when all linked pairs agree or all disagree.

    One step of the engine is as many updates as there are nodes.  ``states``
    are the two states; the initially chosen nodes hold ``states[1]``.
    """

    kind: Literal["pair-influence"] = "pair-influence"
    states: tuple[str, str]
    disagreement: Literal["oppose", "nothing"]

    @model_validator(mode="after")
    def _check(self) -> PairInfluenceRule:
        if self.states[0] == self.states[1]:
            raise ValueError("needs two different states")
        return self


# ------------------------------------------------- E1 rules: imitation
class ImitationRule(_Frozen):
    """Two opinions that spread because nodes imitate their neighbours (engine
    E1, on an undirected, unweighted static graph).

    A node that *consults* looks at the opinions of its neighbours and changes
    its own with probability ``f(x)``, where ``x`` is the fraction of its
    neighbours that disagree with it::

        f(x) = x**q + e * (1 - x**q - (1 - x)**q)

    For a whole number ``q`` this is the probability of the following: draw
    ``q`` neighbours at random, with repetition; if they all hold the same
    opinion take it; if they do not, change opinion with probability ``e``.
    With ``q = 1`` the node copies one neighbour chosen at random (``f(x) = x``).
    A node without neighbours never changes by consulting.

    ``clock`` says when nodes consult:

    * ``random-sequential``  one node, chosen uniformly at random, consults per
      elementary step, and N elementary steps are one unit of time.
    * ``continuous``  every node consults at rate ``copy_rate``, independently
      (exponential waiting times).  On this clock two further events are
      available: every node changes opinion spontaneously at rate ``noise``;
      and each node listed in ``biased_nodes`` that holds ``states[0]`` switches
      to ``states[1]`` at rate ``bias_rate``, whatever its neighbours think.

    ``states`` are the two opinions; the initially chosen nodes hold
    ``states[1]``.  ``panel`` names the parameter q and ``flip_on_split`` the
    parameter e (absent: q = 1, e = 0); ``copy_rate`` (absent: 1), ``noise``,
    ``biased_nodes`` and ``bias_rate`` name parameters too.

    ``majority_noise`` names a probability p and replaces ``f`` by the
    majority vote: a consulting node changes opinion with probability p if
    fewer than half of its neighbours disagree with it, ``1 - p`` if more than
    half do and 1/2 if exactly half do (a node without neighbours has a tie).
    That is, the node takes the opinion of the majority of its neighbours with
    probability ``1 - p`` and the other one with probability p.  It needs the
    random-sequential clock and excludes ``panel``.
    """

    kind: Literal["imitation"] = "imitation"
    states: tuple[str, str]
    clock: Literal["continuous", "random-sequential"]
    copy_rate: str | None = None
    panel: str | None = None
    flip_on_split: str | None = None
    noise: str | None = None
    biased_nodes: str | None = None
    bias_rate: str | None = None
    majority_noise: str | None = None

    @model_validator(mode="after")
    def _check(self) -> ImitationRule:
        if self.states[0] == self.states[1]:
            raise ValueError("needs two different states")
        if (self.biased_nodes is None) != (self.bias_rate is None):
            raise ValueError("biased_nodes and bias_rate go together")
        if self.flip_on_split is not None and self.panel is None:
            raise ValueError("flip_on_split needs panel (with one neighbour consulted there is no split)")
        if self.clock == "random-sequential" and (self.copy_rate, self.noise, self.bias_rate) != (None,) * 3:
            raise ValueError("rates need the continuous clock")
        if self.majority_noise is not None and (self.clock != "random-sequential" or self.panel is not None):
            raise ValueError("majority_noise needs the random-sequential clock and excludes panel")
        return self


# ---------------------------------------------------------------- E12 rules
class AgentRule(_Frozen):
    """Agents that each follow a rule over continuous state or space (engine E12).

    Not declarative: ``model`` names a set of rule functions registered in
    :data:`unde.engines.e12_agent.MODELS`.

    * ``vicsek``  particles move at constant speed in a periodic square; each
      takes the mean heading of the particles within a radius, plus noise.
    * ``hegselmann-krause``  each agent's opinion becomes the mean of all
      opinions within a confidence bound of its own.
    * ``deffuant-weisbuch``  a random pair of agents (any two, or the two ends
      of a random link) meets; if their opinions differ by less than a
      threshold, each moves a fixed fraction of the way towards the other.
    * ``naming-game``  a random speaker says one of its words for an object to
      a random hearer; if the hearer knows the word both keep only that word,
      otherwise the hearer adds it.
    * ``minority-game``  an odd number of players pick one of two sides each
      round, each by the best so far of its fixed strategy tables over the last
      M outcomes; the side picked by fewer wins.
    * ``coda``  agents on a network hold log-odds for one of two alternatives
      and show only their choice; an agent that sees a neighbour's choice
      moves its log-odds one fixed step towards it.
    * ``kinetic-exchange``  two random agents each add the other's opinion
      times a random factor that is negative with probability p; opinions are
      kept within [-1, 1].
    * ``information-cascade``  individuals decide in turn whether to adopt,
      each from a private binary signal and the decisions of all before it.
    * ``meme-competition``  agents on a follower network post new memes, repost
      from their screen or post again from memory; both forget after a fixed time.
    * ``swarmalators``  oscillators that move in the plane: each is pulled towards
      every other, more strongly towards those of similar phase, pushed away at
      short range, and its phase is drawn towards (or away from) the phases of
      those nearby.
    * ``argument-exchange``  agents keep a fixed number of arguments for or
      against an issue in mind; an agent hears one argument of a partner chosen
      by similarity of opinion and forgets its least recent one.
    * ``shared-medium``  agents with bounded confidence meet in pairs and also
      meet one common product: an agent that does not tolerate the product's
      opinion changes it, an agent that does moves towards it.
    * ``knowledge-barter``  linked agents hold vectors of knowledge and trade
      when each is ahead of the other in some category; the one behind gains a
      share of the difference.
    * ``cucker-smale``  birds in space: each adjusts its velocity towards that
      of every other bird, with a weight that decays with their distance.
    * ``burglary``  burglars walk on a lattice of houses towards attractive
      ones; a burglary removes the burglar and raises the attractiveness of
      the house, which decays and spreads to the neighbouring houses.
    * ``pairwise-link-formation``  the players are the nodes of a network that
      changes: one pair at a time, a link is cut when one of its two players is
      better off without it and added when one gains and the other does not
      lose, each player's utility being the discounted number of players it
      reaches minus the cost of its links.
    * ``contest-hierarchy``  individuals walk at random on a lattice and fight
      when two share a site; the winner's force rises, the loser's falls, and
      a larger force makes winning likelier; forces relax towards zero.
    * ``ant-system``  ants build tours of the towns of a travelling salesman
      problem, preferring near towns and edges with much trail, and lay trail
      on the edges of their tours in inverse proportion to the tour length.
    """

    kind: Literal["agent"] = "agent"
    model: Literal["vicsek", "hegselmann-krause", "deffuant-weisbuch", "naming-game",
                   "minority-game", "coda", "kinetic-exchange",
                   "information-cascade", "meme-competition", "swarmalators",
                   "argument-exchange", "shared-medium", "knowledge-barter",
                   "cucker-smale", "burglary",
                   "pairwise-link-formation",
                   "contest-hierarchy", "ant-system"]


# ---------------------------------------------------------------- E8 rules
class AssignmentRule(_Frozen):
    """Assignment of persons to objects by bidding (engine E8).

    * ``auction``  every unassigned person bids for the object that is worth most
      to it at current prices; each object that receives bids goes to the highest
      bidder at the price bid.  ``increment`` names the bid increment parameter.
    """

    kind: Literal["assignment"] = "assignment"
    method: Literal["auction"]
    increment: str


# ---------------------------------------------------------------- E13 rules
class NetworkSolveRule(_Frozen):
    """Balance equations solved on the whole network at once (engine E13).

    * ``dc-power-flow``  node angles from node injections and line susceptances
      (the edge weights), then the flow on every line.
    * ``fuse``           node voltages between two bars; the edge with the largest
      voltage drop burns out and the voltages are solved again, until no
      conducting path is left.  ``occupation`` names the probability that an edge
      is a fuse to begin with.
    """

    kind: Literal["network-solve"] = "network-solve"
    problem: Literal["dc-power-flow", "fuse"]
    occupation: str | None = None


# ---------------------------------------------------------------- E11 rules
class ClearingRule(_Frozen):
    """Iteration to a consistent set of payments or of distress levels (engine E11).

    The graph is a network of obligations: an edge u -> v of weight w means
    that u owes v the amount w.

    * ``payments``  every node pays what it owes if it can; a node that cannot
      pays out a share ``recovery_external`` of its outside assets
      (``external``) and a share ``recovery_interbank`` of what it receives
      from other nodes, split among its creditors in proportion to what they
      are owed.  A recovery share that is not named is 1 (no default costs).
      The engine iterates from "everybody pays in full" to the greatest
      consistent payment vector.
    * ``debtrank``  a node in distress passes to each creditor a share of its
      own distress equal to the amount it owes that creditor divided by the
      creditor's ``equity`` (at most 1), once.  ``shock`` is the initial
      distress of the starting nodes; ``value`` chooses the weights with which
      the distress of the nodes is added up.
    * ``cross-holdings``  the edge u -> v of weight w means that v holds the
      share w of u.  Every node owns one asset worth ``asset``; the starting
      nodes lose the share ``shock`` of it.  The value of a node to its
      outside owners is its share of everything it holds directly and through
      other nodes, less failure costs; a node whose value is below its
      threshold fails and its failure cost is taken off its asset.  The engine
      iterates from "nobody has failed" to the consistent set with the fewest
      failures.  ``holdings`` chooses between shares read from the edge
      weights and a share ``integration`` of every node split evenly among
      its holders; ``threshold`` with ``threshold_rule`` and ``failure_cost``
      with ``failure_cost_rule`` give the thresholds and costs.
    * ``fire-sale``  payment clearing in which every node holds ``liquid``
      cash and ``illiquid`` units of one common asset marked at its market
      price.  A node whose equity is below ``capital_ratio`` times its assets
      sells cash first and then the asset; the price is exp(-``price_impact``
      x units sold).  The engine iterates on the price, starting at
      ``initial_price`` and clearing the payments at every price.
    """

    kind: Literal["clearing"] = "clearing"
    process: Literal["payments", "debtrank", "cross-holdings", "fire-sale"]
    external: str | None = None
    recovery_external: str | None = None
    recovery_interbank: str | None = None
    equity: str | None = None
    shock: str | None = None
    value: str | None = None
    asset: str | None = None
    holdings: str | None = None
    integration: str | None = None
    threshold: str | None = None
    threshold_rule: str | None = None
    failure_cost: str | None = None
    failure_cost_rule: str | None = None
    illiquid: str | None = None
    liquid: str | None = None
    capital_ratio: str | None = None
    price_impact: str | None = None
    initial_price: str | None = None

    @model_validator(mode="after")
    def _check(self) -> ClearingRule:
        if self.process == "payments" and self.external is None:
            raise ValueError("payment clearing needs the parameter of outside assets")
        if self.process == "debtrank" and None in (self.equity, self.shock, self.value):
            raise ValueError("debtrank needs equity, shock and value parameters")
        if self.process == "cross-holdings" and None in (
                self.asset, self.shock, self.holdings, self.integration, self.threshold,
                self.threshold_rule, self.failure_cost, self.failure_cost_rule):
            raise ValueError("cross-holdings needs asset, shock, holdings, integration, threshold "
                             "and failure-cost parameters")
        if self.process == "fire-sale" and None in (
                self.illiquid, self.liquid, self.capital_ratio, self.price_impact, self.initial_price):
            raise ValueError("fire-sale clearing needs illiquid, liquid, capital-ratio, price-impact "
                             "and initial-price parameters")
        return self


# ---------------------------------------------------------------- E9 rules
class QueueRule(_Frozen):
    """Jobs waiting for service, simulated event by event (engine E9).

    * ``supermarket``    Poisson arrivals at ``servers`` first-in first-out servers
      with exponential service of mean 1; each arrival samples ``choices`` servers
      and joins the one with the fewest customers.
    * ``priority-list``  a list of fixed length; at each time step one task is
      executed, the highest priority with probability ``p`` and a uniformly chosen
      one otherwise, and replaced by a new task with a uniform random priority.
    """

    kind: Literal["queue"] = "queue"
    process: Literal["supermarket", "priority-list"]


# ------------------------------------------------ E9 rules: particle transport
class TransportRule(_Frozen):
    """Particles or calls that move through a system with limited room,
    simulated event by event in continuous time (engine E9).

    * ``exclusion``     a line of sites, each holding at most one particle; a
      particle hops to the next site at rate 1 if that site is empty.  The
      line is closed into a ring with a fixed number of particles, or open:
      particles enter the first site at rate ``alpha`` when it is empty and
      leave from the last at rate ``beta``.  No network.
    * ``zero-range``    particles on the nodes of a network, any number per
      node; a node holding n particles sends one away at rate u(n), to one of
      its (out-)neighbours chosen uniformly.
    * ``loss-network``  every link of a network has a fixed number of
      circuits; calls arrive at random on fixed routes, a call takes one
      circuit on every link of its route for a random holding time of mean 1
      and is lost if any of those links is full.
    """

    kind: Literal["transport"] = "transport"
    process: Literal["exclusion", "zero-range", "loss-network"]


# ------------------------------------------- E1 rules: one-step contagion
class StepContagion(_Frozen):
    """One contagion of a :class:`StepContagionRule`.

    ``name`` is the state of a node that carries it and ``after`` the state of
    a node that has carried it.  ``strength`` names the parameter that sets
    the transmission probability, and ``period`` the parameter that gives the
    length of this contagion's time step (1 when not named).
    """

    name: str
    after: str
    strength: str
    period: str | None = None


class StepContagionRule(_Frozen):
    """Contagion in discrete time in which a node passes on what it carries
    for exactly one time step (engine E1; Reed-Frost dynamics and excitable
    cellular automata).

    Contagion k has ticks at the multiples of its time step.  At a tick, every
    node that acquired k at k's previous tick (or holds it at time 0) tries
    each neighbour that is in the ``susceptible`` state just before the tick,
    succeeding independently with the probability of that link, and then
    moves to k's ``after`` state.  The nodes reached carry k until k's next
    tick.

    * ``strength_is``  ``link-probability``: the strength parameter is the
      probability of every link.  ``branching-ratio``: the strength is the
      mean number of neighbours a carrier would reach if all were
      susceptible, so the mean link probability is the strength divided by
      the mean degree of the graph.
    * ``links``  names a choice parameter: ``equal`` gives every link the mean
      probability; ``uniform-random`` draws, once per run, one probability per
      link (the same in both directions) uniformly between 0 and twice the
      mean.  Not named: ``equal``.
    * ``cycle``  names an integer parameter n >= 2, the number of states a
      node cycles through: susceptible, carrying, then n - 2 time steps in the
      ``after`` state, then susceptible again.  Not named: a node stays in the
      ``after`` state for good.
    * ``drive``  names a rate r: at every tick each susceptible node that no
      neighbour reached acquires the contagion with probability
      1 - exp(-r * time step).
    * ``tie``  names a choice parameter that decides which contagion a node
      takes when several reach it at the same instant: ``random`` (each of
      them with equal probability) or the name of the contagion that wins.

    ``cycle`` and ``drive`` are defined for a single contagion only.  The
    initial nodes carry the contagions in turn (the first the first contagion,
    the second the second, and so on round the list).
    """

    kind: Literal["step-contagion"] = "step-contagion"
    susceptible: str
    contagions: tuple[StepContagion, ...]
    strength_is: Literal["link-probability", "branching-ratio"] = "link-probability"
    links: str | None = None
    cycle: str | None = None
    drive: str | None = None
    tie: str | None = None

    @model_validator(mode="after")
    def _check(self) -> StepContagionRule:
        if not self.contagions:
            raise ValueError("needs at least one contagion")
        names = [self.susceptible] + [s for c in self.contagions for s in (c.name, c.after)]
        if len(set(names)) != len(names):
            raise ValueError("state names must differ")
        if len(self.contagions) > 1:
            if self.cycle is not None or self.drive is not None:
                raise ValueError("cycle and drive are defined for a single contagion only")
            if self.tie is None:
                raise ValueError("several contagions need a tie parameter")
        return self
# ------------------------------------------------- E7 rules: further cascades
class FiberBundleRule(_Frozen):
    """A bundle of fibres under a fixed load (engine E7).  Every node is a fibre
    with its own breaking threshold; a fibre whose stress reaches its threshold
    breaks for good and the load it carried goes to other fibres.

    ``sharing`` names a choice parameter: with ``equal`` the whole load is
    carried in equal parts by the intact fibres (the links of the graph play no
    part); with ``local`` an intact fibre carries the applied stress times
    1 + the sum, over the connected clusters of broken fibres next to it, of
    (fibres in the cluster) / (intact fibres next to the cluster).

    ``stress`` names the applied load per fibre; ``thresholds`` a choice
    parameter for the threshold distribution (``uniform`` on [0, scale] or
    ``weibull`` with P(x) = 1 - exp(-(x / scale)^index)); ``scale`` and
    ``index`` name its parameters.
    """

    kind: Literal["fiber-bundle"] = "fiber-bundle"
    stress: str
    sharing: str
    thresholds: str
    scale: str
    index: str


class EfficiencyRule(_Frozen):
    """Congestion without removal (engine E7).  Every link has an efficiency;
    traffic between two nodes takes the path whose links' inverse efficiencies
    add up to the least, and a node's load is the number of such paths through
    it.  A node's capacity is ``tolerance`` times its load in the intact
    network.  After the starting nodes are removed, at every step each link of
    a node whose load exceeds its capacity has its efficiency set to the
    initial value times capacity / load, and every other link is back at its
    initial value; then the loads are recomputed.
    """

    kind: Literal["efficiency-cascade"] = "efficiency-cascade"
    tolerance: str

# ------------------------------------------------- E1 rules: local fields
class FieldSweepRule(_Frozen):
    """Two-state nodes (spins, -1 or +1) that follow the sign of their local
    field while an external field is changed slowly (engine E1; no thermal
    noise).

    The local field of node i is the sum over its neighbours j of
    ``coupling`` x (link weight) x s_j, plus a random field of its own (drawn
    once per run from a normal distribution with mean 0 and standard deviation
    ``disorder``), plus the external field H.  A node flips when the sign of
    its local field changes.  The external field moves only as far as needed
    to make the next node flip; that node and every node it destabilises in
    turn flip at that field: one avalanche, which is one step of the engine.

    A run starts with every node at -1.  ``sweep`` names a choice parameter:
    ``up`` raises the field until every node is +1, ``loop`` then lowers it
    until every node is -1 again, ``path`` visits the fields listed in the
    parameter named by ``turning_fields`` in order and ends at the last.
    ``states`` are the names of -1 and +1.  Couplings must not be negative
    (then the outcome of an avalanche does not depend on the order of flips).
    """

    kind: Literal["field-sweep"] = "field-sweep"
    states: tuple[str, str]
    coupling: str
    disorder: str
    sweep: str
    turning_fields: str


class ThresholdUnitRule(_Frozen):
    """Two-state units (0 or 1) that are re-examined one at a time, at random
    moments, and set by comparing their input with a threshold (engine E1).

    The input of unit i is the sum over units j of T_ij V_j, T_ij being the
    strength of the connection made to i from j (0 where there is none, and
    for i = j).  When unit i is examined it is set to 1 if its input is above
    the parameter named by ``threshold`` and to 0 if below; at exact equality
    it is left as it is.  Every unit is examined at the moments of its own
    Poisson stream, with the rate named by ``rate``.

    ``memories`` names the number n of stored states.  With n > 0 the strengths
    on the links of the network are T_ij = sum over stored states s of
    (2 V_i^s - 1)(2 V_j^s - 1), the stored states being n random 0/1 words
    fixed by the parameter named by ``memory_seed``; with n = 0 the strengths
    are the link weights (1 on an unweighted network).  On a directed network
    a link j -> i carries T_ij.

    ``start`` names a choice parameter: ``memory`` starts a run at one of the
    stored states, picked at random, with the number of units named by
    ``start_errors`` inverted at random; ``random`` starts with every unit 0
    or 1 with equal probability.  A run ends when no unit would change.  One
    step of the engine is one mean interval between two examinations of the
    same unit.  ``states`` are the names of 0 and 1.
    """

    kind: Literal["threshold-unit"] = "threshold-unit"
    states: tuple[str, str]
    threshold: str
    rate: str
    memories: str
    memory_seed: str
    start: str
    start_errors: str


# ------------------------------------------------- E1 rules: urns, exchange
class UrnContagionRule(_Frozen):
    """Reinforced draws from urns pooled over neighbours, in discrete time
    (engine E1).

    Every node owns an urn of red and black balls.  At each step every node
    draws, all at the same moment, one ball from its *super urn*: its own urn
    and the urns of its neighbours pooled.  The node is in ``states[1]`` when
    its ball is red and in ``states[0]`` when it is black.  The ball goes back,
    and the node's own urn gains ``add_red`` red balls after a red draw or
    ``add_black`` black balls after a black draw.  With ``memory`` M > 0 the
    balls added after a draw are taken out again once M further steps have
    passed; with M = 0 they stay for good.

    ``red`` and ``black`` name the numbers of balls each urn starts with (one
    number for all nodes, or one per node).  All five names are parameters.
    """

    kind: Literal["urn-contagion"] = "urn-contagion"
    states: tuple[str, str]
    red: str
    black: str
    add_red: str
    add_black: str
    memory: str


class PairExchangeRule(_Frozen):
    """Random pairs of agents that redistribute a conserved quantity (engine
    E1; no network: any two agents can meet).

    One trade: two different agents i and j are picked at random.  Each keeps
    the fraction named by ``saving`` (λ) of what it holds; the rest of both
    holdings is pooled and split at random, a fraction ε (uniform on [0, 1],
    drawn anew for every trade) going to i and 1 - ε to j:
    m_i' = λ m_i + ε (1 - λ)(m_i + m_j), m_j' = λ m_j + (1 - ε)(1 - λ)(m_i + m_j).
    The pair's total is unchanged and no holding becomes negative.

    ``agents`` names the number of agents and ``mean`` the amount each one
    starts with.  One step of the engine is as many trades as there are agents;
    the time axis counts trades.
    """

    kind: Literal["pair-exchange"] = "pair-exchange"
    agents: str
    mean: str
    saving: str
# ------------------------------------------- E1 rules: vehicles on cells
class VehicleCellRule(_Frozen):
    """Vehicles on the cells of a periodic grid, at most one per cell, all
    updated at the same moment (engine E1; no network).

    Every vehicle belongs to a stream and moves in that stream's direction:
    ``right`` along its row, ``up`` along its column.  The grid is a single row
    of ``length`` cells closed into a ring, or with ``square`` a block of
    ``length`` x ``length`` cells with opposite edges joined.  Vehicles keep an
    integer speed between 0 and the maximum speed.  In one time step every
    vehicle whose stream has its turn

    1. raises its speed by one, up to the maximum speed (the parameter named by
       ``max_speed``; 1 when that is ``None``);
    2. lowers it to the number of empty cells in front of it, counted at the
       start of the step, if that is smaller;
    3. lowers it by one more, if it is above 0, with the probability named by
       ``slowdown`` (never when that is ``None``);
    4. moves forward by its speed.

    With ``schedule`` ``together`` every stream has its turn in every time
    step; with ``alternate`` the streams take turns, the first stream in time
    steps 0, 2, 4, ...  When two streams move together a vehicle of each can
    aim at the same empty cell; one of the two, chosen with equal
    probabilities, moves and the other stays (two streams moving together need
    a maximum speed of 1).

    ``density`` names the number of vehicles per cell.  With two streams
    ``stream_share`` names the share of the vehicles that belong to the first.
    A run starts with the vehicles on cells chosen uniformly at random, at
    speed 0.  ``record_every`` names the number of time steps between two
    recorded rows.  Averages over time leave out the first (``warmup``
    parameter) x ``length`` time steps, or, when ``warmup`` is ``None``, the
    first half of the run.  A run ends early when no vehicle has an empty cell
    in front of it.
    """

    kind: Literal["vehicle-cells"] = "vehicle-cells"
    streams: tuple[Literal["right", "up"], ...]
    schedule: Literal["together", "alternate"] = "together"
    square: bool = False
    length: str
    density: str
    stream_share: str | None = None
    max_speed: str | None = None
    slowdown: str | None = None
    warmup: str | None = None
    record_every: str

    @model_validator(mode="after")
    def _check(self) -> VehicleCellRule:
        if self.streams not in (("right",), ("right", "up")):
            raise ValueError("streams must be ('right',) or ('right', 'up')")
        if len(self.streams) == 2 and not self.square:
            raise ValueError("two streams need a square grid")
        if len(self.streams) == 2 and self.schedule == "together" and self.max_speed is not None:
            raise ValueError("two streams moving together need a maximum speed of 1")
        if (self.stream_share is not None) != (len(self.streams) == 2):
            raise ValueError("stream_share goes with two streams")
        return self

# ------------------------------------------- E3 rule: many walkers, node loads
class WalkerLoadRule(_Frozen):
    """Many independent random walkers; the state is the number of walkers on
    each node, its *load* (engine E3; undirected, unweighted, connected graph).

    At every step every walker moves to a neighbour of its node, all neighbours
    being equally likely; walkers do not interact.  The number of walkers is
    ``walkers_per_link`` times the number of links, rounded.  A walker is found
    on a node of degree K with probability p = K / 2E in the long run (E links),
    so the load of that node has mean W p and variance W p (1 - p).  A node is
    in ``states[1]`` at a step when its load exceeds its own threshold
    q = W p + m sqrt(W p (1 - p)), with m the parameter named by ``threshold``,
    and in ``states[0]`` otherwise.

    ``start`` names a choice parameter: ``stationary`` puts every walker on a
    node drawn with probability K / 2E, ``uniform`` on a node drawn with equal
    probability.  All names are parameters.
    """

    kind: Literal["walker-load"] = "walker-load"
    states: tuple[str, str]
    walkers_per_link: str
    threshold: str
    start: str


# ------------------------------------------------ E1 rule: self-avoiding walk
class SelfAvoidingWalkRule(_Frozen):
    """A single walker that never occupies a node twice (engine E1; undirected,
    unweighted graph).  One step of the engine is one step of the walk.

    ``growth``:

    * ``kinetic``  the walker moves to one of the neighbours it has not visited,
      all equally likely, and stops when there is none.
    * ``non-reversal``  the walker picks one of the neighbours other than the
      node it just came from (any neighbour at the first step), all equally
      likely; if the node picked has been visited the walk stops there, without
      moving.  Needs every node to have at least two neighbours.

    ``states`` names an unvisited node, a visited node and the walker's node.
    """

    kind: Literal["self-avoiding-walk"] = "self-avoiding-walk"
    states: tuple[str, str, str]
    growth: Literal["kinetic", "non-reversal"]


# ---------------------------------------------- E1 rule: rotor (Eulerian) walk
class RotorWalkRule(_Frozen):
    """A walker steered by an arrow kept at every node, which it turns as it
    passes (engine E1; unweighted graph).  One step of the engine is one move.

    The links leaving node j are numbered 1 to tau_j, in the order of the
    numbers of the nodes they lead to.  The arrow of j points along one of
    them.  A walker on j turns the arrow to the next link (after the last comes
    the first) and then leaves j along it.  Nothing is random except the start.

    ``arrows`` names a choice parameter for the arrows at the start: ``random``
    (every arrow along one of its node's links with equal probability) or
    ``first`` (every arrow along its node's first link).

    Without ``sink`` the graph is closed and the walker goes on for ever; the
    run ends once it has used every link in every direction exactly once in a
    row, an Euler circuit, which it then repeats.  ``sink`` names a list
    parameter of node numbers at which a walker leaves the system; a new
    walker is then put on a node drawn with equal probability from the others.

    ``states`` names a node not yet visited, a visited node and the walker's
    node; ``sink_state`` names a sink node.
    """

    kind: Literal["rotor-walk"] = "rotor-walk"
    states: tuple[str, str, str]
    arrows: str
    sink: str | None = None
    sink_state: str = "sink"


# ------------------------------- E1 rules: two layers, failure and recovery
class AwarenessEpidemicRule(_Frozen):
    """Two contagions on the two layers of a multiplex network that act on
    each other, in discrete time with all nodes updated at once (engine E1).

    Every node is unaware or aware, and susceptible or infected; an infected
    node is always aware, so a node is in one of three ``states``: unaware and
    susceptible, aware and susceptible, aware and infected.  Awareness passes
    along the links of the first layer, infection along those of the second.
    One time step, decided from the states before it, has three stages:

    1. awareness: an aware node forgets with the probability named by
       ``forget``; an unaware node is told by each aware neighbour of the
       first layer, independently, with the probability named by ``inform``;
    2. infection: each infected neighbour of the second layer infects a
       susceptible node, independently, with the probability named by
       ``infect`` if the node is unaware after stage 1, and with that
       probability times the factor named by ``attenuation`` if it is aware;
    3. recovery: a node that was infected before the step becomes susceptible
       with the probability named by ``recover`` (and keeps the awareness it
       has after stage 1); otherwise it stays infected.  Every node that is
       infected at the end of the step is aware.
    """

    kind: Literal["awareness-epidemic"] = "awareness-epidemic"
    states: tuple[str, str, str]
    inform: str
    forget: str
    infect: str
    recover: str
    attenuation: str


class FailureRecoveryRule(_Frozen):
    """Nodes that fail by themselves or because too few neighbours work, and
    recover after fixed times; discrete time, all nodes updated at once
    (engine E1).

    A node is active unless it is failed internally or externally; ``states``
    names active, internally failed, and externally failed only.  In every
    time step

    * every node, failed or not, suffers a new internal failure with the
      probability named by ``internal``; it is internally failed for the
      number of time steps named by ``recovery`` counted from its most recent
      internal failure;
    * every node that had at most ``threshold`` active neighbours in the
      previous time step is externally failed during this time step with the
      probability named by ``external`` (an external failure lasts one step).
    """

    kind: Literal["failure-recovery"] = "failure-recovery"
    states: tuple[str, str, str]
    internal: str
    external: str
    threshold: str
    recovery: str
# ------------------------------------------------- E4 rule: tipping cascade
class TippingCascadeRule(_Frozen):
    """Bistable elements on the nodes of a network, pushed one at a time over
    their tipping point (engine E4, :mod:`unde.engines.e4_tipping`).

    Every node i carries a real state x_i with
    dx_i/dt = -a (x_i - x0)^3 + b (x_i - x0) + r_i + d sum_j A_ij x_j, the sum
    running over the nodes j that have a link to i (Kroenke et al. 2020, Eq. 2).
    A run is one cascade experiment (their Sec. II C): all states start on the
    lower branch with every r_i = 0; the control parameter of one start node is
    raised in steps of ``ramp_step``, the system being left to come to rest
    after each step (largest |dx_i/dt| below ``rest_speed``), until at rest at
    least one element has tipped (x_i > x0).  The fields name the parameters.
    """

    kind: Literal["tipping-cascade"] = "tipping-cascade"
    cubic: str
    linear: str
    midpoint: str
    coupling: str
    ramp_step: str
    rest_speed: str
    check_interval: str
# ------------------------------------- E10 rules: links added by a choice rule
class EdgeChoiceRule(_Frozen):
    """A network built link by link, each link chosen among random candidates
    by the sizes of the clusters it would join (engine E10, no input network).

    The process starts from ``nodes`` isolated nodes.  For every link to be
    added, ``candidates`` candidate links are drawn, each joining two
    different nodes chosen uniformly at random; one of them is added and the
    others are discarded.  The parameter ``selection`` names the choice:

    * ``random``         the first candidate (links added uniformly at random);
    * ``product``        the candidate with the smallest product of the sizes
      of the two clusters its ends lie in;
    * ``sum``            the same with the sum of the two sizes;
    * ``max-product``, ``max-sum``  the candidate with the largest product, sum;
    * ``bohman-frieze``  the first candidate if both its ends are isolated
      nodes, otherwise the second.

    Among equal candidates the first drawn is taken.  The run records the size
    of the largest cluster, and the last link count at which it is below
    ``nodes`` ** ``lower_exponent`` and the first at which it is above
    ``upper_share`` * ``nodes``.  ``resolution`` is the number of recorded
    points per ``nodes`` links added.
    """

    kind: Literal["edge-choice"] = "edge-choice"
    nodes: str
    selection: str
    candidates: int = 2
    lower_exponent: str
    upper_share: str
    resolution: str


# --------------------------------- E7 rules: overload in a growing network
class GrowthOverloadRule(_Frozen):
    """A network that grows link by link while nodes that carry too much
    shortest-path traffic lose all their links (engine E7, no input network).

    The network starts with ``initial_nodes`` nodes and no links.  A new node
    arrives every ``links_per_node`` time steps and attaches one link per time
    step to an existing node it is not yet linked to, chosen with probability
    proportional to that node's degree plus one (``attachment`` =
    ``preferential``) or uniformly (``random``).  After every link the load of
    each node is computed as its betweenness: the number of ordered pairs of
    other nodes, each weighted by the share of the pair's shortest paths that
    pass through the node.  Every node whose load exceeds
    ``max_load`` + ``max_load_per_node`` x (number of nodes) loses all its
    links at once but stays in the network; loads are recomputed and the
    removal repeated until no node is overloaded.
    """

    kind: Literal["growth-overload"] = "growth-overload"
    initial_nodes: str
    links_per_node: str
    attachment: str
    max_load: str
    max_load_per_node: str


# ------------------- E7 rule: line outages after a least-cost power dispatch
class DispatchCascadeRule(_Frozen):
    """Line outages in a power transmission network that is re-dispatched
    after every round of outages (engine E7; an undirected network whose link
    weights are the line susceptances, 1 without weights).

    Every node has a generation limit (``capacity``, 0 for none) and a share
    of the total demand (``demand``, 0 for none); the total demand is
    ``level`` times the total generation limit, and each node's demand is
    multiplied once, at the start, by an independent uniform number between
    2 - ``spread`` and ``spread``.  A dispatch chooses generation and served
    load at every node to minimise generation + ``price`` x (load not served),
    subject to: generation between 0 and its limit, served load between 0 and
    the demand, the DC power flow equations on the lines in service, and
    |flow| <= ``limit`` on each of them.  A line whose |flow| is at least
    (1 - ``margin``) times its limit is overloaded; every overloaded line
    goes out of service with probability ``outage``, and the dispatch is
    repeated.  The run ends with the first dispatch after which no line goes
    out.
    """

    kind: Literal["dispatch-cascade"] = "dispatch-cascade"
    capacity: str
    demand: str
    level: str
    limit: str
    outage: str
    spread: str
    margin: str
    price: str


# ----------------------------------------- E9 rules: packets routed on a network
class PacketRoutingRule(_Frozen):
    """Packets created at a constant rate and passed from node to node, one
    packet per node per time step (engine E9, undirected connected network).

    At every time step ``rate`` packets are created, each at a node chosen
    uniformly at random with a different node, also uniform, as destination.
    Then every node that holds packets sends the one that has waited longest
    to the neighbour i that minimises ``awareness`` x d_i +
    (1 - ``awareness``) x c_i, where d_i is the number of hops from i to the
    packet's destination and c_i the number of packets waiting at i.  All
    nodes decide on the queue lengths as they are after the creation of the
    step's packets, and all packets move together; among equal neighbours one
    is drawn at random.  A packet that reaches its destination is removed.
    """

    kind: Literal["packet-routing"] = "packet-routing"
    rate: str
    awareness: str
# ------------------------------------------- E1 rules: opinion updates
class OpinionUpdateRule(_Frozen):
    """Continuous opinions, one agent updated at a time (engine E1).

    Every agent holds a real number.  In one turn an agent picked uniformly at
    random may change its opinion; all others keep theirs.  ``update`` names
    what the agent does; the other fields name the model parameters it uses.

    * ``attraction-repulsion``  No network.  The agent picks another agent
      uniformly at random; the two interact with probability (1/2)^(d/E), d the
      distance between their opinions and E the ``exposure``.  If they do, the
      agent moves the fraction R (``responsiveness``) of d towards the other
      when d is at most T (``tolerance``) and the same amount away from it
      when d is more than T; the result is kept within [0, 1].  With
      probability P (``self_interest``) the turn is instead a move of the
      fraction R of the way back to the agent's own starting opinion.
      ``agents`` names the number of agents; starting opinions are normal
      with ``initial_mean`` and ``initial_sd``, redrawn until within [0, 1].
    * ``weighted-median``  On a network.  The agent takes the weighted median
      of the opinions of the nodes its links point to, with the link weights
      (1 on a network without weights), itself included with the weight named
      by ``self_weight`` (0: not included).  If the weighted median is not
      unique the agent takes the one closest to its own opinion.  Starting
      opinions are uniform on [-1, 1].

    One step of the engine is as many turns as there are agents; the time axis
    counts turns.  ``default_steps`` is the number of steps of a run that
    gives no limit.
    """

    kind: Literal["opinion-update"] = "opinion-update"
    update: Literal["attraction-repulsion", "weighted-median"]
    agents: str = ""
    tolerance: str = ""
    responsiveness: str = ""
    exposure: str = ""
    self_interest: str = ""
    initial_mean: str = ""
    initial_sd: str = ""
    self_weight: str = ""
    default_steps: int | None = None

    @model_validator(mode="after")
    def _check(self) -> OpinionUpdateRule:
        needed = (("agents", "tolerance", "responsiveness", "exposure", "self_interest", "initial_mean",
                   "initial_sd") if self.update == "attraction-repulsion" else ("self_weight",))
        missing = [name for name in needed if not getattr(self, name)]
        if missing:
            raise ValueError(f"{self.update} needs the fields {missing}")
        return self


# ------------------------------------- E5 rules: activity and attention models
class DiscountedGrowthRule(_Frozen):
    """Multiplicative random growth of one count with a decaying discount
    (engine E5; no network; discrete time).

    At step t = 1, 2, ... the count becomes N_t = (1 + r_t X_t) N_(t-1).  The
    X_t are independent, positive, with the mean named by ``mean`` and variance
    mean / ``mean_to_variance``; ``noise`` names a choice parameter for their
    distribution (``gamma`` or ``lognormal``).  The discount is the stretched
    exponential r_t = exp(-a (t^b - 1)), which has r_1 = 1, with a and b the
    parameters named by ``decay_rate`` and ``decay_exponent`` (b = 1 is an
    exponential decay, a = 0 no decay).  ``initial`` names N_0.
    """

    kind: Literal["discounted-growth"] = "discounted-growth"
    initial: str
    mean: str
    mean_to_variance: str
    noise: str
    decay_rate: str
    decay_exponent: str


class CascadingPoissonRule(_Frozen):
    """A periodic Poisson process whose events each start a burst of further
    events (engine E5; no network; continuous time, one event per step).

    Primary events come from a Poisson process whose rate repeats every week:
    rho(t) = n_w p_w(t) p_d(t), where ``weekly`` names seven weights (one per
    day, starting with Sunday; time 0 is the start of a Sunday) and ``daily``
    names the weights of equal divisions of the day; both are normalised to sum
    to 1, so that rho integrates to ``per_week`` over a week.  The unit of time
    is the hour.  Each primary event starts an active interval in which k more
    events follow at the constant rate named by ``burst_rate``; k is drawn from
    the probabilities named by ``burst_sizes`` (for k = 0, 1, 2, ...).  The
    primary process is switched off during an active interval and resumes at
    the interval's last event.
    """

    kind: Literal["cascading-poisson"] = "cascading-poisson"
    per_week: str
    weekly: str
    daily: str
    burst_rate: str
    burst_sizes: str


class SpikeChainRule(_Frozen):
    """Interacting chains with memory back to the unit's own last spike
    (engine E5; static graph, directed or not; discrete time, all units at once).

    Unit i spikes at step t with probability phi(U_i), independently of the
    other units given the past, where

        U_i = sum over units j of W_(j->i) sum over s = L_i .. t-1 of g(t - s) X_s(j),

    L_i is the step of i's last spike before t, X_s(j) is 1 if j spiked at
    step s, and W_(j->i) is the weight of the link from j to i (1 without
    weights; negative weights inhibit).  The memory kernel is g(s) = leak^(s-1)
    and the spiking function is phi(u) = min(1, max(floor, floor + gain u)),
    with ``leak``, ``floor`` and ``gain`` naming parameters.  ``states`` names
    a unit that does not spike and one that does at the current step.
    """

    kind: Literal["spike-chain"] = "spike-chain"
    states: tuple[str, str]
    floor: str
    gain: str
    leak: str
# ------------------------- E5 rules: events that cause later events; ageing counts
class DelayedOffspringRule(_Frozen):
    """A point process in which every event causes later events after random
    delays (engine E5; no network; continuous time, one event per step).

    An event at time s that carries the weight n adds
    ``rate`` * n * f(t - s) to the rate of events at the later time t, where f
    is a probability density of delays.  Equivalently the event has a Poisson
    number of direct successors with mean ``rate`` * n, each after an
    independent delay drawn from f.  The run starts with the number of events
    named by ``seeds`` at time 0 (one if the name is empty).

    ``kernel`` chooses f, with two parameters named by ``kernel_a`` and
    ``kernel_b``: ``gamma`` is the gamma density with that mean and standard
    deviation; ``plateau-power`` is constant up to the delay a and falls as
    (delay / a)^-(1 + b) beyond it.

    Weights: every event has weight 1 unless ``weight`` names a parameter;
    then the first event has the weight named by ``first_weight`` and every
    later one the weight named by ``weight``.

    With ``change_time`` and ``change_factor`` set, ``rate`` is multiplied by
    the factor for events that would happen at or after that time (whenever
    their cause happened).

    With ``forecast_at``, ``forecast_alpha`` and ``forecast_gamma`` set, a run
    also reports, from the events up to the time ``forecast_at`` alone, an
    estimate of ``rate`` and of the final number of events (the estimator and
    predictor of Zhao et al. 2015; see :mod:`unde.analytic_popularity`).
    """

    kind: Literal["delayed-offspring"] = "delayed-offspring"
    rate: str
    kernel: Literal["gamma", "plateau-power"]
    kernel_a: str
    kernel_b: str
    seeds: str = ""
    first_weight: str = ""
    weight: str = ""
    change_time: str = ""
    change_factor: str = ""
    forecast_at: str = ""
    forecast_alpha: str = ""
    forecast_gamma: str = ""

    @model_validator(mode="after")
    def _check(self) -> DelayedOffspringRule:
        if bool(self.first_weight) != bool(self.weight):
            raise ValueError("first_weight and weight are given together or not at all")
        if bool(self.change_time) != bool(self.change_factor):
            raise ValueError("change_time and change_factor are given together or not at all")
        forecast = (self.forecast_at, self.forecast_alpha, self.forecast_gamma)
        if any(forecast) and not (all(forecast) and self.weight and self.kernel == "plateau-power"):
            raise ValueError("a forecast needs its three parameters, weights and the plateau-power kernel")
        return self


class AgeingAttachmentRule(_Frozen):
    """One count that grows by single events at a rate proportional to the
    count itself and to a log-normal function of age (engine E5; no network;
    continuous time, one event per step).

    With c events so far, the rate of the next one at age t is
    ``fitness`` * (c + ``attractiveness``) * P(t), where P is the log-normal
    density with the parameters named by ``immediacy`` (mean of ln t) and
    ``longevity`` (standard deviation of ln t).  The count starts at 0.

    With ``observe_at``, ``predict_at``, ``prior_shape`` and ``prior_rate``
    set, a run also reports, from its events up to the time ``observe_at``
    alone, an estimate of ``fitness`` and predictions of the count at the
    later time ``predict_at``, without and with a gamma prior on the fitness
    (Shen et al. 2014; see :mod:`unde.analytic_intensity`).
    """

    kind: Literal["ageing-attachment"] = "ageing-attachment"
    fitness: str
    immediacy: str
    longevity: str
    attractiveness: str
    observe_at: str = ""
    predict_at: str = ""
    prior_shape: str = ""
    prior_rate: str = ""

    @model_validator(mode="after")
    def _check(self) -> AgeingAttachmentRule:
        forecast = (self.observe_at, self.predict_at, self.prior_shape, self.prior_rate)
        if any(forecast) and not all(forecast):
            raise ValueError("a forecast needs observe_at, predict_at, prior_shape and prior_rate together")
        return self



class IntensityRecursionRule(_Frozen):
    """The expected event rate of a self-exciting process driven from outside,
    in whole time steps (engine E5; no network; deterministic).

    xi[0] = ``shock`` + ``sensitivity`` * s[0], and for t = 1, 2, ...

        xi[t] = ``background`` + ``sensitivity`` * s[t]
                + ``kernel_scale`` * sum over lags 1..t of xi[t - lag] * (lag + ``kernel_cutoff``)^-(1 + ``kernel_exponent``),

    where s is the series named by ``promotion`` (0 beyond its end).
    """

    kind: Literal["intensity-recursion"] = "intensity-recursion"
    sensitivity: str
    kernel_scale: str
    kernel_cutoff: str
    kernel_exponent: str
    shock: str
    background: str
    promotion: str


# ------------------------------------- E1 rules: items tried by popularity
class PopularityMarketRule(_Frozen):
    """Items that are tried in proportion to their appeal and their current
    popularity, and adopted according to their quality (engine E1; no network).

    Several separate worlds hold the same items.  One trial in a world: an
    item i is picked with probability proportional to
    V(position of i) * (D_i + ``signal`` * A_i), where D_i counts the adoptions
    of i in that world so far, A_i is its appeal (scaled to sum to 1) and V is
    the availability of the place where i is shown.  The picked item is then
    adopted with probability q_i, its quality, which adds 1 to D_i.

    With ``condition`` set to its first choice the items of a world are shown
    in descending order of D_i (an item moves up only past items with fewer
    adoptions; the order before any adoption is random).  With the second
    choice nobody sees the counts: an item is picked with probability
    proportional to V(position) * A_i, the positions being drawn at random
    anew for every trial.

    All names are parameters: ``items`` (how many), ``worlds``, ``trials`` (per
    world; the run ends after them), ``signal``, and the three per-item or
    per-position lists ``appeal``, ``quality`` and ``availability`` (one number
    stands for the same value everywhere).
    """

    kind: Literal["popularity-market"] = "popularity-market"
    items: str
    worlds: str
    trials: str
    signal: str
    appeal: str
    quality: str
    availability: str
    condition: str
# ------------------------- E1 rules: contagion with non-exponential waiting times
class RenewalContagionRule(_Frozen):
    """Susceptible-infected-susceptible contagion in continuous time in which
    the times between infection attempts are not exponential (engine E1,
    undirected unweighted network; Van Mieghem and van de Bovenkamp 2013).

    An infected node is cured after an exponential time with rate
    ``recovery_rate``.  From the moment it is infected it makes, on each of its
    links separately, infection attempts at times that form a renewal process:
    the waiting times are independent draws from the ``waiting_time``
    distribution with shape parameter ``shape`` and mean 1 / ``infection_rate``.
    An attempt infects the neighbour if it is susceptible.  When the last
    infected node is cured it is infected again at once, so the infection never
    leaves the network.
    """

    kind: Literal["renewal-contagion"] = "renewal-contagion"
    states: tuple[str, str] = ("S", "I")
    infection_rate: str
    shape: str
    recovery_rate: str
    waiting_time: Literal["weibull"] = "weibull"


# ------------------------------ E1 rules: infection carried by routed packets
class TrafficEpidemicRule(_Frozen):
    """Susceptible-infected-susceptible contagion that travels only with
    routed packets (engine E1, undirected connected network, discrete time;
    Meloni, Arenas, Moreno 2009, unbounded delivery).

    At every time step ``flow`` x N packets are created with random origins and
    destinations; every packet in the network moves one hop along a shortest
    path to its destination and is removed on arrival.  A packet sent by an
    infected node infects the receiving node with probability ``infection``;
    an infected node recovers with probability ``recovery`` per step.
    """

    kind: Literal["traffic-epidemic"] = "traffic-epidemic"
    states: tuple[str, str] = ("S", "I")
    flow: str
    infection: str
    recovery: str
    routing: Literal["shortest-path"] = "shortest-path"
class FluxCascadeRule(_Frozen):
    """Loss of reactions that can no longer carry a steady flux (engine E8, on a
    directed two-sided network of metabolites and reactions).

    Nodes 0 .. ``metabolites`` - 1 are metabolites, the others reaction nodes;
    an arc metabolite -> reaction means the reaction consumes the metabolite,
    an arc reaction -> metabolite that it produces it.  After the removal of
    one or more reactions, every metabolite left without a producer or without
    a consumer is deleted, then every reaction linked to a deleted metabolite,
    and so on until nothing changes.  Metabolites without a producer or a
    consumer in the intact network, and those listed in ``reservoirs``, are
    exempt.  ``reversible`` names the choice parameter that says whether two
    reaction nodes whose arcs are mirror images are the two halves of one
    reversible reaction; if so, a half is deleted when the other half is the
    only producer or the only consumer of a metabolite.
    """

    kind: Literal["flux-cascade"] = "flux-cascade"
    metabolites: str
    reservoirs: str
    reversible: str


class ActivityEnergyRule(_Frozen):
    """An activity field coupled to a conserved energy field on a square lattice
    (engine E1, no input network): the Langevin equations

        d rho/dt = (a + omega E) rho - b rho^2 - c rho^3 + D lap(rho) + sigma sqrt(rho) xi,
        d E/dt   = D lap(rho)

    (di Santo, Burioni, Vezzani, Muñoz 2016, Eq. 2).  ``ensemble`` names the
    choice parameter that selects ``self-organized`` (open boundaries; a random
    site is given a little activity and energy whenever all activity has died,
    and one step is the avalanche that follows) or ``fixed-energy`` (periodic
    boundaries, no driving; one step is one unit of time).  The other
    parameters have fixed names: a, b, c, omega, diffusion, noise, side, kick,
    dt, initial_energy and initial_density.
    """

    kind: Literal["activity-energy"] = "activity-energy"
    ensemble: str
# --------------------------- E1 rule: a threshold network rewired by node activity
class ActivityRewiringRule(_Frozen):
    """A directed network of threshold units that rewires itself: quiet nodes
    gain a link, active nodes lose one (engine E1, no input network).

    The model starts from ``nodes`` nodes with ``connectivity`` x ``nodes``
    links placed at random, each with a weight +1 or -1.  Node states are +1
    or -1 and all nodes are updated together: a node takes the sign of the
    sum, over the links it receives, of weight x state of the sender.  A sum
    of exactly zero gives +1 (``zero_sum`` = ``plus``) or leaves the node as
    it is (``keep``).  One step: draw the states at random
    and update until a state of the whole network comes back, at most
    ``max_updates`` times; draw one node; if it kept one state over the
    attractor (over the last half of the updates if none was found) it
    receives a link of random sign from a random node it has no link from,
    otherwise it loses one of the links it receives.  With ``sign_noise`` one
    random link of the network then changes sign.
    """

    kind: Literal["activity-rewiring"] = "activity-rewiring"
    nodes: str
    connectivity: str
    max_updates: str
    zero_sum: Literal["plus", "keep"] = "plus"
    sign_noise: bool = True


# ------------------------------ E9 rule: one walker that explores and returns
class ExplorationReturnRule(_Frozen):
    """One individual moving between locations in the plane: it either
    explores a new location or returns to an old one in proportion to its
    earlier visits (engine E9, no network).

    The individual starts at one location, counted as visited once.  It waits
    a time drawn from a density falling as (waiting time)^-(1 + ``wait_exponent``)
    and then moves.  With S locations visited so far, it goes with probability
    ``rho`` x S^-``gamma`` to a new location, at a distance drawn from a
    density falling as (distance)^-(1 + ``jump_exponent``) in a uniformly
    random direction from where it is; otherwise it goes to one of the S
    known locations, each with probability equal to its share of all visits
    so far.  Both densities are pure power laws above 1, which sets the units
    of time and length.
    """

    kind: Literal["exploration-return"] = "exploration-return"
    rho: str
    gamma: str
    jump_exponent: str
    wait_exponent: str


# ------------------------ E9 rule: payments queued until funds arrive (banks)
class PaymentQueueRule(_Frozen):
    """Banks on a network pass unit payments to their neighbours and queue
    the instructions they have no funds for (engine E9, undirected network).

    A bank with k neighbours starts with deposits ``deposits_per_link`` x k
    and a balance ``liquidity`` x sqrt(k), a fractional part being one more
    unit with that probability.  Every unit of deposit turns into a payment
    instruction at the rate 1 / ``deposits_per_link``, so a bank at its
    initial deposits receives one instruction per neighbour per unit of time;
    the instruction takes one unit from the bank's deposits and names one of
    its neighbours, each equally likely.  A bank with a balance of at least
    one pays at once: one unit moves from its balance to the neighbour's
    balance and deposits.  Otherwise the instruction waits in the bank's
    queue.  A bank that receives a payment while it has instructions waiting
    pays one of them at once, which can let the receiver pay one of its own,
    and so on: a settlement cascade.
    """

    kind: Literal["payment-queue"] = "payment-queue"
    liquidity: str
    deposits_per_link: str


# ------------- E4 rule: particles that react inside nodes and hop between them
class ReactionDiffusionRule(_Frozen):
    """Particles of two kinds on the nodes of a network; any number may share
    a node (engine E4; undirected, unweighted graph; discrete time).

    A particle is passive (``states[0]``) or active (``states[1]``).  Every
    time step has two parts.  Reaction, in all nodes at once: each active
    particle becomes passive with probability ``decay``; each passive particle
    in a node that held b active particles at the start of the step becomes
    active with probability 1 - (1 - r)^b, where r is ``contact`` (reaction
    ``type-I``: a passive particle can react with every active particle of its
    node) or ``contact`` divided by the number of particles in the node
    (``type-II``: a fixed number of contacts per particle).  Diffusion: every
    active particle moves to a neighbour of its node chosen with equal
    probability; passive particles do the same when the choice parameter
    named by ``passive_moves`` is ``yes`` and stay where they are when it is
    ``no``.  The number of particles is ``density`` times the number of nodes,
    rounded, of which the share ``active_share`` (rounded to whole particles)
    starts active; every particle starts on a node drawn with equal
    probability.  A run ends when no active particle is left.

    ``reaction`` names a choice parameter with the values ``type-I`` and
    ``type-II``.  All other names are parameters too.
    """

    kind: Literal["reaction-diffusion"] = "reaction-diffusion"
    states: tuple[str, str]
    decay: str
    contact: str
    density: str
    active_share: str
    reaction: str
    passive_moves: str
# --------------------------- E1 rule: load passed down a layered lattice
class LoadPropagationRule(_Frozen):
    """Load passed down a regular lattice of layers in random fractions
    (engine E1; no network: the lattice is part of the model).

    Every site of a layer rests on the same number N of sites of the layer
    below.  The load on site j of layer D + 1 is its own weight, 1, plus a
    fraction q_ij of the load on each of the N sites i of layer D that rest
    on it: w(D + 1, j) = 1 + sum over i of q_ij w(D, i).  The N fractions
    that leave one site are drawn together, sum to 1, and are independent of
    those of every other site and layer.  Every site of the top layer
    (depth 1) carries 1.

    ``lattice`` names a choice parameter: ``chain`` (N = 2: site i of a ring
    rests on sites i and i + 1 of the layer below) or ``fcc`` (N = 3: site
    (x, y) of a periodic triangular layer rests on (x, y), (x + 1, y) and
    (x, y + 1) of the layer below).  ``width`` names the number of sites along
    one side of a layer and ``depth`` the layer at which the run ends.

    ``fractions`` names a choice parameter for how the N fractions of a site
    are drawn: ``uniform`` (uniformly on all sets of N non-negative numbers
    that sum to 1), ``power`` (density proportional to the product of
    q^(r - 1) on the same sets, r the parameter named by ``exponent``),
    ``two-value`` (one of the N, chosen at random, gets 1 - (N - 1) q0 and
    each of the others q0, the parameter named by ``small``) and
    ``three-piece`` (N = 3 only: with probability ``point`` one site below
    gets everything; with probability ``line`` one gets nothing and the other
    two share uniformly; otherwise ``uniform``).

    One step of the engine is one layer; the time axis is the depth.
    """

    kind: Literal["load-propagation"] = "load-propagation"
    lattice: str
    width: str
    depth: str
    fractions: str
    exponent: str
    small: str
    point: str
    line: str
# ------------------- E2 rule: failures through commonly held assets (banks)
class PortfolioContagionRule(_Frozen):
    """Banks fail when the assets they hold lose too much value, and a failed
    bank sells everything it holds, which lowers those assets' prices (engine
    E2; a directed two-sided network with an arrow from each bank to every
    asset it holds).

    The weight of an arrow is the amount the bank holds of the asset, valued
    at the initial price 1; without weights every bank holds the same total,
    split equally over its assets.  The price of an asset of which the share
    x has been sold is ``(1 - s) exp(-impact * x)``, s being the initial
    devaluation of a shocked asset (0 for the others) and x the holdings of
    the failed banks over the holdings of all banks.  A bank is insolvent when
    its loss, the sum over its assets of amount x (1 - price), exceeds its
    equity, which is its total holdings divided by ``leverage``.  One step:
    every bank that is insolvent at the current prices fails and sells, and
    the prices are computed anew.  A failed bank stays failed.  A run starts
    from nodes that are shocked: a bank fails, an asset is devalued by the
    share ``shock``; nodes drawn at random come from the side named by the
    choice parameter ``shock_side``.  The parameter ``banks`` says how many
    of the first nodes are banks (0: those recorded by the generator of the
    network, or else the nodes that hold something).
    """

    kind: Literal["portfolio-contagion"] = "portfolio-contagion"
    leverage: str
    impact: str
    shock: str
    shock_side: str
    banks: str
# ------------------ E1 rule: one system hopping between traps (no network)
class TrapHoppingRule(_Frozen):
    """One system that hops between traps whose lifetimes have a power-law
    distribution (engine E1, no network; all traps equally accessible).

    The system has ``states`` traps.  Each has a fixed lifetime drawn from the
    density x τ0^x τ^-(1 + x) for τ >= τ0, x being ``exponent`` and τ0
    ``shortest``.  The system leaves a trap of lifetime τ at the rate 1 / τ
    and lands in one of the other traps, each equally likely.  It starts in a
    random trap.  ``waiting_time`` does not change the hopping: it is the
    moment at which the run notes the trap occupied, to report how long
    afterwards that trap is left.
    """

    kind: Literal["trap-hopping"] = "trap-hopping"
    states: str
    exponent: str
    shortest: str
    waiting_time: str


# ------------- E12 rules: populations that build their own structure (no network)
class CatalyticNetworkRule(_Frozen):
    """A directed graph of catalytic links between species that evolves by
    replacing the least fit species (engine E12, no input network).

    ``species`` species start with a random graph in which each species
    catalyses each other one with probability ``links_per_node`` /
    (``species`` - 1).  With the graph held fixed the populations follow
    dy_i/dt = sum of y_j over the catalysts j of i (minus a common dilution),
    and the relative populations settle to an attractor.  At every step one
    of the species with the smallest relative population there (``selection``
    ``least-fit``), or any species (``random``), loses all its links and gets
    new ones with the same probability.
    """

    kind: Literal["catalytic-network"] = "catalytic-network"
    species: str
    links_per_node: str
    selection: str


class TangledNatureRule(_Frozen):
    """Individuals with a genome of two-valued genes whose chance to reproduce
    depends on which other genomes are present (engine E12, no network;
    asexual reproduction).

    Every pair of genomes is coupled with probability ``coupled_share``, with
    strengths uniform on [-``coupling_range``, ``coupling_range``] for each of
    the ``genes`` genes and each direction.  One time step removes a random
    individual with probability ``kill`` and then replaces a random
    individual by two copies with probability 1 / (1 + exp(-H)), H being the
    mean coupling it receives from the population minus ``crowding`` times
    the population size; every gene of a copy flips with probability
    ``mutation``.  The run starts with ``initial_population`` identical
    individuals.
    """

    kind: Literal["tangled-nature"] = "tangled-nature"
    genes: str
    crowding: str
    kill: str
    mutation: str
    coupling_range: str
    coupled_share: str
    initial_population: str


# ------------- rules of the cooperation package (E2 signed cascade, E1 best reply, E1 tags)
class SignedCascadeRule(_Frozen):
    """An independent cascade in which an activated node is positive or
    negative (engine E2; directed or undirected graphs).

    Every node is neutral, positive or negative, and an activated node never
    changes again.  The starting nodes are activated at round 0: each is
    positive with probability ``quality`` and negative otherwise.  In each
    round every node activated in the round before tries once to activate
    each neutral out-neighbour; an attempt along an edge succeeds with that
    edge's probability, independently.  The attempts on one target are made
    in a uniformly random order and the first that succeeds activates it.  A
    node activated by a negative node is negative; a node activated by a
    positive node is positive with probability ``quality`` and negative
    otherwise.  The choice parameter ``probability_source`` says where the
    edge probabilities come from: ``inverse-in-degree`` (1 / in-degree of the
    target), ``uniform`` (the parameter ``probability`` on every edge) or
    ``edge-weights``.
    """

    kind: Literal["signed-cascade"] = "signed-cascade"
    probability: str
    probability_source: str
    quality: str


class BestResponseRule(_Frozen):
    """Every node sets a non-negative level to its best reply to its
    neighbours' levels, all nodes at once (engine E1; undirected graphs).

    The best reply of node i is ``max(0, target - substitutability * sum of
    the neighbours' levels)``: a node supplies only what its neighbours leave
    short of the target.  One step replaces every level by the best reply to
    the levels of the step before.  The starting nodes begin at ``target``
    and the others at 0; then an independent number drawn uniformly between
    -``perturbation`` and +``perturbation`` is added to every level, and a
    negative result is set to 0.  The run ends when a step changes nothing
    (an equilibrium) or returns exactly to the levels of two steps before (a
    cycle of two profiles, which would repeat for ever).
    """

    kind: Literal["best-response"] = "best-response"
    target: str
    substitutability: str
    perturbation: str


class TagDonationRule(_Frozen):
    """A population whose agents donate to others with a similar tag and
    copy better-scoring agents (engine E1, no network; pairs are drawn from
    the whole population).

    Each of ``agents`` agents has a tag in [0, 1] and a tolerance >= 0, both
    uniform on [0, 1] at the start.  One step is one generation.  Every agent
    is paired ``pairings`` times with another agent drawn at random (with
    replacement over the pairings) and donates if the two tags differ by at
    most its own tolerance; a donation costs the donor ``cost`` and gives the
    other ``benefit``.  Then every agent is compared with another agent drawn
    at random, and its place in the next generation is taken by a copy of the
    one with the higher score (its own copy when the scores are equal).  Each
    copy gets a new tag, uniform on [0, 1], with probability ``tag_mutation``
    and, independently with probability ``tolerance_mutation``, has Gaussian
    noise of standard deviation ``tolerance_noise`` added to its tolerance (a
    negative result is set to 0).
    """

    kind: Literal["tag-donation"] = "tag-donation"
    agents: str
    pairings: str
    cost: str
    benefit: str
    tag_mutation: str
    tolerance_mutation: str
    tolerance_noise: str
# ------------------------------------------------ E1 rules: learning in games
class MatrixGameRule(_Frozen):
    """Every node plays the same two-person matrix game with each of its
    neighbours and changes its strategy by a learning procedure (engine E1,
    on an undirected static graph without link weights).

    ``payoffs`` names a vector parameter: the K x K payoff matrix G written
    row by row, G[v][w] being what a player using strategy v gets from one
    neighbour using strategy w.  A node uses one strategy against all its
    neighbours and its payoff is the sum over them.  ``states`` are the names
    of the strategies of the default matrix (with another K the strategies
    are numbered).  ``start`` names a choice parameter: ``seeded`` starts the
    initially chosen nodes on strategy 1 and all others on strategy 0;
    ``uniform`` gives every node a strategy drawn uniformly at random.

    ``procedure`` is how strategies change:

    * ``log-linear``  Continuous time.  Every node revises at the moments of
      its own Poisson stream of rate 1.  A revising node picks strategy v with
      probability proportional to exp(beta x its payoff from v against its
      neighbours' current strategies); ``sensitivity`` names beta.  One step
      of the engine is one unit of time.  There is no end state.
    * ``regret-matching``  Discrete periods, all nodes at once.  After t
      periods a node that last played j switches to k with probability
      max(D(j, k), 0) / mu, D(j, k) being the gain in its average payoff over
      the t periods had it played k in every period in which it played j;
      otherwise it repeats j.  mu is the parameter named by ``inertia`` times
      (K - 1) x (largest number of neighbours) x (largest payoff difference
      between two strategies against the same strategy), the smallest value
      for which the probabilities are always valid.  One step is one period.
      A run ends when play has reached a state that can never change again.

    * ``attraction``  Discrete periods, all nodes at once.  Every node keeps
      one attraction per strategy and all nodes share an experience weight N.
      In a period every node picks strategy j with probability proportional
      to exp(lambda x its attraction to j) (``sensitivity`` names lambda);
      then N becomes rho x N + 1 and every attraction becomes
      (phi x old N x old attraction + w x payoff) / new N, the payoff being
      what the strategy earned or would have earned against the neighbours'
      play of the period and w being 1 for the strategy played and delta for
      the others.  ``decay`` names phi, ``experience_decay`` rho,
      ``imagination`` delta, ``initial_experience`` N before the first period
      and ``initial_attractions`` a vector parameter with the attractions
      before the first period (one per strategy, or one number for all).
      Play has no free initial condition (``start`` is not used): the first
      period is drawn from the initial attractions.  There is no end state.

    ``default_steps`` is the number of steps of a run that gives no limit.
    """

    kind: Literal["matrix-game"] = "matrix-game"
    procedure: Literal["log-linear", "regret-matching", "attraction"]
    states: tuple[str, ...]
    payoffs: str
    start: str = ""
    sensitivity: str = ""
    inertia: str = ""
    default_steps: int | None = None
    decay: str = ""
    experience_decay: str = ""
    imagination: str = ""
    initial_experience: str = ""
    initial_attractions: str = ""

    @model_validator(mode="after")
    def _check(self) -> MatrixGameRule:
        if len(self.states) < 2 or len(set(self.states)) != len(self.states):
            raise ValueError("needs at least two different strategies")
        needed = {"log-linear": ("sensitivity", "start"), "regret-matching": ("inertia", "start"),
                  "attraction": ("sensitivity", "decay", "experience_decay", "imagination",
                                 "initial_experience", "initial_attractions")}[self.procedure]
        for name in needed:
            if not getattr(self, name):
                raise ValueError(f"{self.procedure} needs the field {name}")
        return self


class NeighbourLearningRule(_Frozen):
    """Agents that choose between a known action and a new one of unknown
    quality, learning from their own trials and those of the agents they
    observe (engine E1, on a static graph without link weights).

    The new action pays 1 with probability q and 0 otherwise.  It is either
    good (q is the parameter named by ``success``, above 1/2) or bad
    (q = 1 - that value); the known action pays 1 or 0 with probability 1/2
    and teaches nothing.  ``truth`` names a choice parameter saying which is
    the case (``better`` or ``worse``).  Every agent holds a belief: its
    probability that the new action is good.

    Time is discrete.  In every period each agent takes the new action if its
    belief is at least 1/2 and the known action otherwise; then it sees the
    outcomes of its own trial and of the trials of the agents it observes (on
    an undirected graph its neighbours, on a directed graph the nodes its
    links point to) and updates its belief by Bayes' rule.  Agents draw no
    conclusion from what others choose, only from the outcomes.

    Starting beliefs: the initially chosen nodes hold the parameter named by
    ``prior_seeded`` and all others ``prior_others``; with init mode
    ``values`` the starting belief of every node is given.  One step of the
    engine is one period.  A run ends when nobody takes the new action (no
    belief can change any more).  ``states`` are the names of the two
    actions; ``default_steps`` is the number of steps of a run that gives no
    limit.
    """

    kind: Literal["neighbour-learning"] = "neighbour-learning"
    states: tuple[str, str]
    success: str
    truth: str
    prior_seeded: str
    prior_others: str
    default_steps: int | None = None
# ------------------------------------------------ banking package (batch 12)
class DepositRunRule(_Frozen):
    """Banks that hold deposits in one another and face a liquidity shock
    (engine E11, :mod:`unde.engines.e11_deposits`; Allen & Gale, 'Financial
    Contagion').

    Every bank has one unit of deposits from its own consumers, ``short_asset``
    in the short asset and the rest in the long asset, which returns
    ``long_return`` at the last date or ``scrap_value`` if liquidated early.  A
    share ``early_fraction`` of consumers withdraws at the middle date, a share
    ``early_fraction`` + ``shock`` in the banks where the run starts.  A link
    is a deposit of size ``deposit`` (or of the link's weight) that one bank
    holds in another.  The fields name the parameters.
    """

    kind: Literal["deposit-run"] = "deposit-run"
    long_return: str
    scrap_value: str
    early_fraction: str
    short_asset: str
    shock: str
    deposit: str


class LeverageCycleRule(_Frozen):
    """One leveraged investor with a risk-based leverage target and one
    unleveraged noise trader in the market for one asset (engine E4,
    :mod:`unde.engines.e4_leverage`; the variable equity model of Aymanns &
    Farmer, 'The dynamics of the leverage cycle', Sec. 4.2).  No network.
    The fields name the parameters.
    """

    kind: Literal["leverage-cycle"] = "leverage-cycle"
    riskiness: str
    memory: str
    cyclicality: str
    risk_offset: str
    equity_target: str
    initial_leverage: str
    bank_weight: str
    initial_ownership: str
    equity_adjustment: str
    reversion: str
    noise: str
    policy_strength: str
    policy_relaxation: str
    policy_memory: str
    initial_variance: str
# ------------- E2 rule: one bank and its depositors (finance2 package, batch 13)
class DemandDepositRule(_Frozen):
    """Depositors of one bank who each decide whether to withdraw early
    (engine E2, :mod:`unde.engines.e2_deposit`; Diamond & Dybvig, 'Bank Runs,
    Deposit Insurance, and Liquidity', Secs. II and III).  No network.

    ``depositors`` depositors hold one unit each; a share ``impatient_share``
    must consume early, the others can wait.  The bank's asset returns
    ``long_return`` per unit if held to the last period and 1 if liquidated
    early.  A withdrawal in the middle period is paid ``promise`` per unit,
    in the random order of the line, until the bank's assets are gone
    (Eq. 2) or until the share ``suspension`` of all deposits has been paid
    (Sec. III); what is left is shared by the others in the last period
    (Eq. 3).  ``anticipated`` is the share of deposits that depositors expect
    to be withdrawn.  The fields name the parameters.
    """

    kind: Literal["demand-deposit"] = "demand-deposit"
    depositors: str
    long_return: str
    promise: str
    impatient_share: str
    suspension: str
    anticipated: str
# ------------- E4 rule: growth and dispersal in generations on a line
class IntegrodifferenceRule(_Frozen):
    """A population density N_t(x) on a line that changes in whole generations
    (engine E4; no network; discrete time, continuous space):

        N_(t+1)(x) = integral of k(x - y) f(N_t(y)) dy,

    growth f at every point, then dispersal with the kernel k, a probability
    density of the distance moved (Kot, Lewis, van den Driessche 1996, Eq. 6).
    The line is an evenly spaced grid and the integral the extended
    trapezoidal rule.

    ``growth`` names a choice parameter with the values ``beverton-holt``,
    ``ricker``, ``linear`` and ``allee-step``; ``kernel`` one with the values
    ``normal``, ``laplace``, ``root-exponential`` and ``cauchy``; ``start`` one
    with the values ``point`` (a point source at the origin) and ``interval``
    (the capacity on an interval around the origin).  The formulas are in
    ``unde.engines.e4_dispersal``.
    """

    kind: Literal["integrodifference"] = "integrodifference"
    growth: str
    kernel: str
    start: str
# ------------------ E13 rule: conductances that adapt to the flow they carry
class AdaptiveFlowRule(_Frozen):
    """A flow network whose edge conductivities grow with the flux they carry
    and decay otherwise (engine E13; an undirected network whose link weights
    are the tube lengths, 1 without weights).

    One unit of flux enters at a source node and leaves at a sink node (the
    two initial nodes).  The node pressures solve Kirchhoff's equations with
    the conductance D / L on every edge; the flux on an edge is Q = (D / L)
    times the pressure difference.  The conductivities follow
    dD/dt = f(|Q|) - D, advanced by the semi-implicit step
    D <- (D + dt f(|Q|)) / (1 + dt) with dt named by ``step``.  The choice
    parameter ``response`` selects f: ``power`` Q^mu or ``saturating``
    (1 + a) Q^mu / (1 + a Q^mu), with mu named by ``exponent`` and a by
    ``saturation``.  Initial conductivities are uniform between ``start_low``
    and ``start_high`` unless given.  ``open_above`` is the conductivity above
    which a tube is reported as remaining; it does not change the dynamics.
    """

    kind: Literal["adaptive-flow"] = "adaptive-flow"
    response: str
    exponent: str
    saturation: str
    step: str
    start_low: str
    start_high: str
    open_above: str


# ------------------ E13 rule: the nonlinear power balance at every node
class PowerFlowRule(_Frozen):
    """The AC power flow equations on a network of lines (engine E13; an
    undirected network whose link weights are the line susceptances 1/x, 1
    without weights).

    Every node has a complex voltage V; the power fed in at node i is
    S_i = P_i + iQ_i = V_i conj((Y V)_i) with the admittance matrix Y of the
    network.  ``active`` and ``reactive`` name the vectors of given P and Q
    (one value per node); ``voltage`` names the vector of voltage set-points:
    a positive entry makes the node voltage-controlled (its magnitude is
    held, its Q follows), 0 leaves the voltage to be solved for.  In every
    connected part the voltage-controlled node with the largest P is the
    slack node (angle 0; its P follows).  ``resistance_ratio`` names the
    ratio r/x of every line.  The equations are solved by Newton's method,
    one iteration per step, until none is off by more than ``tolerance``.
    """

    kind: Literal["ac-power-flow"] = "ac-power-flow"
    active: str
    reactive: str
    voltage: str
    resistance_ratio: str
    tolerance: str
# ------------------------------- E1 rule: a walk that reinforces what it uses
class ReinforcedWalkRule(_Frozen):
    """A random walk whose links gain weight when the walker crosses them
    (engine E1; an undirected network).  One step of the engine is one step
    of the walk.

    Every link has a weight, 1 at the start (the link's weight, if the network
    has weights).  The walker moves to a neighbour with probability
    proportional to the weight of the link to it.  ``increment`` names the
    amount added to the weight of the link just crossed: with ``scheme``
    ``every`` at every crossing, in either direction; with ``once`` only the
    first time the link is crossed.

    ``states`` names a node not yet visited, a visited node and the walker's
    node.
    """

    kind: Literal["reinforced-walk"] = "reinforced-walk"
    states: tuple[str, str, str]
    increment: str
    scheme: Literal["every", "once"] = "every"


# ---------------------------------------- E4 rule: the wave equation on a graph
class GraphWaveRule(_Frozen):
    """A wave equation for a displacement u on an undirected network, started
    at rest (du/dt = 0) from given displacements of the nodes (engine E4).
    ``speed`` names the parameter c.  Link weights, if any, are the weights
    a_e of the links; every link has length 1.

    * ``vertex``: one equation per node, d2u_v/dt2 = -c^2 sum_e a_e (u_v - u_w)
      over the links e = {v, w} of v: masses on the nodes joined by springs.
      Continuous time; a run needs an end time.
    * ``edge``: the links are strings of length 1 joined at the nodes;
      d2u/dt2 = c^2 d2u/dx2 along every string, u is continuous at a node and
      the weighted slopes of the strings that meet there add up to zero.  The
      displacements of the nodes are followed at the times k / c, k = 0, 1,
      2, ..., where they are T_k(A~) u(0): T_k the Chebyshev polynomial and A~
      the adjacency matrix with every row divided by its sum.  One step of the
      engine is one such time.

    ``states`` names a node with displacement exactly zero, above zero and
    below zero.
    """

    kind: Literal["graph-wave"] = "graph-wave"
    form: Literal["vertex", "edge"]
    speed: str
    states: tuple[str, str, str]


# ---------------------------- E10 rule: first arrival of a front on a lattice
class FastMarchingRule(_Frozen):
    """First arrival time T of a front that moves with a given positive speed
    F at every point of a square or cubic lattice (engine E10; a graph made by
    the ``lattice`` generator with two or three sides).  T solves the upwind
    difference form of |grad T| F = 1,

        sum over the axes of max(T - T_a, T - T_b, 0)^2 = (h / F)^2,

    T_a and T_b being the values at the two neighbours along the axis and h
    the spacing named by ``spacing``.  ``speed`` names the parameter F (one
    value, or one per node).

    The points are accepted one by one in the order of their arrival times
    (one per step of the engine): the point of the narrow band with the
    smallest trial value is accepted, its neighbours not yet accepted join
    the narrow band, and their values are recomputed from the equation above
    (largest solution).  ``front`` says where the front starts: ``row`` on all
    points whose last coordinate is 0, ``nodes`` on the initial nodes of the
    run.

    ``states`` names a point far away, in the narrow band and accepted.
    """

    kind: Literal["fast-marching"] = "fast-marching"
    front: Literal["row", "nodes"]
    speed: str
    spacing: str
    states: tuple[str, str, str]
# ------------------------- E3 rule: equilibrium of a linear-quadratic game
class ComplementsGameRule(_Frozen):
    """The equilibrium of a game in which every node chooses an effort
    x_i >= 0 and gets alpha x_i - (beta + gamma) x_i^2 / 2
    - gamma x_i sum_{j != i} x_j + lambda x_i sum_j g_ij x_j, with g_ij the
    weight of the link from i to j (1 without weights) (engine E3; a static
    graph, directed or not, with non-negative weights).

    With a = lambda / beta and b = (I - a G)^-1 1 = sum_k a^k G^k 1 (the
    number of walks leaving each node, a walk of length k counted a^k times),
    the only equilibrium is x = alpha b / (beta + gamma sum(b)), provided
    beta > lambda x (largest eigenvalue of G).  ``benefit``, ``concavity``,
    ``substitution`` and ``complementarity`` name alpha, beta, gamma and
    lambda.

    The model has no time.  One step of the engine adds the walks one link
    longer to the sum (b <- 1 + a G b, started from b = 1), and a run ends
    when the term added no longer changes the sum; the scalars and node values
    reported come from a direct solution of the linear system.
    """

    kind: Literal["complements-game"] = "complements-game"
    benefit: str
    concavity: str
    substitution: str
    complementarity: str


# --------------- E3 rule: aggregate output of a multi-sector production economy
class ProductionNetworkRule(_Frozen):
    """Aggregate output of a static economy of n sectors with Cobb-Douglas
    technologies linked by input-output shares (engine E3; a static graph,
    directed or not, with non-negative weights).

    A link from i to j of weight g_ij says that sector i supplies sector j.
    The input shares of sector j are w_ji = (1 - s_j) g_ij / sum_k g_kj and
    w_jj = s_j, with s_j the share of its own product in its inputs
    (``own_share``; a sector that nobody supplies uses its own product only,
    s_j = 1), so that the shares of every sector add up to one.  With alpha
    the share of labour (``labour_share``), the influence vector is
    v' = (alpha / n) 1' [I - (1 - alpha) W]^-1 and the logarithm of real value
    added is y = sum_i v_i eps_i, where eps_i are independent sector shocks
    with mean 0 and standard deviation ``shock_sd``, drawn from the law named
    by the choice parameter ``shock_law`` (``normal``, ``uniform`` or
    ``laplace``).

    The model has no time.  One step of the engine adds one more order of
    interconnection to the series v' = (alpha / n) 1' sum_k (1 - alpha)^k W^k,
    and a run ends when the term added no longer changes the sum; the scalars
    and node values reported come from a direct solution of the linear system.
    """

    kind: Literal["production-network"] = "production-network"
    labour_share: str
    shock_sd: str
    shock_law: str
    own_share: str


# ---------------- E4 rule: beliefs from private signals and neighbours' beliefs
class SocialLearningRule(_Frozen):
    """Agents that hold a belief (a probability for each of K possible states
    of the world) and in every period mix the Bayesian update of their own
    belief on a private signal with the beliefs their neighbours held before
    (engine E4; a static graph, directed or not, weights allowed).

    mu_i(t+1) = a_ii BU(mu_i(t); signal) + sum_j a_ij mu_j(t).  A link from i
    to j means that i listens to j.  a_ii is the parameter named by
    ``self_reliance`` (one number or one per node; 1 for a node that listens
    to nobody) and the rest, 1 - a_ii, is shared among the nodes i listens to
    in proportion to the link weights (equally without weights).

    Signals.  Every agent sees one of two signals in a period, independently
    of the others and of the past.  Agent i has one *marked* state,
    1 + (i mod (K - 1)): its signal is the first one with probability
    ``signal_marked`` if the marked state is the true one and with probability
    ``signal_other`` in every other state (each one number or one per node),
    so an agent can only tell its marked state from the rest.  ``n_states``
    names K and ``truth`` the index of the true state.

    ``start`` names a choice parameter: ``uniform`` gives every agent equal
    beliefs in all states; ``seeded`` does so for the initially chosen nodes
    only, the others giving the true state no probability at all and equal
    beliefs in the rest.  ``states`` are the names of the states of the world
    for the default K (with another K they are numbered); a node's state is
    the state of the world it finds most likely.  ``default_steps`` is the
    number of periods of a run that gives no limit.
    """

    kind: Literal["social-learning"] = "social-learning"
    states: tuple[str, ...]
    n_states: str
    truth: str
    self_reliance: str
    signal_marked: str
    signal_other: str
    start: str
    default_steps: int | None = None


# ---------------- E1 rules: epidemic with local and global contacts (households)
class TwoLevelMixingRule(_Frozen):
    """Susceptible-infective-removed epidemic with two levels of mixing in
    continuous time (engine E1; Ball, Mollison, Scalia-Tomba 1997, Sec. 3.1).

    An infected individual stays infective for a period drawn from the
    distribution named by the choice parameter ``period`` (``exponential``,
    ``constant`` or ``gamma`` with shape ``period_shape``) with mean
    ``period_mean``, and is then removed for good.  While infective it makes
    contact with every one of its local neighbours at the points of a Poisson
    process of rate ``local_rate``, and with every other individual of the
    whole population at the points of a Poisson process of rate
    ``global_rate`` / N.  A contact infects a susceptible.  The local
    neighbours are the other members of the individual's group (a hypergraph
    in which every node is in exactly one group: households) or its neighbours
    in a static undirected graph (the source's overlapping neighbourhoods,
    such as a ring).
    """

    kind: Literal["two-level-mixing"] = "two-level-mixing"
    states: tuple[str, str, str] = ("S", "I", "R")
    local_rate: str
    global_rate: str
    period: str
    period_mean: str
    period_shape: str


# ------------- E5 rules: self-exciting point process in the plane and in time
class SpatialHawkesRule(_Frozen):
    """A self-exciting point process of events with a place and a time
    (engine E5, no network; Reinhart 2018, Eq. 2 with the triggering function
    of his Sec. 4.2).

    The conditional intensity at place s and time t is
    ``background`` inside the rectangle [0, ``width``] x [0, ``height``] (0
    outside) plus, for every earlier event at (s_i, t_i),
    g(s - s_i, t - t_i) = m / (2 pi omega sigma^2) exp(-(t - t_i) / omega)
    exp(-|s - s_i|^2 / (2 sigma^2)), with m = ``offspring``, omega = ``decay``
    and sigma = ``bandwidth``.  Equivalently (the cluster form, Reinhart's
    Algorithm 5): background events form a Poisson process, and every event
    has a Poisson(m) number of offspring, each after an exponential delay with
    mean omega at a Gaussian displacement with standard deviation sigma per
    coordinate.
    """

    kind: Literal["spatial-hawkes"] = "spatial-hawkes"
    background: str
    offspring: str
    decay: str
    bandwidth: str
    width: str
    height: str


class MarkedHawkesRule(_Frozen):
    """A self-exciting point process in time whose events carry a magnitude
    (engine E5, no network; the epidemic-type model of Ogata 1988, Eq. 17
    with the response function of Eq. 14).

    The conditional intensity at time t is ``background`` plus, for every
    earlier event at time t_i with magnitude m_i,
    K exp(beta (m_i - M_r)) / (t - t_i + c)^p, with K = ``productivity``,
    beta = ``magnitude_effect``, M_r = ``reference``, c = ``offset`` and
    p = ``exponent``.  Magnitudes are independent of the past and exceed M_r
    by an exponentially distributed amount: P(magnitude > M) =
    10^(-b (M - M_r)) with b = ``magnitude_slope`` (the source's Eqs. 2
    and 3).
    """

    kind: Literal["marked-hawkes"] = "marked-hawkes"
    background: str
    productivity: str
    offset: str
    exponent: str
    magnitude_effect: str
    magnitude_slope: str
    reference: str


class LogGaussianCoxRule(_Frozen):
    """A Cox process in the unit square whose intensity is the exponential of
    a stationary Gaussian field (engine E5, no network; Moller, Syversveen,
    Waagepetersen 1998, Eq. 1, simulated on a grid as in their Sec. 6).

    The field has mean ``mean``, variance ``variance`` and the isotropic
    correlation function named by ``correlation`` at the distance divided by
    ``scale``.  Given the field, the points form a Poisson process whose
    intensity in a grid cell is the exponential of the field's value at the
    centre of the cell; ``grid`` is the number of cells per side.
    """

    kind: Literal["log-gaussian-cox"] = "log-gaussian-cox"
    mean: str
    variance: str
    scale: str
    correlation: str
    grid: str
# ------------------------------- E9 rule: a limit order book fed by random orders
class OrderBookRule(_Frozen):
    """A continuous double auction in which orders are placed and cancelled at
    random (engine E9, no network).

    Orders all have ``order_size`` shares and prices lie ``tick`` apart.  Market
    orders arrive at ``market_rate`` shares per unit of time, half buying and
    half selling, and each removes one stored order at the best opposite
    price.  Limit buy orders arrive at ``limit_density`` shares per unit of
    price and of time at every price below the best ask, limit sell orders at
    the same density at every price above the best bid.  Every stored order is
    cancelled at ``cancel_rate`` per unit of time.  ``levels`` is the number of
    price levels the simulation keeps around the best prices (the price axis
    of the model has no end).
    """

    kind: Literal["order-book"] = "order-book"
    market_rate: str
    limit_density: str
    cancel_rate: str
    order_size: str
    tick: str
    levels: str
# ---------------------- E3 rules: averaging, consensus and two-layer opinions
class GossipAveragingRule(_Frozen):
    """Asynchronous pairwise averaging of one real number per node (engine E3;
    an undirected static graph without isolated nodes).

    At every clock tick one node i, chosen uniformly at random, contacts node
    j with probability P_ij, and both replace their values by the mean of the
    two: x <- (I - (e_i - e_j)(e_i - e_j)^T / 2) x.  ``contact`` names a
    choice parameter that fixes the matrix P:

    * ``natural``  P_ij = (weight of the link i-j) / (strength of i): the
      node picks one of its neighbours, uniformly on a network without
      weights (the natural random walk).
    * ``max-degree``  P_ij = 1 / d_max for every neighbour and P_ii the rest;
      a tick in which a node contacts itself changes nothing.
    * ``metropolis``  P_ij = min(1 / d_i, 1 / d_j) and P_ii the rest.

    One step of the engine is as many ticks as there are nodes; the time axis
    counts ticks.  A run ends when all values agree to rounding.
    """

    kind: Literal["gossip-averaging"] = "gossip-averaging"
    contact: str


class ConsensusSubgradientRule(_Frozen):
    """Agents that each hold an estimate x_i of the minimiser of a sum of
    private convex costs and, in every round, average their estimate with
    their neighbours' and step against a subgradient of their own cost
    (engine E3; an undirected static graph):

        x_i(k+1) = sum_j a_ij x_j(k) - alpha d_i(k),

    d_i(k) a subgradient of f_i at x_i(k).  The weights are symmetric:
    a_ij = min(1 / (d_i + 1), 1 / (d_j + 1)) for linked i and j (the smaller
    of the two equal-neighbour weights) and a_ii the rest, so that the weight
    matrix is doubly stochastic.  The costs are f_i(x) = |x - c_i| with one
    target c_i per node, taken from the initial condition; the subgradient is
    the sign of x_i - c_i (0 at the target).  All estimates start at 0.
    ``step`` names alpha.  ``default_steps`` is the number of rounds of a run
    that gives no limit.
    """

    kind: Literal["consensus-subgradient"] = "consensus-subgradient"
    step: str
    default_steps: int | None = None


class ExpressedPrivateRule(_Frozen):
    """Opinions in two layers (engine E3; a static graph, directed or not,
    weights allowed).  Every node i holds a private opinion y_i and voices an
    expressed opinion yhat_i; with yhat(0) = y(0), in every round

        y_i(t+1)    = lam_i (w_ii y_i(t) + sum_{j != i} w_ij yhat_j(t)) + (1 - lam_i) y_i(0)
        yhat_i(t+1) = phi_i y_i(t+1) + (1 - phi_i) (public opinion seen by i at t).

    A link from i to j means that i listens to j.  w_ii is the parameter named
    by ``self_weight`` (1 for a node that listens to nobody) and the rest is
    shared among the nodes i listens to in proportion to the link weights.
    ``susceptibility`` names lam and ``resilience`` phi; each of the three is
    one number or one per node.  ``public`` names a choice parameter:

    * ``local``  the mean of the expressed opinions of the nodes i listens to,
      i itself included when w_ii > 0;
    * ``local-weighted``  their mean with the weights w_ij;
    * ``global``  the mean of all expressed opinions.

    A run ends when no opinion changes any more.
    """

    kind: Literal["expressed-private-opinion"] = "expressed-private-opinion"
    susceptibility: str
    resilience: str
    self_weight: str
    public: str
# ---------- rules of the cascades3 package (E6 influence graph, E2 transmission delays)
class InfluenceGraphRule(_Frozen):
    """Outages that spread in generations along a graph of influences among
    components (engine E6; a static graph, directed or not, whose nodes are
    the components).

    A link from i to j says that an outage of i can be followed by an outage
    of j; g[j|i] is the weight of that link divided by the total weight of the
    links out of i (all links out of i equal without weights), so the g[j|i]
    of one component sum to 1.  The initially chosen nodes are generation 0.
    Every component i that goes out in generation m draws a number k from a
    Poisson distribution with mean ``first`` (m = 0) or ``later`` (m >= 1),
    each one number or one per node, and then makes k trials.  With
    ``trial`` = ``one-component`` every trial marks exactly one component,
    j with probability g[j|i]; with ``every-component`` every trial tests
    each component separately and marks j with probability g[j|i],
    independently of the others, so a trial can mark none or several.  The
    marked components that have not gone out before form generation m + 1: a
    component goes out once and is not restored.  The run ends with the first
    empty generation.
    """

    kind: Literal["influence-graph"] = "influence-graph"
    first: str
    later: str
    trial: Literal["one-component", "every-component"] = "one-component"


class TransmissionDelayRule(_Frozen):
    """An infection that crosses every link after a random delay (engine E2;
    a static graph, directed or not).

    The initially chosen nodes are infected at time 0.  When node j becomes
    infected at time t_j, a delay d is drawn for each link j -> i,
    independently, and j would infect i at t_j + d; a node is infected at the
    earliest of these times over its infected in-neighbours and never changes
    again.  The choice parameter ``transmission`` names the density of d for
    a link with rate a: ``exponential``, a exp(-a d); ``power-law``,
    (a / delta) (d / delta)^(-1 - a) for d > ``delta``; ``rayleigh``,
    a d exp(-a d^2 / 2).  A rate of 0 means the link never transmits.  The
    choice parameter ``rates`` says where the rates come from:
    ``uniform-draw`` (one draw per directed link, uniform between ``rate_low``
    and ``rate_high``, made once for the network and kept for every run) or
    ``edge-weights``.
    """

    kind: Literal["transmission-delay"] = "transmission-delay"
    transmission: str
    rates: str
    rate_low: str
    rate_high: str
    delta: str


# ---------- rules of the influence package (E2 general threshold and triggering sets)
class SetActivationRule(_Frozen):
    """Activation that depends on the set of active in-neighbours (engine E2;
    a static graph, directed or not; the general framework of Kempe,
    Kleinberg and Tardos, Sec. 4).

    Nodes switch on once and never off, in synchronous rounds.

    ``threshold-function``: every node v draws a threshold uniformly on
    [0, 1] once and becomes active in the round after f_v(S) reaches it,
    where S is the set of its active in-neighbours and f_v is a monotone
    function with f_v(nothing) = 0.  The choice parameter ``function`` names
    f_v: ``linear`` (the sum of the link values of S), ``independent``
    (1 minus the product of 1 - link value over S), ``any-neighbour``
    (``level`` as soon as S is not empty), ``all-neighbours`` (1 once every
    in-neighbour is active, 0 before) or ``by-count`` (entry |S| of the
    table ``levels``, the last entry for larger sets).

    ``triggering-set``: every node v draws a set T_v of in-neighbours once
    and becomes active in the round after any member of T_v is active.  The
    choice parameter ``function`` names the distribution of T_v:
    ``independent`` (every in-neighbour with its link value, independently),
    ``at-most-one`` (one in-neighbour with its link value, nobody with the
    rest) or ``all-or-none`` (every in-neighbour with probability ``level``,
    else nobody).

    The choice parameter ``weights`` says where the link values come from:
    ``inverse-in-degree`` (1 / in-degree of the target), ``uniform`` (the
    parameter ``probability`` on every link) or ``edge-weights``.
    """

    kind: Literal["set-activation"] = "set-activation"
    form: Literal["threshold-function", "triggering-set"]
    function: str
    weights: str
    probability: str
    level: str
    levels: str | None = None

    @model_validator(mode="after")
    def _check(self) -> SetActivationRule:
        if (self.levels is not None) != (self.form == "threshold-function"):
            raise ValueError("the table of levels belongs to the threshold-function form")
        return self
# ------------------------------------------- distributed protocols (E3, E1)
class PushSumRule(_Frozen):
    """Push-Sum: every node holds a sum s and a weight w and estimates the
    network average as s / w (engine E3; an undirected static graph).

    All nodes start with s = their value and w = 1.  In every round each node
    splits its pair (s, w) into shares, sends them, and then replaces its pair
    by the total of what it received.  ``mechanism`` names a choice parameter
    that fixes the shares:

    * ``uniform``  half to itself, half to a node chosen uniformly among all
      nodes, itself included (the links of the graph are not used).
    * ``neighbour``  half to itself, half to one of its neighbours chosen
      uniformly.
    * ``flooding``  equal shares 1 / (d + 1) to itself and to each of its d
      neighbours.

    ``loss`` names the probability that a message to another node is lost;
    the sender then keeps that share.  The sum of all s and the sum of all w
    never change.  A run ends when all estimates agree to rounding.
    """

    kind: Literal["push-sum"] = "push-sum"
    mechanism: str
    loss: str


class BlockPropagationRule(_Frozen):
    """Blocks of a chain found at random by the nodes and relayed over the
    links with a delay (engine E1; an undirected static graph; continuous
    time, event by event).

    Blocks are found as a Poisson process with mean spacing ``block_interval``;
    the finder is a uniformly random node and the new block extends the block
    that node holds as head.  A node that takes a new head sends it to all its
    neighbours, where it arrives ``relay_delay`` later.  A node takes an
    arriving block as its head only if the block is higher in the chain than
    its head; otherwise it ignores the block and does not pass it on.  One
    step of the engine runs up to the moment the next block is found.
    """

    kind: Literal["block-propagation"] = "block-propagation"
    block_interval: str
    relay_delay: str


class PathVectorRule(_Frozen):
    """The simple path vector protocol on an instance of the stable paths
    problem (engine E1, no input network: the instance brings its own graph).

    Every node other than the origin 0 has a ranked list of permitted paths
    to the origin.  Nodes exchange their current paths as messages over
    first-in-first-out links.  One step: one node u takes the oldest message
    P from one peer w, stores it as what w last said, and recomputes its best
    path: the highest ranked permitted path (u w)P' over the stored paths P'
    of its peers, or no path.  If the best path changed, u adopts it and
    sends it to all its peers.  ``instance`` names a choice parameter (a
    named instance, or ``custom`` with the paths given by the list parameter
    ``paths``: paths in order of preference, separated by -1); ``schedule``
    names the choice of which waiting message is processed next (``random``:
    a uniformly random link that has messages; ``round-robin``: the links in
    a fixed cyclic order).  A run ends when no message is waiting.
    """

    kind: Literal["path-vector"] = "path-vector"
    instance: str
    paths: str
    schedule: str
# ------------------------------------------------ E1 rule: job contacts
class JobContactRule(_Frozen):
    """Agents that hear of jobs and pass the news on to unemployed
    acquaintances, in discrete periods with all agents updated at once
    (engine E1; an undirected network without weights).

    ``states`` names unemployed and employed.  In one period, decided from the
    states at its start: every agent hears of a job with the probability named
    by ``arrival``, independently; an unemployed agent that hears of one takes
    it; an employed agent passes the news to one of its unemployed neighbours,
    chosen at random with equal chances (the news is lost if it has none), and
    that neighbour takes the job.  Then every employed agent, the newly hired
    included, loses the job with the probability named by ``breakup``.  The
    choice parameter named by ``start`` says who is employed at the beginning.
    """

    kind: Literal["job-contact"] = "job-contact"
    states: tuple[str, str]
    arrival: str
    breakup: str
    start: str
class GraphSelectionRule(_Frozen):
    """Two types of individual, one on every node of a graph, that reproduce
    onto neighbouring nodes (engine E1, on a static graph that may be
    directed and may carry link weights): the Moran process on a graph.

    ``states`` are (resident, mutant); the initially chosen nodes hold the
    mutant.  A resident has fitness 1 and a mutant the fitness named by
    ``fitness``.  One elementary event: an individual is chosen for
    reproduction and its offspring, of the same type, takes the place of the
    individual on one of the nodes its node has a link to.  ``update`` names a
    choice parameter that says how:

    * ``vertex``  an individual is chosen with probability proportional to
      its fitness, and the node its offspring goes to is chosen among the
      out-neighbours in proportion to the link weights (uniformly without
      weights).  An individual on a node without outgoing links can be
      chosen; its offspring then has no place and nothing changes.
    * ``edge``  a link is chosen with probability proportional to its weight
      times the fitness of the individual at its tail, and that individual's
      offspring replaces the individual at the head.

    N elementary events are one unit of time (N being the number of nodes).
    A run ends when all nodes hold the same type.
    """

    kind: Literal["graph-selection"] = "graph-selection"
    states: tuple[str, str]
    fitness: str
    update: str

    @model_validator(mode="after")
    def _check(self) -> GraphSelectionRule:
        if self.states[0] == self.states[1]:
            raise ValueError("needs two different states")
        return self


class ImageScoringRule(_Frozen):
    """A population whose agents help others according to the others' image
    score and leave offspring in proportion to their payoff (engine E1, no
    network; pairs are drawn from the whole population).

    Each of ``agents`` agents has a strategy k, a whole number from -L to
    L + 1 with L the parameter named by ``score_limit``, uniform at the start,
    and an image score from -L to L that is 0 at the start of every
    generation.  One step is one generation: ``interactions`` times in
    succession two different agents are drawn at random, one as donor and one
    as recipient; the donor helps if the recipient's score is at least the
    donor's k.  Helping costs the donor ``cost`` and gives the recipient
    ``benefit``; the donor's score rises by one if it helps and falls by one
    if it does not (it stays within -L and L).  ``baseline`` is added to the
    payoff of the players of every interaction; ``baseline_to`` names a choice
    parameter (``both``: donor and recipient; ``donor``: the donor only).
    Then the population is replaced by as many offspring, each the child of
    an agent drawn with probability proportional to its payoff; with
    probability ``mutation`` a child takes one of the other strategies,
    chosen uniformly, instead of its parent's.

    ``information`` names a choice parameter.  ``public``: every agent knows
    every score.  ``onlookers``: each agent keeps its own record of every
    other agent's score, 0 without information; an interaction changes the
    donor's score in the records of the recipient and of the onlookers only,
    every other agent being an onlooker independently with probability
    ``observers`` / (agents - 2).
    """

    kind: Literal["image-scoring"] = "image-scoring"
    agents: str
    interactions: str
    benefit: str
    cost: str
    baseline: str
    baseline_to: str
    mutation: str
    score_limit: str
    information: str
    observers: str


class DistributedShortestPathRule(_Frozen):
    """Distributed asynchronous shortest paths (the distributed Bellman-Ford
    algorithm; engine E3; a static graph, directed or not, with positive link
    lengths: the link weights, or 1 per link).

    Every node i keeps its own estimate of its distance to the destination
    and, per out-neighbour j, a buffer with the estimate it last received
    from j.  Two kinds of events: a *transmission* on a link copies the
    current estimate of j into i's buffer for j; a *computation* at node i
    replaces its estimate by the smallest of (link length + buffered estimate)
    over its out-neighbours.  The destination's estimate is always 0.

    ``destination`` names the parameter with the destination node,
    ``order`` the choice of the timing of the events within a round
    (``synchronous``: all transmissions, then all computations; ``random``:
    every transmission and every computation once, in a random order) and
    ``start`` the choice of the initial estimates (``infinite`` or ``zero``).
    """

    kind: Literal["distributed-shortest-path"] = "distributed-shortest-path"
    destination: str
    order: str
    start: str
# ---------------------------------------------- culture and segregation (E1, E12)
class FeatureCopyRule(_Frozen):
    """Sites that each hold a list of features and copy single traits from
    neighbours (engine E1; an undirected network without weights): Axelrod's
    model of the dissemination of culture.

    The culture of a site is a list of ``features`` features, each with one of
    ``traits`` alternative traits (both name parameters).  One event: a site
    and one of its neighbours are picked at random; with probability equal to
    the share of features on which the two have the same trait, the site
    takes the neighbour's trait on one of the features on which they differ,
    picked at random (if there is one).  Events are done one at a time; N
    events (N sites) are one step.  A run starts from traits drawn
    independently and uniformly and ends when no two neighbours share some
    but not all features.
    """

    kind: Literal["feature-copy"] = "feature-copy"
    features: str
    traits: str


class RelocationRule(_Frozen):
    """Two groups on a board with vacant squares; a discontent individual
    moves to the nearest vacant square that satisfies it (engine E12; no
    network): the area model of Schelling's "Dynamic models of segregation".

    The board has ``rows`` x ``columns`` squares; a share ``vacant`` of them
    is vacant and a share ``second_share`` of the individuals belongs to the
    second group (all name parameters).  The neighbours of an individual are
    the occupants of the eight surrounding squares.  ``min_like`` names a
    vector parameter with eight entries: entry k is the number of neighbours
    of its own group that an individual with k neighbours wants; with fewer
    it is discontent.  In one round the individuals discontent at its start
    move in turn, in the order named by the choice parameter ``order``, each
    to the nearest vacant square (distance counted in squares horizontally
    and vertically) at which it would be content.
    """

    kind: Literal["relocation"] = "relocation"
    rows: str
    columns: str
    vacant: str
    second_share: str
    min_like: str
    order: str
# ------------- navigation package: greedy routing (E10), headway control (E4),
# ------------- diffusion with a source and a leak (E3)
class GreedyNavigationRule(_Frozen):
    """A message forwarded greedily on a square lattice with random long-range
    contacts (engine E10; a two-dimensional lattice graph).

    The links of the lattice are the short-range connections.  In addition
    every node u has ``contacts`` long-range contacts, directed from u, each
    drawn independently: node v with probability proportional to r^-a, r being
    the lattice distance between u and v (wrapped around on a periodic
    lattice) and a the parameter named by ``exponent``.  The message starts at
    a source and has a target.  One step: the holder passes the message across
    the connection (lattice link or own long-range contact) that brings it
    closest to the target in lattice distance; among several equally close
    ones it picks uniformly.  The holder knows only its own contacts; they are
    drawn when the message arrives.  A run ends when the message is at the
    target.
    """

    kind: Literal["greedy-navigation"] = "greedy-navigation"
    exponent: str
    contacts: str


class HeadwayControlRule(_Frozen):
    """Deviations from the schedule of the buses of one line, from control
    point to control point (engine E4, no network: bus n follows bus n - 1).

    ``buses`` runs n = 1, 2, ... follow run 0, which keeps its schedule.  With
    e_n the deviation of run n from its scheduled arrival time, one step (one
    segment between control points) is

        e_n <- (1 - g) e_n + g e_(n-1) + noise,

    the noise being independent with mean 0 and standard deviation ``noise``.
    ``control`` names a choice parameter: with ``headway`` g is the parameter
    named by ``gain`` (buses are held longer when they close in on the bus
    ahead); with ``none`` g = -(the parameter named by ``attraction``): a bus
    that falls behind meets more passengers and falls further behind.
    ``headway`` names the scheduled headway H: the headway of run n is
    H + e_n - e_(n-1), and a run ends when one of them reaches 0 (two buses
    have bunched).
    """

    kind: Literal["headway-control"] = "headway-control"
    buses: str
    control: str
    gain: str
    attraction: str
    noise: str
    headway: str


class PumpedDiffusionRule(_Frozen):
    """Diffusion with a constant inflow at one node and a loss at every node
    (engine E3; an undirected static graph):

        df/dt = -(L + g I) f + b,

    with L = D - A the Laplacian matrix, g the parameter named by ``leak`` and
    b = 1 at the source node, 0 elsewhere.  All nodes start empty.  The amounts
    approach the steady state (L + g I)^-1 b; a run ends when they have
    reached it to rounding.
    """

    kind: Literal["pumped-diffusion"] = "pumped-diffusion"
    leak: str
class GroupGameImitationRule(_Frozen):
    """A public goods game played in the groups a network defines, with
    strategies that spread by imitation of better-paid neighbours (engine E1;
    undirected graphs, link weights ignored).

    ``states`` are (defector, cooperator); the initially chosen nodes
    cooperate.  Every node with its k neighbours forms one group of k + 1
    members, so a node of degree k belongs to k + 1 groups: its own and one
    centred on each neighbour.  In every group each cooperating member pays a
    contribution, the group's total is multiplied by ``enhancement`` and
    shared equally among the members, defectors included.  ``contribution``
    names a choice parameter: ``per-game`` (a cooperator pays ``cost`` in
    every group it belongs to) or ``per-individual`` (it pays ``cost`` in
    total, ``cost`` / (k + 1) in each of its groups).  A node's payoff is the
    sum over its groups of its share minus what it paid.

    One step: all payoffs are computed, then all nodes update at once.  Node
    x draws one of its neighbours y uniformly at random; if y's payoff is
    higher, x takes y's strategy with probability (P_y - P_x) / M.
    ``normalisation`` names a choice parameter for M: ``pair`` (the largest
    difference the payoffs of x and y can have over all strategies of all
    nodes) or ``population`` (the largest ``pair`` value over all links).  A
    run ends when all nodes hold the same strategy.
    """

    kind: Literal["group-game-imitation"] = "group-game-imitation"
    states: tuple[str, str]
    enhancement: str
    cost: str
    contribution: str
    normalisation: str

    @model_validator(mode="after")
    def _check(self) -> GroupGameImitationRule:
        if self.states[0] == self.states[1]:
            raise ValueError("needs two different states")
        return self


# ------------------- E2 rules of the markets3 package (batch 17)
class ThresholdPlayRule(_Frozen):
    """Two actions; every node takes the best reply to its neighbours, all
    nodes at once (engine E2, on an undirected static graph without link
    weights).

    Action 1 is a best reply for a node when at least the share named by
    ``threshold`` of its neighbours play action 1, action 0 when at least one
    minus that share play action 0; a node for which both hold takes action 1.
    One step replaces the action of every node by its best reply to the
    actions of the step before, so a node can go back to action 0.  A node
    without neighbours keeps its action.

    ``revision`` names a choice parameter: ``best-reply`` is the rule above;
    with ``keep-action-1`` a node that plays action 1 never leaves it and the
    others follow the rule above (the monotone version of the same operator).

    The initially chosen nodes play ``states[1]`` and all others ``states[0]``.
    A run ends when a step changes nothing (an equilibrium) or returns to the
    actions of two steps before (two configurations that alternate for ever).
    ``default_steps`` is the number of steps of a run that gives no limit.
    """

    kind: Literal["threshold-play"] = "threshold-play"
    states: tuple[str, str]
    threshold: str
    revision: str
    default_steps: int | None = None

    @model_validator(mode="after")
    def _check(self) -> ThresholdPlayRule:
        if self.states[0] == self.states[1]:
            raise ValueError("needs two different states")
        return self


class FundingWithdrawalRule(_Frozen):
    """Banks that withdraw their interbank lending once they are short of
    liquidity (engine E2, on a static graph; a link u -> v means that bank u
    lends to bank v, and on an undirected graph every link is a loan in both
    directions).

    Every bank holds, as shares of its balance sheet, liquid assets
    (``liquid``), collateral assets (``collateral``), reverse repo assets
    (``reverse_repo``) and unsecured interbank liabilities (``interbank``),
    the last spread evenly over the banks that lend to it.  Its repo
    liabilities are what all its collateral raised at the haircut named by
    ``initial_haircut``.  With the haircut named by ``haircut``, a haircut of
    its own (``own_haircut``) and a liquidity shock (``shock``), the bank is
    liquid while

        liquid + (1 - h - h_i) collateral + (1 - h - h_i) / (1 - h) reverse_repo
        - repo liabilities - shock - withdrawn x (share of its lenders that hoard) x interbank > 0,

    ``withdrawn`` naming the fraction of a deposit that a hoarding bank
    withdraws.  A bank that is not liquid hoards: it withdraws from every
    bank it lends to, and it never stops.  The initially chosen banks hoard
    from the start, as do the banks that are not liquid before anybody has
    withdrawn anything.  One step is one round: the banks that began to hoard
    in the round before act on their borrowers.  A run ends when a round adds
    nobody.  ``states`` are the names of the two states (liquid, hoarding).
    """

    kind: Literal["funding-withdrawal"] = "funding-withdrawal"
    states: tuple[str, str]
    liquid: str
    collateral: str
    reverse_repo: str
    interbank: str
    initial_haircut: str
    haircut: str
    own_haircut: str
    shock: str
    withdrawn: str
class NeighbourhoodTableRule(_Frozen):
    """A deterministic cellular automaton on a line of sites: every site holds
    0 or 1 and all sites change at the same moment, each to the value a fixed
    table gives for the three values (left neighbour, the site itself, right
    neighbour) of the step before (engine E1; a ring or an open chain).

    ``rule_number`` names the parameter holding the table as a whole number
    from 0 to 255: written as eight binary digits, the digits are the new
    values for the neighbourhoods 111, 110, 101, 100, 011, 010, 001, 000 in
    that order, so the neighbourhood (l, c, r) reads binary digit 4l + 2c + r.
    On a ring the first and last sites are neighbours; on an open chain the
    sites beyond each end are held at 0.  ``density`` names the probability
    with which each site starts at 1, independently, when the start is drawn
    at random.
    """

    kind: Literal["neighbourhood-table"] = "neighbourhood-table"
    rule_number: str
    density: str


class BackpressureRule(_Frozen):
    """Maximum-weight scheduling by queue differences (backpressure; engine
    E9; a static graph, directed or not: nodes hold queues, links serve them).

    Time is slotted.  Every node keeps one queue per class of packets; a class
    is the set of packets bound for one destination node.  In every slot each
    link gets the weight of its best class, (queue at its tail - queue at its
    head) x service probability (the whole queue at the tail if the head is
    the destination); a set of links of largest total weight among those the
    constraint allows is switched on; each serves one packet of its best
    class, which crosses with the service probability; then new packets
    arrive.

    The fields name the parameters: mean arrivals per slot, node and class
    (``arrival_rate``), the probability that a served packet crosses
    (``service_probability``), the destination node of every class
    (``destinations``), the nodes where packets arrive (``sources``) and the
    choice of which links may be on together (``constraint``).
    """

    kind: Literal["backpressure"] = "backpressure"
    arrival_rate: str
    service_probability: str
    destinations: str
    sources: str
    constraint: str


class RandomAccessRule(_Frozen):
    """Unsynchronised random access to one shared channel (engine E1; no
    network).

    Users start packets of a fixed duration at random instants.  Two packets
    that overlap in time are both lost and each is sent again after a random
    delay; a packet that overlaps no other is delivered.  Exact event-driven
    simulation in continuous time.

    The fields name the parameters: the number of active users (``users``),
    the rate at which each produces new packets (``message_rate``), the
    duration of a packet (``packet_duration``) and the largest retransmission
    delay in packet durations (``retransmission_spread``).
    """

    kind: Literal["random-access"] = "random-access"
    users: str
    message_rate: str
    packet_duration: str
    retransmission_spread: str


class BeliefPropagationRule(_Frozen):
    """Belief propagation on a tree of variables (engine E4; a static graph
    that is a tree: directed from parents to children, or undirected with a
    chosen root).

    Every node is a variable with the same number of values.  A link from A
    to B carries a fixed matrix of conditional probabilities P(B | A).  Each
    node combines the message from its parent and the messages from its
    children into its belief, and sends new messages to all of them; evidence
    enters at the starting nodes as one more message.

    The fields name the parameters: the prior probabilities of the root
    (``prior``), the link matrix (``link_matrix``), the evidence vector
    (``evidence``), the root of an undirected tree (``root``) and the order in
    which nodes update (``schedule``).
    """

    kind: Literal["belief-propagation"] = "belief-propagation"
    prior: str
    link_matrix: str
    evidence: str
    root: str
    schedule: str


class RoadRiemannRule(_Frozen):
    """Traffic on one long road as a system of conservation laws, started from
    two constant states that meet at the middle of the road (a Riemann
    problem) and advanced with the Godunov scheme (engine E4, no network).

    ``system`` names the equations; ``aw-rascle`` is

        d rho / dt + d (rho v) / dx = 0,
        d y / dt + d (y v) / dx = 0,     y = rho (v + rho^gamma),

    for the density rho and the velocity v of the cars.  The fields name the
    parameters: the exponent ``gamma`` of the pressure, the density and the
    velocity behind the jump (``rho_left``, ``v_left``) and ahead of it
    (``rho_right``, ``v_right``), and the number of ``cells`` the road is cut
    into.
    """

    kind: Literal["road-riemann"] = "road-riemann"
    system: Literal["aw-rascle"] = "aw-rascle"
    gamma: str
    rho_left: str
    v_left: str
    rho_right: str
    v_right: str
    cells: str


class ProportionalGrowthRule(_Frozen):
    """Growth of a collection one unit at a time, with units sorted into
    classes (engine E6, no network).

    Each new unit either founds a new class, with the probability named by
    ``entry``, or joins an existing class chosen with probability proportional
    to the number of units the class already holds.  (Units are word
    occurrences and classes distinct words in the source's first reading.)
    """

    kind: Literal["proportional-growth"] = "proportional-growth"
    entry: str
class OrderUpToRule(_Frozen):
    """One retailer who orders from a supplier every period under an
    order-up-to policy, facing demand that is correlated from one period to
    the next (engine E4, no network, discrete time, random).

    Demand follows D_t = ``mean`` + ``correlation`` * D_(t-1) + u_t with u_t
    normal, mean 0, standard deviation ``noise``.  At the start of period t
    the retailer, who knows the demands up to period t - 1 and waits
    ``lead_time`` periods for a delivery, orders

        z_t = D_(t-1) + a (D_(t-1) - D_(t-2)),
        a = correlation (1 - correlation^(lead_time + 1)) / (1 - correlation).

    A run lasts ``periods`` periods.  The fields name the parameters.
    """

    kind: Literal["order-up-to"] = "order-up-to"
    mean: str
    correlation: str
    noise: str
    lead_time: str
    periods: str


class AdaptiveWalkRule(_Frozen):
    """A walk through fitter one-mutant neighbours on a fitness landscape
    whose values are drawn independently for every sequence (engine E12, no
    network, discrete time, random).

    A sequence has ``sites`` positions, each holding one of ``letters``
    letters; its neighbours are the sequences that differ at exactly one
    position.  ``move`` names the choice parameter that says how the next
    sequence is picked among the fitter neighbours (``random`` or
    ``fittest``) and ``start`` the one that says where the walk begins
    (``random`` or ``lowest``).  The walk ends at a sequence without a
    fitter neighbour.
    """

    kind: Literal["adaptive-walk"] = "adaptive-walk"
    sites: str
    letters: str
    move: str
    start: str



# ------------------------------------------ E1 rules: walks with memory (batch B01)
class SecondOrderWalkRule(_Frozen):
    """A walker whose next step depends on the node it came from (engine E1;
    undirected graph, link weights allowed).  One engine step is one move.

    A walker that came from t and is on v moves to a neighbour x of v with
    probability proportional to alpha(t, x) w_vx, where alpha is 1/p if x = t,
    1 if x is a neighbour of t and 1/q otherwise (``return_param`` names p,
    ``inout_param`` names q).  The first step, which has no t, is proportional
    to w_vx.
    """

    kind: Literal["second-order-walk"] = "second-order-walk"
    return_param: str
    inout_param: str


class ElephantWalkRule(_Frozen):
    """A walker on a line of nodes that remembers all its steps (engine E1;
    a ring or a path whose node i is linked to i - 1 and i + 1).  One engine
    step is one move, one node to the right (+1) or the left (-1).

    The first step goes right with probability ``first_param`` (q).  Every
    later step picks one of the walker's earlier steps, all equally likely,
    and repeats it with probability ``memory_param`` (p) or reverses it.
    """

    kind: Literal["elephant-walk"] = "elephant-walk"
    memory_param: str
    first_param: str


# ---------------------------------------- E1 rule: limited imitation (batch B01)
class LimitedImitationRule(_Frozen):
    """Binary states updated all at once, adopting when a moderate share of
    neighbours has adopted (engine E1; undirected graph without weights).
    One engine step is one synchronous update of every node.

    phi is the share of a node's neighbours in state S1.  ``deterministic``:
    each node has an 'on' threshold drawn uniformly on [0, 1/2] and an 'off'
    threshold drawn uniformly on [1/2, 1], once per run, and is in S1 after
    the update exactly when on <= phi < off.  ``probabilistic``: a node is in
    S1 after the update with probability T2(phi), the tent map (2 phi below
    1/2, 2 (1 - phi) above).  A node without neighbours keeps its state.
    """

    kind: Literal["limited-imitation"] = "limited-imitation"
    states: tuple[str, str]
    response: Literal["deterministic", "probabilistic"]


# ------------------------------------------ E1 rule: social balance (batch B01)
class TriadBalanceRule(_Frozen):
    """Friendly (+1) and hostile (-1) links that change sign to remove
    imbalanced triangles (engine E1; undirected graph without weights).
    A triangle is imbalanced when it has one or three hostile links.  Every
    link starts friendly with probability ``initial_param`` (rho0).  One
    engine step is one unit of time, L update events (L links).

    ``local``: an event picks a triangle at random; if it has one hostile
    link, that link turns friendly with probability ``friendly_param`` (p),
    otherwise one of its two friendly links, picked at random, turns
    hostile; if it has three, one of them, picked at random, turns friendly.

    ``constrained``: an event picks a link at random and changes its sign if
    that lowers the number of imbalanced triangles, with probability 1/2 if
    it leaves it unchanged, and never if it raises it.

    A run ends when no imbalanced triangle is left, or (constrained) when
    none can be removed and no change keeps their number (a jammed state).
    """

    kind: Literal["triad-balance"] = "triad-balance"
    dynamics: Literal["local", "constrained"]
    friendly_param: str
    initial_param: str


# ------------------------------------------ E1 rule: target-centred gossip (batch B01)
class TargetGossipRule(_Frozen):
    """Gossip about one node (the victim) that spreads only among the nodes
    around it (engine E1; undirected graph without weights).

    The victim is the run's first initial node (or a node with at least one
    link, picked at random); the originator is the second initial node or a
    neighbour of the victim picked at random, and knows the gossip at t = 0.
    The gossip moves only along links between nodes of the victim's
    neighbourhood: the nodes 1 link from the victim (``reach`` 1) or 1 or 2
    links (``reach`` 2); the victim itself is not part of it.

    At every step each spreading node, with probability ``spread_param`` (q),
    tells all its neighbours in the neighbourhood that do not know yet.
    ``repeated``: every node that knows keeps trying at every step.
    ``once``: a node tries only at the step after it heard the gossip.
    """

    kind: Literal["target-gossip"] = "target-gossip"
    reach: Literal[1, 2]
    attempts: Literal["repeated", "once"]
    spread_param: str


# ------------------------------------------ E1 rule: synergistic SIR (batch B01)
class SynergyRule(_Frozen):
    """SIR epidemic whose transmission rates depend on how many infected hosts
    surround a donor-recipient pair (engine E1; undirected graph without
    weights).  States S, I, R; an infected host is removed exactly
    ``period_param`` (tau) after its infection.

    An infected donor d infects a susceptible neighbour r at rate
    max(0, alpha + beta_dr), alpha = ``rate_param``, beta = ``synergy_param``:
    ``recipient`` synergy, beta_dr = beta (n_r - 1) with n_r the infected
    neighbours of r; ``donor`` synergy, beta_dr = beta n_d with n_d the
    infected hosts joined to d by a transmission (its infector and the hosts
    it infected, while infected).  The rates change at every infection and
    removal.
    """

    kind: Literal["synergy-sir"] = "synergy-sir"
    synergy: Literal["recipient", "donor"]
    rate_param: str
    synergy_param: str
    period_param: str


# ------------------------------------------ E1 rule: Emperor's Dilemma (batch B01)
class FalseEnforcementRule(_Frozen):
    """Compliance with and enforcement of a norm under social pressure, with
    true believers and disbelievers (engine E1; undirected graph without
    weights).  The initial nodes are the true believers (conviction 1);
    disbelievers draw their conviction uniformly on (0, ``conviction_param``].

    Each agent complies against its belief when the share of neighbours
    enforcing against its belief, net of those enforcing for it, exceeds its
    conviction S; enforces falsely when it complies against its belief and
    that pressure exceeds S + K (K = ``cost_param``); enforces truly when it
    acts on its belief and S times the share of neighbours acting against its
    belief exceeds K.  ``asynchronous``: agents update one at a time in random
    order; ``synchronous``: all at once.
    """

    kind: Literal["false-enforcement"] = "false-enforcement"
    updating: Literal["asynchronous", "synchronous"]
    cost_param: str
    conviction_param: str


# ------------------------------------------ E1 rule: multilevel selection (batch B01)
class GroupSplittingRule(_Frozen):
    """Cooperators and defectors in m groups of at most n; individuals
    reproduce in proportion to fitness 1 - w + w * payoff, and a group that
    outgrows n splits (probability q) and replaces another group, or loses a
    random member (engine E1; no network).  Each field names a parameter.
    """

    kind: Literal["group-splitting"] = "group-splitting"
    group_size: str
    groups: str
    split: str
    benefit: str
    cost: str
    selection: str
    migration: str
    initial_cooperators: str


# ------------------------------------------ E1 rule: herding clusters (batch B02)
class CoherentNoiseRule(_Frozen):
    kind: Literal["coherent-noise"] = "coherent-noise"
    agents_param: str
    renewal_param: str
    stress_param: str
    types_param: str
    stress: Literal["exponential", "gaussian"] = "exponential"


class SpinMarketRule(_Frozen):
    kind: Literal["spin-market"] = "spin-market"
    coupling_param: str
    global_param: str
    temperature_param: str
    strategy: Literal["tracked", "instant"] = "tracked"


class BackgammonRule(_Frozen):
    kind: Literal["backgammon"] = "backgammon"
    particles_param: str
    temperature_param: str
    start: Literal["random", "ground"] = "random"


class DependencyAgeingRule(_Frozen):
    kind: Literal["dependency-ageing"] = "dependency-ageing"
    nodes_param: str
    failure_param: str
    repair_param: str
    damage_param: str
    death_param: str
    growth: Literal["neutral", "preferential"] = "neutral"


class OperatorSpreadingRule(_Frozen):
    kind: Literal["operator-spreading"] = "operator-spreading"
    dimension_param: str
    size_param: str
    dims: Literal[1, 2] = 1


class TriadicPercolationRule(_Frozen):
    kind: Literal["triadic-percolation"] = "triadic-percolation"
    positive_param: str
    negative_param: str
    retain_param: str
    initial_param: str


class SchumpeterRule(_Frozen):
    kind: Literal["schumpeter"] = "schumpeter"
    goods_param: str
    production_param: str
    destruction_param: str
    innovation_param: str
    initial_param: str


class DragonKingRule(_Frozen):
    """Self-organized dragon kings (Lin et al. 2018; engine E1, static
    network).  Nodes are weak or strong; at each time step a random node is
    picked: a strong one degrades to weak, a weak one fails and starts a
    cascade (weak nodes fail when one neighbour has failed; in the
    ``complex`` contagion strong nodes fail when two have, in the
    ``inoculation`` model never).  All failed nodes are repaired and each
    failed weak node becomes strong with probability ``reinforce_param``."""

    kind: Literal["dragon-king"] = "dragon-king"
    reinforce_param: str
    contagion: Literal["complex", "inoculation"] = "complex"


class VegetationFacilitationRule(_Frozen):
    """Stochastic cellular automaton of arid vegetation (Kéfi et al. 2007;
    engine E1, static network).  Cells are vegetated (+), empty (0) or
    degraded (-).  Rates: colonisation of a 0-cell
    (delta rho+ + (1 - delta) q+|0)(b - c rho+), death m, degradation d,
    regeneration of a degraded cell r + f q+|-; asynchronous updates."""

    kind: Literal["vegetation-facilitation"] = "vegetation-facilitation"
    mortality_param: str
    establishment_param: str
    global_param: str
    competition_param: str
    degradation_param: str
    regeneration_param: str
    facilitation_param: str
    initial_param: str
    degraded_param: str


class TokenRingRule(_Frozen):
    """Dijkstra's self-stabilizing token ring (1974; engine E1, no given
    network).  Machines 0 to N on a ring hold K-state, three-state or
    four-state values; at every move a central daemon picks one present
    privilege at random and that machine moves."""

    kind: Literal["token-ring"] = "token-ring"
    machines_param: str
    states_param: str
    machine: Literal["k-state", "three-state", "four-state"] = "k-state"


class DiffusingComputationRule(_Frozen):
    """Dijkstra-Scholten termination detection for diffusing computations
    (1980; engine E1, static network).  A random diffusing computation
    spreads from the environment node; signals return along incoming edges
    under the guard C > 1 or (C = 1 and D = 0); with ``cornet`` the oldest
    predecessor is signalled last."""

    kind: Literal["diffusing-computation"] = "diffusing-computation"
    environment_param: str
    offspring_param: str
    cap_param: str
    bookkeeping: Literal["cornet", "bag"] = "cornet"


class SearchWalkRule(_Frozen):
    """Search by a walk in a power-law network (Adamic, Lukose, Puniyani,
    Huberman 2001; engine E1, static network).  One walker starts at a
    node; at each step it scans its first (and second) neighbours and moves
    on: at random without retracing its last step ('random'), or to its
    highest-degree neighbour not yet visited ('degree').  A node counts as
    found once it has been scanned."""

    kind: Literal["search-walk"] = "search-walk"
    start_param: str
    strategy: Literal["degree", "random"] = "degree"
    scan: Literal["second", "first"] = "second"


class DeferredAcceptanceRule(_Frozen):
    """Gale and Shapley's deferred-acceptance procedure (1962; engine E1,
    no network).  Applicants and colleges rank each other; at every stage
    each side's free proposers propose to their next choices and every
    receiver keeps its best offers up to its quota, rejecting the rest.
    ``preferences`` picks random complete rankings or one of the source's
    worked examples."""

    kind: Literal["deferred-acceptance"] = "deferred-acceptance"
    applicants_param: str
    colleges_param: str
    quota_param: str
    proposers: Literal["applicants", "colleges"] = "applicants"
    preferences: Literal["random", "example-1", "ten-stage-example"] = "random"


class DirectedDiffusionRule(_Frozen):
    """Directed diffusion (Intanagonwiwat et al. 2003; engine E1, static
    network).  Sinks flood interests, which set up gradients; sources send
    exploratory events along all gradients; each sink reinforces the
    neighbour that delivered a new event first, and so on back to a source;
    later events follow the reinforced path, with duplicate suppression.
    ``scheme`` swaps in the source's comparison schemes, omniscient
    multicast and flooding."""

    kind: Literal["directed-diffusion"] = "directed-diffusion"
    sources_param: str
    sinks_param: str
    explore_param: str
    interest_param: str
    failure_param: str
    outage_param: str
    source_gap_param: str
    sink_gap_param: str
    scheme: Literal["diffusion", "omniscient", "flooding"] = "diffusion"
    placement: Literal["random", "grid-edges"] = "random"
    identical_events: bool = True


class ApproximateMajorityRule(_Frozen):
    """Angluin, Aspnes and Eisenstat's 3-state approximate majority
    population protocol (2008; engine E1, well-mixed population).  At each
    interaction a random initiator meets a random responder: x turns a
    blank responder to x and a y responder to blank, and y likewise; the
    initiator never changes.  ``byzantine_param`` agents always act as y."""

    kind: Literal["approximate-majority"] = "approximate-majority"
    agents_param: str
    x_param: str
    y_param: str
    byzantine_param: str


class BroadcastStormRule(_Frozen):
    """Broadcasting in a mobile ad hoc network (Ni, Tseng, Chen, Sheu 1999;
    engine E1, hosts placed at random in a square map).  A source
    broadcasts and every host that hears the message for the first time
    may rebroadcast it after a random wait; ``scheme`` decides who
    rebroadcasts: everyone (flooding), with probability P, unless heard C
    times (counter), unless a sender was nearer than D (distance), or
    unless the additional coverage is below A (location)."""

    kind: Literal["broadcast-storm"] = "broadcast-storm"
    hosts_param: str
    map_param: str
    wait_param: str
    probability_param: str
    counter_param: str
    distance_param: str
    coverage_param: str
    scheme: Literal["flooding", "probabilistic", "counter", "distance", "location"] = "counter"


class PeerSamplingRule(_Frozen):
    """Gossip-based peer sampling (Jelasity, Voulgaris, Guerraoui,
    Kermarrec, van Steen 2007; engine E1, no fixed network: the overlay is
    the nodes' partial views).  Each cycle every node picks a peer from its
    view (``selection``), sends it its own fresh descriptor and c/2 - 1
    others, receives the same back with ``pushpull``, and rebuilds its view
    of size c, dropping the H oldest and the S sent entries first."""

    kind: Literal["peer-sampling"] = "peer-sampling"
    nodes_param: str
    view_param: str
    healer_param: str
    swapper_param: str
    failure_param: str
    failure_cycle_param: str
    selection: Literal["rand", "tail"] = "tail"
    propagation: Literal["pushpull", "push"] = "pushpull"
    start: Literal["random", "lattice", "growing"] = "random"


class ResilientConsensusRule(_Frozen):
    """Resilient asymptotic consensus with W-MSR (LeBlanc, Zhang,
    Koutsoukos, Sundaram 2013; engine E1, static network).  Each normal
    node discards up to F neighbour values above and F below its own and
    averages the rest; malicious nodes follow ``attack``.  ``update='lcp'``
    is the plain linear consensus protocol for comparison."""

    kind: Literal["resilient-consensus"] = "resilient-consensus"
    trim_param: str
    adversaries_param: str
    drift_param: str
    drop_param: str
    update: Literal["wmsr", "lcp"] = "wmsr"
    attack: Literal["ramp", "constant"] = "ramp"
    placement: Literal["top-degree", "random"] = "top-degree"


class ColourRefinementRule(_Frozen):
    """The Weisfeiler-Lehman method as stated by Cai, Fürer and Immerman
    (1992; engine E1, static network).  ``dimension=1``: colour refinement,
    a vertex's new colour is its old colour with the numbers of neighbours
    of each colour.  ``dimension=2``: ordered pairs (u, v) are coloured and
    refined by the colours of (u, g) and (g, v) over all vertices g.  With
    ``split_param`` > 0 the network is read as two graphs (vertices below
    and from that number) and the run reports whether they are told apart."""

    kind: Literal["colour-refinement"] = "colour-refinement"
    split_param: str
    dimension: Literal[1, 2] = 1


class SpanningTreeRule(_Frozen):
    """Perlman's spanning tree algorithm for bridges in an extended LAN
    (SIGCOMM 1985; engine E1, static network).  With ``lans_param`` L = 0
    every node is a bridge and every link a two-bridge LAN; with L > 0
    nodes below L are LANs and the rest bridges, every link joining a
    bridge to a LAN.  Bridges elect the lowest ID as Root through HELLO
    messages (one tick per LAN crossing, period ``hello_param``, lost with
    probability ``loss_param``, discarded past age ``max_age_param``), pick
    a Designated Bridge per LAN, and move links through the PRE-FORWARDING
    and PRE-BACKUP states.  ``fail_param`` > 0 fails the Root at that tick."""

    kind: Literal["spanning-tree"] = "spanning-tree"
    lans_param: str
    hello_param: str
    max_age_param: str
    loss_param: str
    fail_param: str
    ids: Literal["index", "random"] = "index"


class ChangRobertsRule(_Frozen):
    """Chang and Roberts' election of the highest-numbered process on a
    one-way ring (CACM 22(5), 1979; engine E1, no given network).
    ``processes_param`` n processes numbered 1..n around the ring (``order``
    random, increasing or decreasing clockwise); ``initiators_param`` of
    them start an election.  A message travels one link per step; a process
    passes a higher number, discards a lower one and is elected when its
    own comes back.  ``variant`` 'lelann' passes every message all the way
    round (LeLann's method); 'suppress' lets a process that has already
    seen a higher number stay silent; 'voluntary' leaves out processes that
    had not started when the first message reached them.  ``starters``:
    random initiators, the ones just past the highest, or the highest and
    the ones after it."""

    kind: Literal["chang-roberts"] = "chang-roberts"
    processes_param: str
    initiators_param: str
    order: Literal["random", "increasing", "decreasing"] = "random"
    variant: Literal["standard", "lelann", "suppress", "voluntary"] = "standard"
    starters: Literal["random", "after-highest", "highest"] = "random"


class LamportClockRule(_Frozen):
    """Lamport's clocks (CACM 21(7), 1978; engine E1, static network,
    directed or not).  ``mode='logical'``: processes have internal, send
    and receive events and keep logical clocks by rules IR1 and IR2.
    ``mode='mutex'``: the mutual exclusion algorithm of rules 1-5 among all
    processes (fully connected, FIFO channels).  ``mode='physical'``:
    drifting physical clocks synchronised by rules IR1' and IR2', a message
    every ``period_param`` over every arc."""

    kind: Literal["lamport-clocks"] = "lamport-clocks"
    rate_param: str
    delay_param: str
    jitter_param: str
    period_param: str
    drift_param: str
    offset_param: str
    hold_param: str
    requests_param: str
    mode: Literal["logical", "mutex", "physical"] = "physical"
    synchronise: bool = True


class SnapshotRule(_Frozen):
    """Chandy and Lamport's distributed snapshot (ACM TOCS 3(1), 1985;
    engine E1, static network, directed or not), superimposed on a money
    transfer computation.  Processes hold ``money_param`` units each and,
    at rate ``rate_param``, send a random part of their balance to a random
    out-neighbour (at most ``sends_param`` times, 0 for no limit); messages
    take exponential delays of mean ``delay_param`` on FIFO channels
    (``fifo=False`` lets them overtake).  Every ``interval_param`` time
    units ``initiators_param`` random processes start a snapshot by the
    marker-sending and marker-receiving rules."""

    kind: Literal["snapshot"] = "snapshot"
    rate_param: str
    delay_param: str
    money_param: str
    sends_param: str
    interval_param: str
    initiators_param: str
    fifo: bool = True


class LubyMISRule(_Frozen):
    """Luby's parallel maximal independent set algorithms (SIAM J. Comput.
    15(4), 1986; engine E1, static network).  Each phase selects an
    independent set I' of the remaining graph, adds it to I and deletes I'
    and its neighbours.  ``algorithm`` A: random priorities, a vertex joins
    if it beats all neighbours; B: coins with chance 1/(2 d(i)), conflicts
    resolved by degree; C: B with pairwise independent coins from q^2
    sample points; D: C trying every sample point and keeping the best
    (deterministic)."""

    kind: Literal["luby-mis"] = "luby-mis"
    algorithm: Literal["A", "B", "C", "D"] = "A"


class LinkReversalRule(_Frozen):
    """Gafni and Bertsekas' link reversal algorithms (IEEE Trans. Commun.
    29(1), 1981; engine E1, static network).  Every node carries a number
    (``method`` 'full': a pair (a_i, i); 'partial': a triple (a_i, b_i, i))
    and links point from higher to lower number, so the network is always
    acyclic; node ``destination_param`` counts as lowest.  A node other
    than the destination with no outgoing link raises its number (full:
    a_i = max of neighbours' a + 1; partial: a_i = min + 1, b_i adjusted),
    which reverses links, until every node has a path to the destination.
    ``start`` 'failure': numbers from hop distances to the destination,
    then ``failures_param`` random links fail (the network stays
    connected); 'random': random initial numbers.  ``order``
    'synchronous': all such nodes act together; 'asynchronous': one random
    node per step."""

    kind: Literal["link-reversal"] = "link-reversal"
    destination_param: str
    failures_param: str
    method: Literal["full", "partial"] = "full"
    start: Literal["failure", "random"] = "failure"
    order: Literal["synchronous", "asynchronous"] = "synchronous"


class QuantumRepeaterRule(_Frozen):
    """Briegel, Dür, Cirac and Zoller's quantum repeater with nested
    purification (Phys. Rev. Lett. 81, 5932 (1998); engine E1, no given
    network).  A chain of N = L^n elementary entangled pairs (Werner
    states of fidelity ``fidelity_param``) is built level by level: at
    each level ``segments_param`` L pairs are connected by entanglement
    swapping (Eq. 5) and the result is purified by the recurrence method of
    Bennett et al. with imperfect operations (Eq. 6) until its fidelity is
    back to the elementary one.  Operations have reliabilities
    ``p1_param`` and ``p2_param`` and measurements ``eta_param``.
    ``purify=False`` connects all N pairs at once."""

    kind: Literal["quantum-repeater"] = "quantum-repeater"
    segments_param: str
    levels_param: str
    fidelity_param: str
    p1_param: str
    p2_param: str
    eta_param: str
    purify: bool = True


class GraphBurningRule(_Frozen):
    """Bonato, Janssen and Roshanbin's graph burning (Internet Math. 12,
    85-100 (2016); engine E2, static undirected network).  In every round
    the nodes burned in earlier rounds burn all their neighbours, then one
    more unburned node is chosen as a source of fire; the run ends when
    every node is burned, and its number of rounds is the length of the
    burning sequence.  ``strategy`` chooses the sources: ``random``,
    ``center-first`` (a central node first, then at random: the r + 1 bound
    of Lemma 2.11), ``farthest`` (the unburned node farthest from the fire)
    or ``sequence`` (given in the initial values: the round at which each
    node is chosen, 0 for none)."""

    kind: Literal["graph-burning"] = "graph-burning"
    strategy: Literal["random", "center-first", "farthest", "sequence"] = "random"


class ArgumentationRule(_Frozen):
    """Dung's abstract argumentation (Artificial Intelligence 77, 321-357
    (1995); engine E2, static network).  Nodes are arguments and a link
    u -> v means u attacks v (an undirected link is a mutual attack;
    self-attacks come from the initial values).  ``grounded``: S_0 is
    empty and S_{k+1} = F(S_k), F(S) being the arguments whose every
    attacker is attacked by S (Definition 16); the run ends at the least
    fixed point, the grounded extension (Definition 20).  ``pollock``:
    Pollock's levels AR_0 = all arguments, AR_{k+1} = the arguments not
    attacked by AR_k (Section 4.2), until the odd and even levels stop
    changing."""

    kind: Literal["argumentation"] = "argumentation"
    semantics: Literal["grounded", "pollock"] = "grounded"


class ArcConsistencyRule(_Frozen):
    """Mackworth's arc consistency (Artificial Intelligence 8, 99-118
    (1977); engine E2, static network).  Every node is a variable with
    domain {0, ..., K - 1} (``values_param`` K); each value first passes a
    random unary predicate with probability ``unary_param`` (node
    consistency, NC-1); every link is a binary constraint both ways:
    ``not-equal`` (colouring) or ``less-than`` (the value at the lower
    node index is smaller).  REVISE((i, j)) deletes the values of D_i with
    no partner in D_j; ``ac1`` repeats passes over all arcs until a pass
    changes nothing, ``ac3`` revises a queue of arcs, re-queueing only the
    arcs into a node whose domain shrank.  The domains only shrink, to the
    largest arc-consistent ones."""

    kind: Literal["arc-consistency"] = "arc-consistency"
    values_param: str
    unary_param: str
    constraint: Literal["not-equal", "less-than"] = "not-equal"
    algorithm: Literal["ac1", "ac3"] = "ac3"


class TakeGrantRule(_Frozen):
    """Lipton and Snyder's take-grant protection system (Yale Research
    Report #72, 1976; J. ACM 24, 455-464 (1977); engine E2, static network).
    Every link becomes an arc in a random direction whose label holds each
    of the rights r, w, c with probability ``rights_param`` (redrawn when
    empty).  Each round applies every take (x -r-> y -a-> z gives x -a-> z)
    and every grant (x -w-> y, x -a-> z gives y -a-> z) at once; with
    ``rules`` = ``all``, each vertex also creates one new vertex in round 1
    and calls, once, every vertex it holds c to.  Rights spread until the
    graph stops changing; the theorem predicts which rights the given
    vertices end with."""

    kind: Literal["take-grant"] = "take-grant"
    rights_param: str
    rules: Literal["all", "take-grant"] = "all"


class SequentialDefaultRule(_Frozen):
    """Furfine's sequential default simulation (BIS Working Paper 70, 1999;
    J. Money Credit Bank. 35, 111-128 (2003); engine E2, static network).
    Every link is an overnight loan: on a directed network u -> v means u
    lent to v, on an undirected one the direction is drawn at random; the
    amount is the link weight, or drawn from an exponential law of mean 1.
    A bank's capital is ``capital_param`` (kappa) times what it has lent.
    The ``scenario`` bank or banks fail first (the most significant is the
    largest borrower); each round, a bank fails when ``loss_param`` (theta)
    times its loans to the banks failed so far is greater than its capital."""

    kind: Literal["sequential-default"] = "sequential-default"
    loss_param: str
    capital_param: str
    scenario: Literal["most-significant", "second", "tenth", "top-two"] = "most-significant"


class StopLossCascadeRule(_Frozen):
    """Osler's stop-loss price cascades (FRBNY Staff Report 150, 2002; J.
    Int. Money Finance 24, 219-241 (2005); engine E2, no network).  A
    currency price, in points, faces resting orders at each price level:
    stop-loss buys and take-profit sells above it, stop-loss sells and
    take-profit buys below.  Orders arrive at a rate that holds
    ``density_param`` (D) take-profit orders per level on average, stop-loss
    orders ``ratio_param`` (rho) times as many, spread over the price endings
    00-99 as the source's clustering says (or evenly), and each is cancelled
    with probability 1 / ``lifetime_param`` per minute.  Each minute the
    price moves by a normal shock of s.d. ``shock_param`` plus
    ``impact_param`` (lambda) points per order of net buying executed the
    minute before; every order the move passes is executed."""

    kind: Literal["stop-loss-cascade"] = "stop-loss-cascade"
    shock_param: str
    impact_param: str
    density_param: str
    ratio_param: str
    lifetime_param: str
    orders: Literal["both", "stop-loss", "take-profit"] = "both"
    clustering: Literal["source", "uniform"] = "source"


class BubbleRidingRule(_Frozen):
    """Abreu and Brunnermeier's bubbles and crashes (LSE FMG DP 401, 2002;
    Econometrica 71, 173-204 (2003); engine E2, no network).  The price
    grows as e^{g t}; from t0 ~ Exp(``hazard_param``) the fraction
    1 - e^{-(g - r)(t - t0)} of it is a bubble (``growth_param`` g,
    ``rate_param`` r).  ``agents_param`` arbitrageurs become aware of it one
    after another over ``window_param`` (eta) time units; each then sells out
    by its ``strategy``: the source's unique equilibrium, at once
    (``immediate``) or never (``hold``).  The bubble bursts when more than
    the share ``absorption_param`` (kappa) has sold, or at t0 +
    ``horizon_param`` (tau_bar)."""

    kind: Literal["bubble-riding"] = "bubble-riding"
    hazard_param: str
    window_param: str
    absorption_param: str
    growth_param: str
    rate_param: str
    horizon_param: str
    agents_param: str
    strategy: Literal["equilibrium", "immediate", "hold"] = "equilibrium"


class TileAssemblyRule(_Frozen):
    """Rothemund and Winfree's Tile Assembly Model (Proc. 32nd ACM STOC,
    459-468 (2000); engine E2, no network: the square lattice is the
    model's own).  From a seed tile, one tile at a time joins an empty site
    next to the assembly when the summed strength of its matching sides is
    at least the temperature; the joining tile and site are drawn at random
    among those allowed.  ``tiles`` picks the tile set: the binary counter
    of Fig. 1, the N^2 square of Fig. 2a, the comb of Fig. 2b or the 2N
    square of Fig. 4a, with N = ``size_param`` (the counter's width in bits).
    ``temperature`` overrides the set's own (2, 1, 1 and 2)."""

    kind: Literal["tile-assembly"] = "tile-assembly"
    size_param: str
    tiles: Literal["counter", "square-n2", "comb", "square-2n"] = "counter"
    temperature: int | None = None


class SelfishMiningRule(_Frozen):
    """Eyal and Sirer's selfish mining (arXiv 1311.0243, Financial
    Cryptography 2014; engine E1, no network).  Each step one block is
    found: by the pool with probability ``power_param`` (alpha), otherwise
    by the honest miners.  Under ``selfish`` the pool follows Algorithm 1
    (Selfish-Mine), keeping its blocks private and publishing them to
    override the public branch; when two branches of length one compete,
    the share ``tie_param`` (gamma) of the honest miners mines on the
    pool's.  Under ``honest`` the pool publishes every block at once."""

    kind: Literal["selfish-mining"] = "selfish-mining"
    power_param: str
    tie_param: str
    strategy: Literal["selfish", "honest"] = "selfish"


class HubsAuthoritiesRule(_Frozen):
    """Kleinberg's hubs and authorities (J. ACM 46 (1999); engine E3).  Each
    node has an authority weight x and a hub weight y, both 1 at first.  Each
    step the I operation sets x to the sum of the hub weights of the nodes
    linking to a node, then the O operation sets y to the sum of the new
    authority weights of the nodes it links to; both vectors are normalised
    to unit length (the Iterate procedure)."""

    kind: Literal["hubs-authorities"] = "hubs-authorities"


class PowerControlRule(_Frozen):
    """Foschini and Miljanic's distributed power control (IEEE Trans. Veh.
    Technol. 42 (1993); engine E3, no network).  ``users_param`` links share
    one channel on a square torus of 8 x 8 cells with a base at each cell
    centre; gains fall with distance to the power ``decay_param`` with
    log-normal shadowing of ``shadow_param`` dB.  Each step every link sets
    its power by Eq. (13a), P <- (1 - beta) P + beta (rho / rho_i) P, from
    its own measured signal-to-interference ratio rho_i; ``target_param`` is
    rho in dB, ``step_param`` beta, ``noise_param`` the receiver noise in
    dB.  Powers start at 0; with ``max_power_param`` > 0 a link that would
    need more than that learns that coexistence is impossible."""

    kind: Literal["power-control"] = "power-control"
    users_param: str
    target_param: str
    step_param: str
    noise_param: str
    decay_param: str
    shadow_param: str
    max_power_param: str


class SecondOrderConsensusRule(_Frozen):
    """Ren and Atkins's second-order consensus (Int. J. Robust Nonlinear
    Control 17 (2007); engine E3).  Each node has a position x and a velocity
    z, x' = z, and z' = -``damping_param`` z - sum over the nodes it hears
    of (x_i - x_j) + ``gamma_param`` (z_i - z_j) (protocol (4), or (12) when
    the damping alpha is positive).  A directed link from j to i means i
    hears j.  The flow is integrated exactly over steps of ``dt_param``."""

    kind: Literal["second-order-consensus"] = "second-order-consensus"
    gamma_param: str
    damping_param: str
    dt_param: str


class ValueIterationRule(_Frozen):
    """Bellman's Markovian decision process (J. Math. Mech. 6 (1957); engine
    E3).  Each node is a state with ``actions_param`` decisions; decision q
    earns a reward b_i(q), uniform on [0, 1], and moves to the node itself or
    one of its neighbours with random probabilities (all positive, so a
    power of each transition matrix is positive on a connected network: the
    condition of Sec. 6).  Each step applies Eq. (1.1), f_N(i) = max_q
    [b_i(q) + sum_j a_ij(q) f_(N-1)(j)], from f_0 = 0 or the initial
    values."""

    kind: Literal["value-iteration"] = "value-iteration"
    actions_param: str


class QuantumStochasticWalkRule(_Frozen):
    """Whitfield, Rodriguez-Rosario and Aspuru-Guzik's quantum stochastic walk
    (Phys. Rev. A 81 (2010); engine E3).  The walker's density matrix
    follows L_omega[rho] = -(1 - omega) i [H, rho] + omega (jump terms), with
    H = M, M = gamma (D - A) the graph's generator (``rate_param``).  The
    ``jumps`` are 'classical' (one L = M_kk' |k><k'| per entry of M, so omega
    = 1 is the classical random walk) or 'single' (one L = M).
    ``mix_param`` is omega, ``dt_param`` the time between recorded states."""

    kind: Literal["quantum-stochastic-walk"] = "quantum-stochastic-walk"
    rate_param: str
    mix_param: str
    dt_param: str
    jumps: Literal["classical", "single"] = "classical"


class LinearNoisyNetworkRule(_Frozen):
    """Galan's linear stochastic network (PLoS ONE 3 (2008) e2148; engine E3,
    no network: the units sit on a ``side_param`` x ``side_param`` lattice
    with wrap-around boundaries).  Couplings W follow a Gabor kernel of
    period ``period_param`` and width ``width_param`` plus 25% random
    variability, scaled to 2-norm ``gain_param``.  Each step u <- A u + xi
    with A = (1 - alpha dt) E + W dt and xi normal with standard deviation
    sigma dt (Eq. 3); ``decay_param`` is alpha, ``noise_param`` sigma,
    ``dt_param`` dt."""

    kind: Literal["linear-noisy-network"] = "linear-noisy-network"
    side_param: str
    period_param: str
    width_param: str
    gain_param: str
    decay_param: str
    noise_param: str
    dt_param: str


class TrustDistrustRule(_Frozen):
    """Guha, Kumar, Raghavan and Tomkins's propagation of trust and distrust
    (WWW 2004; engine E3).  Links carry trust (+1) or distrust (-1): a
    negative link weight is distrust; on a network without signs each link
    is distrust with probability ``distrust_param``.  Beliefs spread through
    C = a1 B + a2 B^T B + a3 B^T + a4 B B^T with weights ``direct_param``,
    ``cocitation_param``, ``transpose_param`` and ``coupling_param``, for
    ``steps_param`` K steps; ``propagation`` picks how distrust spreads
    (Sec. 3.2.1) and ``iteration`` EIG or WLC with discount ``gamma_param``
    (Sec. 3.2.2).  ``trials_param`` links are masked one at a time and
    predicted back with global, local and majority rounding (Secs. 3.2.3, 5)."""

    kind: Literal["trust-distrust"] = "trust-distrust"
    direct_param: str
    cocitation_param: str
    transpose_param: str
    coupling_param: str
    steps_param: str
    gamma_param: str
    distrust_param: str
    trials_param: str
    propagation: Literal["trust-only", "one-step", "propagated"] = "one-step"
    iteration: Literal["eig", "wlc"] = "eig"


class MarketScoringRule(_Frozen):
    """Hanson's market scoring rule (J. Prediction Markets 1 (2007); engine
    E3, no network).  The events are the 2^``base_param`` combinations of
    binary base variables; the patron's initial report is drawn from the
    seed, and the true event from it.  Traders arrive one at a time
    (``traders_param`` of them), each with a private signal that names the
    true event with chance ``accuracy_param`` (otherwise a random event);
    each updates the current report by its signal and reports the result,
    and is paid s_i(new) - s_i(old) under the ``scoring`` rule with
    liquidity ``liquidity_param`` b."""

    kind: Literal["market-scoring-rule"] = "market-scoring-rule"
    base_param: str
    liquidity_param: str
    traders_param: str
    accuracy_param: str
    scoring: Literal["log", "quadratic"] = "log"


class PropagatorRule(_Frozen):
    """Bouchaud, Gefen, Potters and Wyart's trade superposition model
    (Quant. Finance 4 (2004); engine E3, no network).  ``trades_param``
    trades with signs whose autocorrelation is C0 / l^gamma
    (``c0_param``, ``gamma_param``, Eq. 7); the price is the sum of the
    impact of every past trade through the propagator G0(l) = Gamma0
    l0^beta / (l0 + l)^beta (``gamma0_param``, ``l0_param``,
    ``beta_param``, Eqs. 12, 22), plus independent noise of variance
    ``noise_param`` per trade."""

    kind: Literal["impact-propagator"] = "impact-propagator"
    trades_param: str
    c0_param: str
    gamma_param: str
    gamma0_param: str
    l0_param: str
    beta_param: str
    noise_param: str


class GeomorphologicIUHRule(_Frozen):
    """Rodriguez-Iturbe and Valdes's geomorphologic instantaneous unit
    hydrograph of a third-order basin (Water Resour. Res. 15 (1979); engine
    E3, no network: the basin is described by Horton's ratios).  Rain
    falls at once, evenly, on a basin with bifurcation, area and length
    ratios ``rb_param``, ``ra_param``, ``rl_param`` and third-order stream
    length ``length_param`` (km); drops move through the stream orders as a
    continuous-time Markov chain at velocity ``velocity_param`` (m/s), and
    the state probabilities are advanced exactly by ``dt_param`` hours a
    step."""

    kind: Literal["geomorphologic-iuh"] = "geomorphologic-iuh"
    rb_param: str
    ra_param: str
    rl_param: str
    length_param: str
    velocity_param: str
    dt_param: str


class MomentumDiffusionRule(_Frozen):
    """Hong and Stein's gradual information diffusion with momentum traders
    (J. Finance 54 (1999); engine E3, no network).  Each month a news shock
    of standard deviation ``sigma_param`` starts to spread and enters the
    newswatchers' price over ``z_param`` months; momentum traders hold for
    ``horizon_param`` months and trade phi times last month's price change,
    phi solving Eq. (7) for risk tolerance ``tolerance_param``."""

    kind: Literal["momentum-diffusion"] = "momentum-diffusion"
    z_param: str
    horizon_param: str
    sigma_param: str
    tolerance_param: str


class BackpropagationRule(_Frozen):
    """Rumelhart, Hinton and Williams's back-propagation (Nature 323 (1986);
    engine E3, no network: the layered net is built from the parameters).
    A net with ``inputs_param`` input units, ``hidden_param`` hidden units
    and one output unit learns to detect mirror symmetry of its binary
    input (Fig. 1).  Each sweep accumulates dE/dw over all 2^n cases by the
    backward pass and changes the weights by Eq. (9) with rate
    ``rate_param`` and momentum ``momentum_param``; the first weights are
    uniform in +-``init_param``."""

    kind: Literal["backpropagation"] = "backpropagation"
    inputs_param: str
    hidden_param: str
    rate_param: str
    momentum_param: str
    init_param: str


class OnOffAggregationRule(_Frozen):
    """Willinger, Taqqu, Sherman and Wilson's superposition of ON/OFF
    sources (SIGCOMM '95, the conference version of IEEE/ACM Trans.
    Networking 5 (1997); engine E5, no network).  ``sources_param`` sources
    each send 1 per slot in ON-periods and 0 in OFF-periods; period lengths
    are discrete Pareto with tail index ``alpha_param``; the load is summed
    over blocks of ``block_param`` slots.  Periods are ON with probability
    1/2 independently (the idealized model of Theorem 1) unless
    ``alternating`` is set, when ON and OFF strictly alternate."""

    kind: Literal["onoff-aggregation"] = "onoff-aggregation"
    sources_param: str
    alpha_param: str
    block_param: str
    alternating: bool = False


class TargetCellViralRule(_Frozen):
    """Perelson, Neumann, Markowitz, Leonard and Ho's decay of HIV-1 after a
    protease inhibitor (Science 271 (1996); engine E4, no network).  From
    quasi steady state, the drug makes a share ``eta_param`` of new virions
    noninfectious; virions are cleared at rate ``c_param`` and infected cells
    die at rate ``delta_param`` (Eqs. 3-5, note 9), with target cells at T0.
    ``v0_param`` is the plasma load before treatment and ``dt_param`` the
    output step in days."""

    kind: Literal["target-cell-viral"] = "target-cell-viral"
    c_param: str
    delta_param: str
    eta_param: str
    v0_param: str
    dt_param: str


class CollectiveMemoryRule(_Frozen):
    """Candia, Jara-Figueroa, Rodriguez-Sickert, Barabasi and Hidalgo's
    communicative and cultural memory (Nature Human Behaviour 3 (2019);
    engine E4, no network).  Communicative memory u starts at ``n_param``,
    fades at rate ``p_param`` and passes into cultural memory at rate
    ``r_param``; cultural memory v fades at rate ``q_param`` (Eqs. 2-3).
    ``dt_param`` is the output step; with ``discrete`` set, the update of
    Fig. 2a is used, one step per unit of time."""

    kind: Literal["collective-memory"] = "collective-memory"
    p_param: str
    q_param: str
    r_param: str
    n_param: str
    dt_param: str
    discrete: bool = False


class AdaptiveContactRule(_Frozen):
    """Fenichel and co-authors' epidemic with adaptive contacts (PNAS 108
    (2011); engine E4, no network).  Daily SIR in which susceptibles choose
    their contacts to maximise expected discounted utility over a planning
    horizon of ``horizon_param`` days (Eqs. 5-8): utility (b C - C^2)^gamma
    with ``b_s_param`` for the healthy and ``b_i_param`` for the infected,
    exponent ``gamma_param``, daily discount factor ``discount_param``,
    infection parameter ``beta_param`` and recovery rate ``v_param``.  The
    epidemic starts with a share ``i0_param`` infected.  With ``ex_ante``
    set, everyone keeps the pre-epidemic contacts b_s/2 (the classic model
    of Fig. 1)."""

    kind: Literal["adaptive-contact"] = "adaptive-contact"
    b_s_param: str
    b_i_param: str
    gamma_param: str
    discount_param: str
    beta_param: str
    v_param: str
    horizon_param: str
    i0_param: str
    ex_ante: bool = False


class ChemotaxisAggregationRule(_Frozen):
    """Keller and Segel's slime-mould aggregation model (J. Theor. Biol. 26
    (1970); engine E4, no network).  The simplified Eqs. 3.4-3.5 on a ring of
    length ``length_param`` cut into ``cells_param`` cells: acrasin rho is
    made by amoebae at f(rho) = ``f0_param`` + ``f1_param`` rho each, decays
    at k(rho) = ``k_max_param`` / (1 + ``k_sat_param`` rho) and diffuses with
    ``d_rho_param``; amoebae diffuse with ``d2_param`` and climb the relative
    acrasin gradient with sensitivity ``delta_param`` (D1 = delta a / rho,
    Eq. 2.3).  They start at the uniform state of mean density ``a0_param``
    plus a perturbation of relative size ``eps_param``: random when
    ``mode_param`` is 0, else the growing eigenmode with that many waves.
    ``dt_param`` is the output step."""

    kind: Literal["chemotaxis-aggregation"] = "chemotaxis-aggregation"
    a0_param: str
    delta_param: str
    d2_param: str
    d_rho_param: str
    k_max_param: str
    k_sat_param: str
    f0_param: str
    f1_param: str
    length_param: str
    cells_param: str
    eps_param: str
    mode_param: str
    dt_param: str


class CrossDiffusionRule(_Frozen):
    """Shigesada, Kawasaki and Teramoto's spatial segregation of interacting
    species (J. Theor. Biol. 79 (1979); engine E4, no network).  Two species
    on [0, ``length_param``] with no flow across the ends move with the
    flows of Eq. 17, J_i = -d/dx[(alpha_i + beta_i1 n1 + beta_i2 n2) n_i]
    - gamma_i n_i dU/dx, in the potential U = ``u_curv_param`` (x -
    ``u_min_param``)^2.  The species start uniform with totals
    ``n1_param`` and ``n2_param``.  With ``competition`` set, the
    Lotka-Volterra terms (eps_i - mu_i1 n1 - mu_i2 n2) n_i of Eq. 26 are
    added.  ``cells_param`` cells; ``dt_param`` is the output step."""

    kind: Literal["cross-diffusion"] = "cross-diffusion"
    alpha1_param: str
    alpha2_param: str
    beta11_param: str
    beta12_param: str
    beta21_param: str
    beta22_param: str
    gamma1_param: str
    gamma2_param: str
    u_curv_param: str
    u_min_param: str
    length_param: str
    n1_param: str
    n2_param: str
    eps1_param: str
    eps2_param: str
    mu11_param: str
    mu12_param: str
    mu21_param: str
    mu22_param: str
    cells_param: str
    dt_param: str
    competition: bool = False


class HitchhikingRule(_Frozen):
    """Maynard Smith and Haigh's hitch-hiking effect (Genet. Res. Camb. 23
    (1974); engine E4, no network).  A favourable allele B of selective
    advantage ``s_param`` sweeps from frequency ``p0_param``, while neutral
    alleles A, a segregate a recombination fraction ``c_param`` away, with A
    at frequency ``r0_param`` on the b chromosomes and absent from the new B
    chromosome.  ``diploid`` uses Eqs. 15-17 with dominance ``h_param``
    instead of the haploid Eqs. 1-4."""

    kind: Literal["hitchhiking"] = "hitchhiking"
    s_param: str
    c_param: str
    h_param: str
    p0_param: str
    r0_param: str
    diploid: bool = False


class CoverageControlRule(_Frozen):
    """Cortes, Martinez, Karatas and Bullo's coverage control (IEEE Trans.
    Robotics and Automation 20 (2004); engine E4, no network).
    ``agents_param`` sensors in the square Q of half-width
    ``half_width_param``, under the Gaussian density exp(-``sharp_param``
    ||q - centre||^2) centred at (``cx_param``, ``cy_param``) and
    represented on a grid of ``cells_param`` by ``cells_param`` points.
    Each sensor follows the continuous-time Lloyd law of Eq. 6, p_i' =
    -``gain_param`` (p_i - C_i), in steps of ``dt_param``; with
    ``discrete`` set, each step instead moves it a fraction
    ``move_param`` of the way to its centroid, a member of the
    discrete-time family of Section III-B (a jump to the centroid at
    ``move_param`` = 1 is the classic Lloyd algorithm)."""

    kind: Literal["coverage-control"] = "coverage-control"
    agents_param: str
    gain_param: str
    sharp_param: str
    cx_param: str
    cy_param: str
    half_width_param: str
    cells_param: str
    move_param: str
    dt_param: str
    discrete: bool = False


class BiasedAssimilationRule(_Frozen):
    """Dandekar, Goel and Lee's biased opinion formation (PNAS 110 (2013);
    engine E4, no network).  Opinions on a two-island network of
    ``n1_param`` and ``n2_param`` people, each joined to a share
    ``ps_param`` of its own island and ``pd_param`` of the other
    (Definition 4.1), follow Eq. 2.3 with bias ``bias_param`` and
    self-weight ``self_weight_param``; island 1 starts at ``x0_param`` and
    island 2 at 1 - ``x0_param``.  With ``environment`` set, one person
    instead faces a fixed environment of average opinion ``env_param``
    (Eq. 2.4); with ``flocking`` set, everyone averages towards the mean
    by a fraction ``flock_param`` (Eq. 3.2)."""

    kind: Literal["biased-assimilation"] = "biased-assimilation"
    n1_param: str
    n2_param: str
    ps_param: str
    pd_param: str
    bias_param: str
    self_weight_param: str
    x0_param: str
    env_param: str
    flock_param: str
    environment: bool = False
    flocking: bool = False


class HipsterDelayRule(_Frozen):
    """Touboul's hipster model (Discrete Contin. Dyn. Syst. B 24 (2019);
    engine E4, no network).  The large-population limit of Section 2.1: a
    share ``q_param`` of the population are anti-conformists, everyone
    feels the same trend after a delay ``delay_param``, with interaction
    weight ``weight_param`` and sigmoid gain ``beta_param``.  The mean
    choice z follows z' = -2 [z + (2q-1) tanh(beta J z(t - tau))], started
    from the constant history ``z0_param``, in steps of ``dt_param``."""

    kind: Literal["hipster-delay"] = "hipster-delay"
    q_param: str
    beta_param: str
    weight_param: str
    delay_param: str
    z0_param: str
    dt_param: str


class AdaptiveOscillatorRule(_Frozen):
    """Righetti, Buchli and Ijspeert's adaptive frequency oscillator
    (Physica D 216 (2006); engine E4, no network).  A Hopf oscillator of
    amplitude parameter ``mu_param`` is driven by the periodic input
    F = ``mean_param`` + sum over n of ``amp<n>_param`` sin(n
    ``base_freq_param`` t) with coupling ``eps_param``, and learns the
    input's frequency through the dynamic Hebbian rule of Eq. 38 from the
    starting frequency ``omega_init_param`` (Eqs. 36-38), in steps of
    ``dt_param``.  With ``van_der_pol`` set, the Hopf oscillator is
    replaced by the relaxation oscillator of Eqs. 49-51 with nonlinearity
    ``alpha_param``, whose learning rule carries the opposite sign."""

    kind: Literal["adaptive-oscillator"] = "adaptive-oscillator"
    mu_param: str
    eps_param: str
    omega_init_param: str
    base_freq_param: str
    amp1_param: str
    amp2_param: str
    amp3_param: str
    amp4_param: str
    mean_param: str
    alpha_param: str
    dt_param: str
    van_der_pol: bool = False


class InertialSpinRule(_Frozen):
    """Cavagna et al.'s inertial spin model of collective motion (J. Stat.
    Phys. 158 (2015); engine E4, no network).  ``count_param`` particles of
    fixed speed ``speed_param`` fly in a box set by ``density_param``, each
    aligning with its ``neighbours_param`` nearest neighbours with strength
    ``alignment_param``.  A turn reaches a particle's flight direction only
    through its spin, which carries generalised inertia ``inertia_param``,
    friction ``friction_param`` and noise of temperature
    ``temperature_param`` (Eqs. 54-56, in steps of ``dt_param``).  One
    particle is turned by ``turn_param`` over a ramp of ``ramp_param``, as
    the initiator of Section V, and every particle starts with a spin of
    size ``spin0_param`` about the z axis (zero, as in Section V, unless a
    flock already turning is wanted).  With ``vicsek`` set, the overdamped limit
    of Eq. 40 is run instead, in which the force turns the velocity
    directly."""

    kind: Literal["inertial-spin"] = "inertial-spin"
    count_param: str
    neighbours_param: str
    alignment_param: str
    inertia_param: str
    friction_param: str
    temperature_param: str
    speed_param: str
    density_param: str
    turn_param: str
    ramp_param: str
    spin0_param: str
    dt_param: str
    vicsek: bool = False


class AdaptiveDynamicsRule(_Frozen):
    """Geritz, Kisdi, Meszena and Metz's adaptive dynamics (IIASA WP-96-114
    / Evol. Ecol. 12 (1998); engine E4, no network).  The haploid Levene
    soft-selection example of their last section: ``patches_param`` patches
    of equal size, with evenly spaced within-patch optima spanning
    ``difference_param`` and bell-shaped survival of width ``width_param``
    (Eq. 22).  The numbers of each resident strategy follow Eq. 19 from a
    population of ``total_param`` starting at ``start_param``; each
    generation a mutant appears with probability ``mutation_rate_param``,
    a step of typical size ``mutation_radius_param`` from a parent chosen
    by abundance, and enters at a share ``inoculation_param``.  A strategy
    is dropped below a share of ``extinction_param``, and strategies within
    ``cluster_param`` of one another count as one branch."""

    kind: Literal["adaptive-dynamics"] = "adaptive-dynamics"
    patches_param: str
    difference_param: str
    width_param: str
    total_param: str
    start_param: str
    mutation_rate_param: str
    mutation_radius_param: str
    inoculation_param: str
    extinction_param: str
    cluster_param: str


class StefanIceRule(_Frozen):
    """Stefan's moving-boundary problem for growing ice (Ann. Phys. 278
    (1891); engine E4, no network).  Heat conducts through an ice layer of
    conductivity ``conductivity_param``, specific heat
    ``specific_heat_param``, density ``density_param`` and latent heat
    ``latent_param``, with the surface held ``cold_param`` degrees below
    freezing and the water at freezing beneath.  The layer starts at
    ``start_param`` thick and its lower face moves at the speed the heat
    arriving there can freeze (Eq. 6), on ``cells_param`` cells of the
    layer's own depth and in steps of ``dt_param``.  With ``winter`` set,
    the surface cold instead rises from zero to ``cold_param`` and back
    over a winter of ``season_param``, as in the polar measurements."""

    kind: Literal["stefan-ice"] = "stefan-ice"
    conductivity_param: str
    specific_heat_param: str
    density_param: str
    latent_param: str
    cold_param: str
    season_param: str
    start_param: str
    cells_param: str
    dt_param: str
    winter: bool = False


class LeakyAccumulatorRule(_Frozen):
    """Usher and McClelland's leaky competing accumulator (Psychological
    Review 108 (2001); engine E4, no network).  ``alternatives_param``
    accumulators integrate their inputs, the first receiving
    ``rho_correct_param`` and the rest ``rho_other_param``, while leaking
    at rate ``leak_param``, inhibiting each other with weight
    ``inhibition_param`` and taking Gaussian noise of standard deviation
    ``noise_param``, in Euler steps of ``dt_tau_param`` (Eq. 4).  For the
    first ``onset_param`` steps every unit instead receives the
    background input ``background_param``, as in Fig. 1.  A trial
    ends when a unit reaches ``threshold_param``, or when the lead over
    the next most active unit reaches it if ``difference_criterion`` is
    set; a threshold of zero leaves the response to the end of the run.
    With ``linear`` set, activations are not truncated at zero, so the
    run follows the linear Eq. 3 exactly."""

    kind: Literal["leaky-accumulator"] = "leaky-accumulator"
    alternatives_param: str
    rho_correct_param: str
    rho_other_param: str
    leak_param: str
    inhibition_param: str
    noise_param: str
    dt_tau_param: str
    threshold_param: str
    background_param: str
    onset_param: str
    linear: bool = False
    difference_criterion: bool = False


class StdpRule(_Frozen):
    """Song, Miller and Abbott's spike-timing-dependent plasticity
    (Nature Neuroscience 3 (2000); engine E4, no network).  An
    integrate-and-fire neuron takes ``n_exc_param`` excitatory Poisson
    inputs at ``rate_exc_param`` and ``n_inh_param`` inhibitory ones at
    ``rate_inh_param`` with peak conductance ``g_inh_param``, and
    modifies each excitatory peak conductance, bounded by
    ``g_max_param``, by the traces of Methods: ``a_plus_param`` for a
    presynaptic spike before a postsynaptic one and ``ratio_param``
    times that for the reverse order, both decaying with
    ``tau_stdp_param``.  The conductances start at ``start_fraction_param``
    of the maximum, the membrane is stepped by ``dt_param`` and results
    are recorded once every ``block_param``.  With ``correlated`` set the
    input rates fluctuate together over ``tau_c_param`` by correlation
    parameters spread up to ``correlation_param``; with ``rate_spread``
    set the synapses keep fixed rates spread up to ``rate_high_param``;
    with ``frozen`` set the conductances do not change at all."""

    kind: Literal["stdp"] = "stdp"
    n_exc_param: str
    n_inh_param: str
    rate_exc_param: str
    rate_inh_param: str
    rate_high_param: str
    g_max_param: str
    g_inh_param: str
    a_plus_param: str
    ratio_param: str
    tau_stdp_param: str
    correlation_param: str
    tau_c_param: str
    start_fraction_param: str
    dt_param: str
    block_param: str
    correlated: bool = False
    rate_spread: bool = False
    frozen: bool = False


class QuorumSensingRule(_Frozen):
    """Dockery and Keener's quorum-sensing model (Bulletin of
    Mathematical Biology 63 (2001); engine E4, no network).  Cells of
    volume fraction ``rho_param`` in a layer of thickness
    ``thickness_param`` make autoinducer at the autocatalytic rate
    ``v_a_param`` A^2 / (``k_half_param`` + A^2) + ``a0_param``, lose it
    at ``k_a_param``, and exchange it with the extracellular space
    through the membrane conductance ``delta_param``; outside it
    diffuses, decays at ``k_e_param`` and leaves the top of the layer
    through ``alpha_param`` (Eqs. 22-26).  The layer is held on
    ``cells_param`` grid points and recorded every ``block_param`` of
    time, starting from ``start_param`` everywhere.  With ``well_mixed``
    set the layer is dropped for the single equation of Section 2; with
    ``growing`` set it thickens as ``growth_rate_param``
    (``final_thickness_param`` - L), and a ``reset_time_param`` above
    zero sheds it back to ``reset_thickness_param`` at that time."""

    kind: Literal["quorum-sensing"] = "quorum-sensing"
    v_a_param: str
    k_half_param: str
    a0_param: str
    delta_param: str
    k_e_param: str
    k_a_param: str
    rho_param: str
    thickness_param: str
    alpha_param: str
    growth_rate_param: str
    final_thickness_param: str
    reset_time_param: str
    reset_thickness_param: str
    start_param: str
    cells_param: str
    block_param: str
    well_mixed: bool = False
    growing: bool = False


class SelfOrganizingMapRule(_Frozen):
    """Kohonen's self-organizing map (Biological Cybernetics 43 (1982);
    engine E4, no network).  A ``rows_param`` by ``cols_param`` array of
    units answers each input with a dot product, and the winner and its
    nearest neighbours rotate their weights towards the input with a
    gain that starts at ``gain_param`` and falls as 1/t over
    ``gain_decay_param`` steps (Eqs. 1-3); the next ring out is moved
    by ``outer_gain_param`` of that, which is the longer range of
    Simulation 3.  The inputs are unit vectors in ``dimension_param``
    dimensions, or, with ``frequency`` set, the outputs of
    ``resonators_param`` second-order filters of quality
    ``quality_param`` tuned between ``resonator_low_param`` and
    ``resonator_high_param``, driven at frequencies between
    ``train_low_param`` and ``train_high_param``, of which each unit
    hears ``inputs_per_unit_param``.  With ``constant_gain`` set the
    gain does not fall, which is the case Simulation 1 says will not
    settle."""

    kind: Literal["self-organizing-map"] = "self-organizing-map"
    rows_param: str
    cols_param: str
    gain_param: str
    gain_decay_param: str
    outer_gain_param: str
    dimension_param: str
    resonators_param: str
    quality_param: str
    resonator_low_param: str
    resonator_high_param: str
    train_low_param: str
    train_high_param: str
    inputs_per_unit_param: str
    frequency: bool = False
    constant_gain: bool = False
    winner_only: bool = False


class DynamicalSynapseRule(_Frozen):
    """The spiking network with depressive synapses of Levina, Herrmann
    and Geisel (Nature Physics 3 (2007) 857-860; engine E4, no network).
    ``neurons_param`` integrate-and-fire units are driven one at a time
    by ``external_input_param``, and a unit that passes threshold
    delivers u J / N to every other unit (Eq. 1), so that an avalanche
    runs out within the drive interval.  Each synapse recovers towards
    ``alpha_param`` / u over ``recovery_param`` N steps and loses the
    fraction ``usage_param`` of what is left at every spike of its
    presynaptic neuron (Eq. 2), which drives the mean strength towards
    the critical value.  With ``static`` set the synapses do not move
    and every connection carries the strength ``alpha_param``, the a0 of
    Eq. 11 and Fig. 3.  The first ``settle_param`` steps are left out of
    the avalanche statistics."""

    kind: Literal["dynamical-synapses"] = "dynamical-synapses"
    neurons_param: str
    alpha_param: str
    usage_param: str
    recovery_param: str
    external_input_param: str
    settle_param: str
    static: bool = False


class PredictiveCodingRule(_Frozen):
    """Rao and Ballard's hierarchical predictive-coding network (Nature
    Neuroscience 2 (1999) 79-87; engine E4, no network).
    ``modules_param`` level-1 modules each code a ``patch_param`` square
    window of the image, offset by ``offset_param`` pixels, with
    ``level1_units_param`` responses apiece, and one level-2 module of
    ``level2_units_param`` responses predicts them all (Eq. 3).  The
    responses are brought to the stationary point of Eq. 7, which
    weighs the bottom-up residual by 1 / ``noise_param``, the top-down
    residual by 1 / ``top_noise_param`` and the Gaussian priors by
    ``prior1_param`` and ``prior2_param``, and the bases then take one
    step of the Hebbian rule of Eq. 9 at a rate that starts at
    ``learning_rate_param`` and is divided by
    ``learning_decay_param`` every ``inputs_per_decay_param`` inputs,
    with weight decay ``weight_decay_param``.  With ``no_feedback`` set
    the prediction from level 2 is removed when the length-tuning
    curves are measured, which is Fig. 5a, training always keeping it; with
    ``lateral`` set the responses are integrated from Eq. 8, the same
    dynamics written with lateral weights, at step
    ``learning_step_param`` and rate ``rate_param``.  The training
    images are ``images_param`` canvases of ``image_size_param`` pixels
    carrying ``lines_per_image_param`` straight edges, and the input
    arbor is weighted by a Gaussian of width
    ``window_width_param``."""

    kind: Literal["predictive-coding"] = "predictive-coding"
    level1_units_param: str
    level2_units_param: str
    patch_param: str
    modules_param: str
    offset_param: str
    noise_param: str
    top_noise_param: str
    prior1_param: str
    prior2_param: str
    weight_decay_param: str
    learning_rate_param: str
    learning_decay_param: str
    inputs_per_decay_param: str
    learning_step_param: str
    rate_param: str
    window_width_param: str
    image_size_param: str
    lines_per_image_param: str
    images_param: str
    no_feedback: bool = False
    lateral: bool = False


class KineticProofreadingRule(_Frozen):
    """Hopfield's kinetic-proofreading scheme (Proc. Nat. Acad. Sci.
    USA 71 (1974) 4135-4139; engine E4, no network).  The correct
    substrate and the wrong one are held at ``substrate_param`` against
    ``enzyme_param`` recognition sites; each binds at
    ``on_rate_param``, leaves the Michaelis complex at
    ``off_rate_param`` for the correct substrate and at that divided by
    ``f0_param`` for the wrong one, is driven on to the high-energy
    intermediate at ``forward_param`` and back at ``back_param``,
    leaves that intermediate by the rejection path at
    ``star_off_param``, scaled the same way, or reaches it from free
    substrate at ``star_on_param``, and is turned into product at
    ``product_rate_param`` (Eqs. 4 and 8).  ``stages_param`` driven
    intermediates in series stack the discrimination.  With
    ``undriven`` set the back rate is fixed by the equilibrium
    constraint of Eq. 6, and with ``no_rejection`` set the rejection
    path of reaction 3 is removed."""

    kind: Literal["kinetic-proofreading"] = "kinetic-proofreading"
    f0_param: str
    on_rate_param: str
    off_rate_param: str
    star_on_param: str
    star_off_param: str
    forward_param: str
    back_param: str
    product_rate_param: str
    substrate_param: str
    enzyme_param: str
    stages_param: str
    step_param: str
    undriven: bool = False
    no_rejection: bool = False


class AuxinTransportRule(_Frozen):
    """The auxin-driven polarized transport model of Jonsson, Heisler,
    Shapiro, Meyerowitz and Mjolsness (Proc. Natl. Acad. Sci. USA 103
    (2006) 1633-1638; engine E4, no network).  ``cells_param`` cells in
    a periodic row, or a square sheet of that side with ``grid`` set,
    each hold an auxin concentration starting at ``level_param`` give
    or take ``spread_param``, and move auxin by Eq. 1: passively at
    ``passive_param`` and actively at ``active_param`` through
    ``total_pin_param`` of the efflux carrier PIN1 per cell, whose
    polarization is taken at the equilibrium of the linear feedback, so
    that the share facing a neighbour is that neighbour's share of the
    surrounding auxin.  Only the ratio of the passive strength to the
    product of the other two matters.  With ``no_active`` set the
    carrier is removed, leaving plain diffusion.  Each step advances
    the concentrations by ``step_param`` of time."""

    kind: Literal["auxin-transport"] = "auxin-transport"
    cells_param: str
    passive_param: str
    active_param: str
    total_pin_param: str
    level_param: str
    spread_param: str
    step_param: str
    grid: bool = False
    no_active: bool = False


class IdiotypicNetworkRule(_Frozen):
    """De Boer and Perelson's developing idiotypic network (J. theor.
    Biol. 149 (1991) 381-424; engine E4, no network).  Each clone obeys
    Eqs. 1 to 5: the field on it is the sum of the complementary
    antibodies weighted by affinity, cells proliferate at
    ``proliferation_param`` times the bell-shaped activation of that
    field, which peaks between ``onset_param`` and
    ``suppression_param``, and die at ``cell_decay_param``; antibody is
    secreted at ``secretion_param`` times the cells times the gearing
    up, and removed at ``antibody_decay_param`` and at
    ``complex_decay_param`` times the field; and the gearing up follows
    the activation at ``gearing_param``.  The bone marrow sends
    ``marrow_clones_param`` new clones a day, each a random bit string
    of ``string_length_param`` bits, two clones interacting when their
    aligned strings are complementary over at least
    ``threshold_param`` adjacent positions; a clone leaves when it
    holds less than ``least_cells_param`` of a cell and less than
    ``least_antibody_param`` of antibody, and the network is capped at
    ``largest_network_param`` clones.  With ``two_clones`` set the pair
    of complementary clones of Fig. 3 is run instead, each fed from the
    marrow at ``marrow_param`` cells a day."""

    kind: Literal["idiotypic-network"] = "idiotypic-network"
    string_length_param: str
    threshold_param: str
    marrow_clones_param: str
    marrow_param: str
    proliferation_param: str
    cell_decay_param: str
    antibody_decay_param: str
    complex_decay_param: str
    secretion_param: str
    gearing_param: str
    onset_param: str
    suppression_param: str
    least_cells_param: str
    least_antibody_param: str
    step_param: str
    largest_network_param: str
    two_clones: bool = False


class PlanarPolarityRule(_Frozen):
    """The planar cell polarity model of Amonlirdviman, Khare, Tree,
    Chen, Axelrod and Tomlin (Science 307 (2005) 423-426; engine E4, no
    network).  ``cells_param`` cells stand in a periodic row, each with
    a proximal and a distal face, holding ``dsh_total_param`` and
    ``pk_total_param`` of Dishevelled and Prickle inside and
    ``fz_total_param`` and ``vang_total_param`` of Frizzled and Van
    Gogh on the faces.  The ten reversible reactions of Eqs. S1-S10 run
    at the forward rates named ``forward_param`` 1 to 10 and the
    reverse rates ``reverse_param`` 1 to 10; Prickle and Van Gogh on a
    face raise the rate at which Dishevelled leaves Frizzled there by
    the factor 1 + ``feedback_strength_param`` times the load to the
    power ``feedback_power_param``, weighting Prickle by
    ``weight_pk_param`` and Van Gogh by ``weight_vang_param``.  The
    distal face multiplies the reverse rates of reactions 1, 5 and 8 by
    the global signal ``bias_param`` = M1 < 1, the only thing that tells
    the two sides apart.  Species that belong to one cell diffuse
    between its two faces at ``diffusion_param``, a cell counts as
    polarized when its Dishevelled asymmetry reaches
    ``hair_threshold_param``, and each step advances the clock by
    ``step_param``.  With ``genotype`` other than wild-type a clone of
    ``clone_cells_param`` cells in the middle of the row loses that
    protein, or has its Prickle multiplied by
    ``overexpression_param``."""

    kind: Literal["planar-polarity"] = "planar-polarity"
    cells_param: str
    clone_cells_param: str
    dsh_total_param: str
    fz_total_param: str
    pk_total_param: str
    vang_total_param: str
    bias_param: str
    feedback_strength_param: str
    feedback_power_param: str
    weight_pk_param: str
    weight_vang_param: str
    diffusion_fz_param: str
    diffusion_vang_param: str
    diffusion_dshfz_param: str
    diffusion_vangpk_param: str
    hair_threshold_param: str
    overexpression_param: str
    step_param: str
    forward_param: str
    reverse_param: str
    genotype: Literal["wild-type", "fz-clone", "vang-clone", "dsh-clone", "pk-clone",
                      "overexpress-pk"] = "wild-type"


class BudwormRule(_Frozen):
    """Ludwig, Jones and Holling's spruce budworm model (Journal of
    Animal Ecology 47 (1978); engine E4, no network).  The budworm grows
    at ``budworm_growth_param`` towards ``capacity_param`` larvae per
    branch and is eaten by birds that take at most
    ``predation_param`` a year, half-saturating at
    ``half_density_param`` larvae per branch (Eq. 3 with Eqs. 13-14).
    The branch surface grows at ``surface_growth_param`` towards
    ``surface_capacity_param`` scaled by the energy reserve (Eq. 10),
    and the reserve grows at ``energy_growth_param`` towards
    ``energy_capacity_param`` while the budworm eats it at
    ``consumption_param`` a larva (Eq. 11).  The run starts from
    ``start_surface_param`` branches, ``start_energy_param`` of reserve
    and ``start_budworm_param`` larvae a branch, is integrated with a
    step of at most ``step_param`` and recorded every
    ``block_param``, and counts an outbreak whenever the density passes
    ``outbreak_param`` larvae a branch.  With ``regenerating`` set the
    capacity and the consumption are damped below the reserve
    ``energy_threshold_param`` (Eqs. 20-22), so the forest comes back
    and outbreaks repeat; with ``fixed_forest`` set the forest is held
    where it started and only the budworm equation is stepped."""

    kind: Literal["budworm"] = "budworm"
    budworm_growth_param: str
    capacity_param: str
    predation_param: str
    half_density_param: str
    surface_growth_param: str
    surface_capacity_param: str
    energy_capacity_param: str
    energy_growth_param: str
    consumption_param: str
    energy_threshold_param: str
    start_surface_param: str
    start_energy_param: str
    start_budworm_param: str
    outbreak_param: str
    step_param: str
    block_param: str
    regenerating: bool = False
    fixed_forest: bool = False


class ProgressiveCollapseRule(_Frozen):
    """Bazant and Verdure's progressive-collapse model (Journal of
    Engineering Mechanics 133 (2007); engine E4, no network).  A tower
    of height ``height_param`` carries ``density_param`` of mass per
    unit height, rising by ``density_slope_param`` over its height, and
    each of its ``story_param``-high stories absorbs
    ``crush_energy_param`` of energy as it is crushed, rising by
    ``energy_slope_param`` over the height; the story at
    ``start_depth_param`` keeps only ``heated_strength_param`` of that.
    A crushed story is compacted to ``compaction_param`` of its height
    and loses the fraction ``ejected_param`` of its mass over the side.
    Gravity is ``gravity_param``, the front is integrated with a step
    of ``step_param`` and the run is recorded every ``block_param``.
    With ``demolition`` set the front starts at rest in the bottom
    story and only the crush-up equation is used; with
    ``crush_down_only`` set the run stops when the front reaches the
    ground."""

    kind: Literal["progressive-collapse"] = "progressive-collapse"
    height_param: str
    gravity_param: str
    compaction_param: str
    density_param: str
    density_slope_param: str
    start_depth_param: str
    story_param: str
    crush_energy_param: str
    energy_slope_param: str
    heated_strength_param: str
    ejected_param: str
    step_param: str
    block_param: str
    demolition: bool = False
    crush_down_only: bool = False


class DaisyworldRule(_Frozen):
    """Watson and Lovelock's Daisyworld (Tellus 35B (1983); engine E4,
    no network).  Black and white daisies of albedo
    ``albedo_black_param`` and ``albedo_white_param`` spread over
    ground of albedo ``albedo_ground_param``, growing by Eq. 1 at a
    rate that peaks at ``optimum_param`` and falls off with
    ``curvature_param``, and dying at ``death_param``; the fertile
    fraction of the planet is ``fertile_param``.  The planet is lit by
    ``solar_param`` times the luminosity and radiates with
    ``stefan_param``, and each patch sits ``insulation_param`` times
    its albedo difference away from the planetary temperature (Eq. 7).
    The run sweeps the luminosity from ``luminosity_start_param`` in
    steps of ``luminosity_step_param``, settling the areas at each
    value with a step of ``step_param`` for at most ``settle_param``
    steps or until nothing moves by more than ``tolerance_param``, and
    seeding a kind that has died out back to ``start_area_param``.
    With ``black_only`` or ``white_only`` set the other kind is kept
    out; with ``cooling`` set the sweep runs downward, and with
    ``quartic`` set the local temperatures follow Eq. 6 rather than its
    linear form."""

    kind: Literal["daisyworld"] = "daisyworld"
    death_param: str
    fertile_param: str
    solar_param: str
    stefan_param: str
    insulation_param: str
    albedo_ground_param: str
    albedo_black_param: str
    albedo_white_param: str
    optimum_param: str
    curvature_param: str
    start_area_param: str
    luminosity_start_param: str
    luminosity_step_param: str
    step_param: str
    settle_param: str
    tolerance_param: str
    black_only: bool = False
    white_only: bool = False
    cooling: bool = False
    quartic: bool = False


class BitTorrentRule(_Frozen):
    """Qiu and Srikant's BitTorrent fluid model (SIGCOMM CCR 34
    (2004); engine E4, no network).  Downloaders arrive at
    ``arrival_param``, give up at ``abort_param``, download at
    ``download_param`` and upload at ``upload_param``, sharing with one
    another at the efficiency ``efficiency_param``; a downloader that
    finishes becomes a seed, and seeds leave at
    ``seed_departure_param``.  The run starts from
    ``start_downloaders_param`` downloaders and ``start_seeds_param``
    seeds, is integrated with a step of ``step_param`` and recorded
    every ``block_param``.  With ``piece_sharing`` set the efficiency
    is computed instead from ``pieces_param`` pieces and at most
    ``max_peers_param`` connections (Eq. 7); with ``fluctuations`` set
    the Ornstein-Uhlenbeck wander of Eqs. 12-13 is added to the two
    counts."""

    kind: Literal["bittorrent"] = "bittorrent"
    arrival_param: str
    upload_param: str
    download_param: str
    abort_param: str
    seed_departure_param: str
    efficiency_param: str
    pieces_param: str
    max_peers_param: str
    start_downloaders_param: str
    start_seeds_param: str
    step_param: str
    block_param: str
    fluctuations: bool = False
    piece_sharing: bool = False


class ShellTurbulenceRule(_Frozen):
    """Ohkitani and Yamada's shell model of three-dimensional
    turbulence (Progress of Theoretical Physics 81 (1989); engine E4,
    no network).  ``shells_param`` shells at wavenumbers
    ``base_wavenumber_param`` times ``ratio_param`` to the power of the
    shell number each carry one complex amplitude, coupled to their two
    neighbours on each side with the coefficients of Eq. 2.2 built from
    ``coupling_param``.  Energy is put in at ``forced_shell_param`` by
    a steady force of components ``force_real_param`` and
    ``force_imaginary_param`` and taken out by ``viscosity_param``.
    The chain is marched with a step of ``step_param`` and recorded
    every ``block_param``; statistics are accumulated after
    ``burn_in_param`` every ``sample_param`` steps, over the shells
    from ``inertial_low_param`` to ``inertial_high_param``.  With
    ``conservative`` set the viscosity and the forcing are dropped and
    the nonlinear term runs alone."""

    kind: Literal["shell-turbulence"] = "shell-turbulence"
    shells_param: str
    ratio_param: str
    base_wavenumber_param: str
    viscosity_param: str
    coupling_param: str
    force_real_param: str
    force_imaginary_param: str
    forced_shell_param: str
    inertial_low_param: str
    inertial_high_param: str
    step_param: str
    block_param: str
    burn_in_param: str
    sample_param: str
    conservative: bool = False


class PonziRule(_Frozen):
    """Artzrouni's Ponzi-scheme model (Mathematical Social Sciences 58
    (2009); engine E4, no network).  A fund opens with
    ``deposit_param`` of promised capital and ``start_param`` of real
    money, takes in new deposits at ``inflow_param`` growing at
    ``investment_param``, promises ``promised_param`` on the capital it
    has promised, pays out ``withdrawal_param`` of that capital a unit
    of time, and earns ``nominal_param`` on what it actually holds.  At
    ``switch_time_param`` the flow of new deposits changes to
    ``new_inflow_param`` growing at ``new_investment_param``, which is
    how the source follows a scheme whose intake stalls.  Integrated
    with a step of ``step_param`` and recorded every ``block_param``.
    With ``no_switch`` set the first flow runs to the end of the run."""

    kind: Literal["ponzi"] = "ponzi"
    deposit_param: str
    start_param: str
    inflow_param: str
    investment_param: str
    withdrawal_param: str
    promised_param: str
    nominal_param: str
    switch_time_param: str
    new_inflow_param: str
    new_investment_param: str
    step_param: str
    block_param: str
    no_switch: bool = False


class SeismicityRule(_Frozen):
    """Dieterich's rate-and-state law for the rate of earthquake
    production (Journal of Geophysical Research 99 (1994); engine E4,
    no network).  One state variable carries the distribution of
    nucleation sources over a volume stressed at ``stressing_rate``
    against a reference ``reference_rate`` at which the volume
    produces ``background_param`` earthquakes a year.  The friction
    parameter ``friction_param`` and the effective normal stress
    ``normal_stress_param`` set the combination A sigma on which
    everything turns.  A mainshock applies a step of
    ``shear_step_param`` in shear stress and ``normal_step_param`` in
    normal stress at ``step_time_param``, the normal step acting
    through ``alpha_param``.  The spatial pattern around a crack of
    radius ``crack_radius_param`` with a stress drop of
    ``mainshock_drop_param`` is reported over ``samples_param``
    distances out to ``outer_distance_param`` crack radii, and the
    rate from the ring between ``region_inner_param`` and
    ``region_outer_param`` is followed through the run.  Integrated
    with a step of ``step_param``, the recorded interval starting at
    ``first_block_param`` and growing by ``growth_param`` a row.  With
    ``held_fixed`` set the stressing stops at the step, which is the
    pure Omori case; with ``logarithmic`` set the stress afterwards
    rises as ``log_amplitude_param`` times the logarithm of
    ``log_scale_param`` times the time."""

    kind: Literal["seismicity"] = "seismicity"
    friction_param: str
    normal_stress_param: str
    shear_stress_param: str
    stressing_rate_param: str
    reference_rate_param: str
    background_param: str
    shear_step_param: str
    normal_step_param: str
    alpha_param: str
    step_time_param: str
    mainshock_drop_param: str
    crack_radius_param: str
    outer_distance_param: str
    samples_param: str
    region_inner_param: str
    region_outer_param: str
    log_amplitude_param: str
    log_scale_param: str
    step_param: str
    first_block_param: str
    growth_param: str
    held_fixed: bool = False
    logarithmic: bool = False


class NeuralCellularAutomatonRule(_Frozen):
    """A neural cellular automaton trained to grow a pattern from one
    cell (Mordvintsev and others, Distill 2020; engine E4, no network).
    Each cell of a ``size_param`` square grid carries
    ``channels_param`` numbers; the update rule is a dense layer to
    ``hidden_param`` with a ReLU and a second layer back, trained for
    ``iterations_param`` steps of Adam at ``learning_rate_param`` on
    batches of ``batch_param`` grids drawn from a pool of
    ``pool_param``, each run for between ``min_steps_param`` and
    ``max_steps_param`` steps before the loss against a disc of
    ``radius_param`` is taken.  Updates are dropped with probability
    ``dropout_param`` and a cell counts as mature above
    ``threshold_param``.  The perception kernels are turned by
    ``angle_param``.  With ``synchronous`` set every cell updates at
    every step; with ``no_alive_masking`` set dead cells are left to
    carry state; with ``damaged`` set the pattern is cut in half at
    ``damage_step_param`` to see whether it comes back."""

    kind: Literal["neural-cellular-automaton"] = "neural-cellular-automaton"
    size_param: str
    channels_param: str
    hidden_param: str
    radius_param: str
    threshold_param: str
    dropout_param: str
    angle_param: str
    iterations_param: str
    learning_rate_param: str
    batch_param: str
    pool_param: str
    min_steps_param: str
    max_steps_param: str
    damage_step_param: str
    synchronous: bool = False
    no_alive_masking: bool = False
    damaged: bool = False


class RecurrentMobilityRule(_Frozen):
    """Balcan and Vespignani's metapopulation with recurrent commuting
    (Nature Physics 7 (2011); engine E4, on a static network of
    subpopulations or on one the engine draws itself).  Each node
    holds ``people_param`` times its degree over the mean degree
    individuals, who commute to a neighbour at the per capita rate
    ``commuting_param`` shared out by Eq. 10 and come home at
    ``return_param``.  An SIR epidemic of reproductive number
    ``reproduction_param`` and recovery rate ``recovery_param`` runs
    wherever people are standing, seeded with ``seeds_param``
    infectious people in one subpopulation, and a subpopulation counts
    as invaded once ``invaded_param`` of its residents have been
    infected.  When no network is given the engine draws one with
    ``nodes_param`` nodes, Poisson with mean ``degree_param`` or, with
    ``heavy_tailed`` set, a power law of exponent
    ``exponent_param``.  Integrated with a step of ``step_param`` and
    recorded every ``block_param``.  With ``no_commuting`` set nobody
    leaves home."""

    kind: Literal["recurrent-mobility"] = "recurrent-mobility"
    people_param: str
    commuting_param: str
    return_param: str
    reproduction_param: str
    recovery_param: str
    seeds_param: str
    invaded_param: str
    nodes_param: str
    degree_param: str
    exponent_param: str
    step_param: str
    block_param: str
    heavy_tailed: bool = False
    no_commuting: bool = False


class CorePeripheryRule(_Frozen):
    """Krugman's core-periphery model of economic geography (Journal
    of Political Economy 99 (1991); engine E4, two regions, no
    network).  A share ``manufacturing_param`` of spending goes on
    manufactures whose varieties substitute with elasticity
    ``elasticity_param``, and a fraction ``transport_param`` of
    anything shipped between the regions arrives.  Workers move
    towards the higher real wage at the speed ``speed_param``,
    starting from a share ``start_param`` in the first region, and
    the short-run wages are solved at every step by
    ``rounds_param`` damped iterations at ``damping_param``.
    Integrated with a step of ``step_param`` and recorded every
    ``block_param``; the share is held inside ``floor_param`` of
    either end.  With ``nominal_wages`` set the workers chase the
    money wage instead of the real one, which drops the price-index
    effect."""

    kind: Literal["core-periphery"] = "core-periphery"
    manufacturing_param: str
    elasticity_param: str
    transport_param: str
    speed_param: str
    start_param: str
    rounds_param: str
    damping_param: str
    floor_param: str
    step_param: str
    block_param: str
    nominal_wages: bool = False


class CreditCyclesRule(_Frozen):
    """The credit cycle of Kiyotaki and Moore (Journal of Political
    Economy 105 (1997); engine E4, two sectors and a fixed stock of
    land, no network).  Farmers who can only borrow against their
    collateral and gatherers who can borrow freely divide a stock of
    land ``stock_param`` times the farmers' steady-state holding.
    Gross interest is ``interest_param``, a share ``durability_param``
    of the trees survives a period, a share ``investing_param`` of the
    farmers can invest in any one period, their tradable crop per unit
    of land is ``productivity_param`` and their nontradable one
    ``nontradable_param``, new trees cost ``trees_param`` a unit and
    the residual supply of land to the farmers has elasticity
    ``elasticity_param`` at the steady state.  The run is an
    unanticipated productivity shock ``shock_param`` in the first
    period, whose equilibrium land price is found by shooting
    ``horizon_param`` periods ahead with ``rounds_param`` rounds of
    bisection.  With ``basic_model`` set there are no trees and every
    farmer invests, which is the source's Section II; with
    ``pegged_price`` set as well the next period's land price is held
    at its steady-state value, leaving only the static multiplier."""

    kind: Literal["credit-cycles"] = "credit-cycles"
    interest_param: str
    durability_param: str
    investing_param: str
    productivity_param: str
    trees_param: str
    elasticity_param: str
    nontradable_param: str
    stock_param: str
    shock_param: str
    horizon_param: str
    rounds_param: str
    basic_model: bool = False
    pegged_price: bool = False


class TrafficGktRule(_Frozen):
    """The gas-kinetic-based non-local traffic model of Treiber,
    Hennecke and Helbing (Physical Review E 59 (1999); engine E4, one
    lane of freeway closed into a ring, no network).  Drivers
    accelerate towards ``desired_param`` with the relaxation time
    ``relaxation_param`` and brake in response to the traffic a safe
    distance and ``headway_param`` of time ahead, at the interaction
    point set by ``anticipation_param`` and the maximum density
    ``jam_density_param``.  The velocity variance is the fraction of
    the squared velocity given by ``free_variance_param``,
    ``extra_variance_param``, ``variance_centre_param`` and
    ``variance_width_param``.  A road of ``road_param`` is divided into
    ``cells_param`` cells and stepped by ``step_param``, recorded every
    ``block_param``, starting from homogeneous traffic of
    ``density_param`` with a dipole perturbation of amplitude
    ``amplitude_param``, whose two peaks have the widths
    ``rise_param`` and ``fall_param`` and are ``offset_param`` apart.
    With ``local_braking`` set the braking term is read where the
    driver is rather than ahead; with ``constant_variance`` set the
    variance prefactor does not vary with density."""

    kind: Literal["traffic-gkt"] = "traffic-gkt"
    desired_param: str
    jam_density_param: str
    relaxation_param: str
    headway_param: str
    anticipation_param: str
    free_variance_param: str
    extra_variance_param: str
    variance_centre_param: str
    variance_width_param: str
    road_param: str
    cells_param: str
    density_param: str
    amplitude_param: str
    rise_param: str
    fall_param: str
    offset_param: str
    step_param: str
    block_param: str
    local_braking: bool = False
    constant_variance: bool = False


class OtcRule(_Frozen):
    """The over-the-counter search market of Duffie, Garleanu and
    Pedersen (Econometrica 73 (2005); engine E4, a continuum of
    investors in four types, no network).  A supply ``supply_param`` of
    an asset paying one unit of dividend is held by investors who
    discount at ``rate_param`` and who, when of the low intrinsic type,
    pay the holding cost ``cost_param``; intrinsic types turn over at
    ``up_param`` and ``down_param``.  Investors with gains from trade
    find each other at ``investors_param`` and find a marketmaker at
    ``dealers_param``, and bargain with the seller holding
    ``seller_param`` of the power against another investor and the
    marketmaker ``dealer_param`` of it.  The masses are integrated with
    a step of ``step_param``, recorded every ``block_param``, from a
    start in which a share ``start_param`` of the low-type investors
    holds the asset.  With ``monopolistic`` set the marketmaker has all
    of the bargaining power; with ``no_marketmakers`` set there are
    none."""

    kind: Literal["otc-search"] = "otc-search"
    supply_param: str
    rate_param: str
    cost_param: str
    investors_param: str
    dealers_param: str
    up_param: str
    down_param: str
    seller_param: str
    dealer_param: str
    start_param: str
    step_param: str
    block_param: str
    monopolistic: bool = False
    no_marketmakers: bool = False


class HedgingFeedbackRule(_Frozen):
    """The dynamic-hedging feedback of Frey and Stremme (Mathematical
    Finance 7 (1997); engine E4, a continuum of traders, no network).
    A share ``weight_param`` of the market replicates option payoffs
    with Black-Scholes strategies over a book of contracts whose
    strikes are spread about ``centre_param`` with log-standard-
    deviation ``spread_param`` and whose maturities run out to
    ``maturity_param``, holding a further share ``static_param``
    outright; the rest of the market absorbs their trades, and the
    underlying economy's volatility is ``reference_param``.  Starting
    from ``start_param``, the engine runs one path of the resulting
    feedback diffusion, hedging a call struck at ``strike_param`` with
    a step of ``step_param`` and recording every ``block_param``.
    With ``reference_input`` set the hedge is computed at the
    reference volatility rather than at the super-volatility of
    Definition 4.3; with ``no_program_traders`` set nobody hedges and
    the feedback is gone."""

    kind: Literal["hedging-feedback"] = "hedging-feedback"
    reference_param: str
    weight_param: str
    centre_param: str
    spread_param: str
    maturity_param: str
    static_param: str
    strike_param: str
    start_param: str
    step_param: str
    block_param: str
    reference_input: bool = False
    no_program_traders: bool = False


class LatentBookRule(_Frozen):
    """The locally linear latent order book of Donier, Bonart,
    Mastromatteo and Bouchaud (Quantitative Finance 15 (2015); engine
    E4, a density on the price axis, no network).  Latent orders
    diffuse at ``diffusion_param`` and are cancelled at
    ``cancellation_param``, and the stationary book transacts
    ``current_param`` of volume per unit time, which fixes its slope.
    A meta-order trades at ``intensity_param`` times that current for
    ``duration_param``, and the bid and ask are quoted for a volume
    ``probe_param``.  The book is integrated on ``cells_param`` cells
    out to ``span_param`` either side of the price, with a step of
    ``step_param``, recorded every ``block_param``.  With ``reversal``
    set the meta-order turns round at the end of its duration instead
    of stopping; with ``front_loaded`` set the same volume is traded
    on a rate that starts at twice the average and ramps to
    nothing."""

    kind: Literal["latent-book"] = "latent-book"
    diffusion_param: str
    current_param: str
    cancellation_param: str
    intensity_param: str
    duration_param: str
    probe_param: str
    span_param: str
    cells_param: str
    step_param: str
    block_param: str
    reversal: bool = False
    front_loaded: bool = False


class HerdingClusterRule(_Frozen):
    """Agents that join information clusters by random links and trade as a
    whole cluster, after which the cluster breaks up (engine E1; no given
    network).  ``agents_param`` N agents; at every iteration a random agent
    places an order with probability ``activation_param`` (a), taking its
    cluster along, or otherwise links to another random agent; the price
    moves by exp(order / ``liquidity_param``).
    """

    kind: Literal["herding-clusters"] = "herding-clusters"
    agents_param: str
    activation_param: str
    liquidity_param: str

# ---------------------------------------------------------------- batch B11 rules
class RadiationRule(_Frozen):
    """The radiation model of mobility of Simini, Gonzalez, Maritan and
    Barabasi (Nature 484 (2012) 96-100; engine E10, no input network).
    ``locations_param`` locations are scattered on a unit square with
    log-normal populations of median ``population_param`` and log spread
    ``spread_param``.  A fraction ``commuting_param`` of every location's
    residents look for a job: each location offers one job per
    ``job_density_param`` residents, each job carries a benefit drawn from
    p(z), and the commuter takes the nearest job that beats the best offer
    at home.  With ``exponential_benefits`` p(z) is exponential rather than
    uniform; with ``uniform_density`` every location has the same
    population and they sit on a square lattice."""

    kind: Literal["radiation"] = "radiation"
    locations_param: str
    population_param: str
    spread_param: str
    commuting_param: str
    job_density_param: str
    exponential_benefits: bool = False
    uniform_density: bool = False


class CliquePercolationRule(_Frozen):
    """k-clique communities of Palla, Derenyi, Farkas and Vicsek (Nature
    435 (2005) 814-818; engine E10, the network is built by the engine).
    A weighted network of ``nodes_param`` nodes is planted with
    ``communities_param`` overlapping groups whose sizes follow a power law
    of cumulative exponent ``size_exponent_param`` between ``k_param`` + 1 and
    ``largest_param``; members of a group are linked with probability
    ``inside_param`` and strong weights, and ``background_param`` random links
    per node with weak weights are added.  Each step keeps a larger share of
    the strongest links (``steps_param`` steps from none to all) and finds the
    k-clique communities; the run stops, as the source does, once the largest
    community is twice the second.  With ``randomised`` the links are first
    rewired at random keeping every degree, the source's control."""

    kind: Literal["clique-percolation"] = "clique-percolation"
    nodes_param: str
    communities_param: str
    size_exponent_param: str
    largest_param: str
    inside_param: str
    background_param: str
    k_param: str
    steps_param: str
    randomised: bool = False


class JigsawRule(_Frozen):
    """Jigsaw percolation of Brummitt, Chatterjee, Dey and Sivakoff (Ann.
    Appl. Probab. 25 (2015) 2013-2038; engine E10, both graphs built by
    the engine).  ``people_param`` people each hold one piece of a puzzle.
    The people graph is Erdos-Renyi with link probability ``link_param``
    (or, with ``power_law_people``, a configuration model with degrees
    k >= ``min_degree_param`` and P(k) ~ k^-``exponent_param``).  The
    puzzle graph is the ring (``puzzle`` "ring"), a grid ("grid", square when
    the number of pieces is a perfect square, else the most nearly square
    rectangle) or a star ("star").  Each step merges every pair of clusters that are
    both people-adjacent and puzzle-adjacent."""

    kind: Literal["jigsaw"] = "jigsaw"
    people_param: str
    link_param: str
    exponent_param: str
    min_degree_param: str
    puzzle: Literal["ring", "grid", "star"] = "ring"
    power_law_people: bool = False


class ObservabilityRule(_Frozen):
    """Network observability transition of Yang, Wang and Motter (Phys.
    Rev. Lett. 109 (2012) 258701; engine E10, the network is built by the
    engine).  A configuration-model network of ``nodes_param`` nodes is
    drawn with a Gamma-shaped degree distribution of mean ``mean_degree_param``
    and variance ``variance_param`` (or Poisson with ``poisson_degrees``).
    Each node hosts a measurement unit with chance phi, raised from 0 to
    ``max_fraction_param`` over ``steps_param`` steps (placements are nested);
    a unit observes its node and every neighbour, and the run tracks the
    largest connected set of observable nodes."""

    kind: Literal["observability"] = "observability"
    nodes_param: str
    mean_degree_param: str
    variance_param: str
    max_fraction_param: str
    steps_param: str
    poisson_degrees: bool = False


class ShortestPathPercolationRule(_Frozen):
    """Shortest-path percolation of Kim and Radicchi (Phys. Rev. Lett. 133
    (2024) 047402; engine E10, the graph is built by the engine).  An
    Erdos-Renyi graph of ``nodes_param`` nodes with exactly
    ``mean_degree_param`` N / 2 edges is drawn.  Agent after agent demands a
    random origin-destination pair; if a shortest path joins them and is no
    longer than the budget ``budget_param`` (C; any value of N or more is
    infinite), one such path chosen at random is removed edge by edge.  One
    step is one supplied demand; the run stops when the fraction of removed
    edges reaches ``max_removed_param`` or when ``patience_param`` N^2
    demands in a row go unsupplied."""

    kind: Literal["shortest-path-percolation"] = "shortest-path-percolation"
    nodes_param: str
    mean_degree_param: str
    budget_param: str
    max_removed_param: str
    patience_param: str


class ColorAvoidingRule(_Frozen):
    """Colour-avoiding percolation of Krause, Danziger and Zlatic
    (arXiv:1503.04058, the preprint of Phys. Rev. X 6 (2016) 041022;
    engine E10, the graph is built by the engine).  Each of
    ``nodes_param`` nodes gets one of ``colors_param`` colours uniformly at
    random.  Random links are added in a fixed random order so that the mean
    degree rises from ``min_degree_param`` to ``max_degree_param`` over
    ``steps_param`` steps (an Erdos-Renyi graph at every step); at each step
    the largest colour-avoiding connected component is found, and
    ``pairs_param`` random pairs are tested for colour-avoiding
    connectivity."""

    kind: Literal["color-avoiding"] = "color-avoiding"
    nodes_param: str
    colors_param: str
    min_degree_param: str
    max_degree_param: str
    steps_param: str
    pairs_param: str


class SelfHealingRule(_Frozen):
    """Self-healing distribution networks of Quattrociocchi, Caldarelli and
    Scala (PLoS ONE 9 (2014) e87986; engine E10, the network is built by the
    engine).  A square grid of ``side_param`` x ``side_param`` nodes (or a
    small world rewired from it with probability ``rewiring_param``, or a
    Barabasi-Albert graph of as many nodes with ``attach_param`` links per
    new node) carries a uniformly random spanning tree (Wilson's algorithm)
    of active links from a source.  A fraction ``redundancy_param`` of the
    other links are dormant backups.  At each step the number k of failed
    tree links grows on a log scale from ``min_failures_param`` to
    ``max_failures_param`` over ``steps_param`` steps; for each of
    ``trials_param`` random sets of k failures the distributed healing
    protocol wakes dormant links until no unserved node touches a served one
    through a dormant link, and the fraction of served nodes is recorded."""

    kind: Literal["self-healing"] = "self-healing"
    side_param: str
    redundancy_param: str
    rewiring_param: str
    attach_param: str
    min_failures_param: str
    max_failures_param: str
    steps_param: str
    trials_param: str
    topology: Literal["grid", "small_world", "scale_free"] = "grid"


class EntanglementPercolationRule(_Frozen):
    """Entanglement percolation of Acin, Cirac and Lewenstein (Nature
    Physics 3 (2007) 256, preprint quant-ph/0612167; engine E10, the lattice
    is built by the engine).  A honeycomb lattice of ``side_param`` x
    ``side_param`` nodes (brick-wall layout) has every bond made of two
    copies of a two-qubit pure state with largest Schmidt coefficient
    lambda_1.  lambda_1 runs from ``min_schmidt_param`` to
    ``max_schmidt_param`` over ``steps_param`` steps; at each, for
    ``trials_param`` lattices, classical entanglement percolation (each
    bond a singlet with chance 2 (1 - lambda_1^2)) and the swapping
    strategy (one sublattice swaps entanglement, leaving a triangular
    lattice whose bonds are singlets with chance 2 (1 - lambda_1)) are
    played out, and crossing and distant-pair connection are recorded."""

    kind: Literal["entanglement-percolation"] = "entanglement-percolation"
    side_param: str
    min_schmidt_param: str
    max_schmidt_param: str
    steps_param: str
    trials_param: str


class RandomAdsorptionRule(_Frozen):
    """Random sequential adsorption reviewed by Evans (Rev. Mod. Phys. 65
    (1993) 1281; engine E10, the lattice is built by the engine).  A ring of
    ``sites_param`` sites, or a periodic square lattice of about as many,
    receives adsorption attempts at rate 1 per site (per nearest-neighbour
    pair for dimers).  A monomer lands on an empty site only if no occupied
    site lies within ``exclusion_param`` lattice spacings; a dimer needs both
    of its sites empty.  Coverage is recorded at ``steps_param`` evenly
    spaced times up to ``max_time_param``, and the jammed coverage when no
    attempt can succeed any more."""

    kind: Literal["random-sequential-adsorption"] = "random-sequential-adsorption"
    sites_param: str
    exclusion_param: str
    max_time_param: str
    steps_param: str
    lattice: Literal["chain", "square"] = "chain"
    particle: Literal["monomer", "dimer"] = "monomer"


class LiquidDemocracyRule(_Frozen):
    """Liquid democracy of Kahng, Mackenzie and Procaccia (J. Artif. Intell.
    Res. 70 (2021) 1223; engine E10, the network is built by the engine).
    Voters with competences drawn uniformly from [``low_param``,
    ``high_param``] each know ``degree_param`` random others (a star around
    one voter of competence 4/5 in the star variant); voter i approves j if
    she knows j and p_j >= p_i + ``alpha_param``.  At each step the number
    of voters grows on a log scale from ``min_voters_param`` to
    ``max_voters_param`` over ``steps_param`` steps; for ``trials_param``
    networks each, direct voting, transitive delegation to a random approved
    neighbour (a local mechanism) and GreedyCap with cap ``cap_param`` are
    compared by their chance of a correct weighted-majority decision."""

    kind: Literal["liquid-democracy"] = "liquid-democracy"
    low_param: str
    high_param: str
    degree_param: str
    alpha_param: str
    cap_param: str
    min_voters_param: str
    max_voters_param: str
    steps_param: str
    trials_param: str
    network: Literal["random", "star"] = "random"


class DistributedMstRule(_Frozen):
    """The distributed minimum spanning tree algorithm of Gallager, Humblet
    and Spira (ACM TOPLAS 5 (1983) 66; engine E10, the network is built by
    the engine).  A connected random graph of ``nodes_param`` nodes and mean
    degree ``mean_degree_param`` with distinct uniform edge weights runs the
    message-passing algorithm of the source's appendix asynchronously: each
    message takes a random delay of at most ``max_delay_param`` time units,
    and messages on a link arrive in order.  All nodes wake at time 0, or
    only one does (``single_start``).  A step advances one time unit; the
    run ends when the core nodes halt."""

    kind: Literal["distributed-mst"] = "distributed-mst"
    nodes_param: str
    mean_degree_param: str
    max_delay_param: str
    single_start: bool = False


class CoulombStressRule(_Frozen):
    """Coulomb stress transfer between faults reviewed by Stein (Nature 402
    (1999) 605; engine E7, the fault population is built by the engine).
    ``faults_param`` vertical strike-slip faults of length ``length_param``
    km, placed at random in a square (or end to end along a line in the
    chain layout), are loaded in shear at ``stressing_rate_param`` bar/yr
    and fail when their Coulomb stress reaches ``stress_drop_param`` bar,
    dropping by that amount.  Slip on a fault changes the Coulomb stress
    Delta sigma_f = Delta tau + mu' Delta sigma_n (Eq. 1, friction
    ``friction_param``) on every other fault by ``coupling_param`` times the
    plane-strain elastic field of its slip; failures this pushes over the
    threshold slip in the same step.  Each fault also hosts small shocks at
    background rate ``background_param`` per year, modulated by Dieterich's
    rate-and-state response with A sigma_n = ``a_sigma_param`` bar (Eq. 2).
    A step is ``dt_param`` years and the run lasts ``duration_param`` years.
    With ``mainshock`` set, fault 0 starts at its failure stress and every
    other fault well below it."""

    kind: Literal["coulomb-stress"] = "coulomb-stress"
    faults_param: str
    length_param: str
    stressing_rate_param: str
    stress_drop_param: str
    friction_param: str
    coupling_param: str
    background_param: str
    a_sigma_param: str
    dt_param: str
    duration_param: str
    layout: Literal["random", "chain"] = "random"
    mainshock: bool = False


class ElastoplasticRule(_Frozen):
    """Elastoplastic flow with the plastic-event propagator of Picard, Ajdari,
    Lequeux and Bocquet (Eur. Phys. J. E 15 (2004) 371; engine E7, the lattice is
    built by the engine).  A periodic ``size_param`` x ``size_param`` lattice of
    elastic sites with shear modulus ``shear_modulus_param`` is sheared at
    ``shear_rate_param``, each step of ``dt_param`` adding mu gamma_dot dt to every
    local shear stress.  A site whose stress reaches its yield threshold (drawn
    uniformly within ``disorder_param`` of ``yield_stress_param``, relative, and
    redrawn after each event) takes a plastic shear strain ``plastic_strain_param``,
    which changes the stress everywhere by 2 mu eps0 G (Eq. 15) with the quadrupolar
    propagator G (Eq. 16-17); sites pushed over yield in the next round of the same
    step.  The run lasts ``duration_param``.  With ``redistribution`` set to
    uniform, the same local drop and total release are spread evenly over all other
    sites instead (a mean-field comparison)."""

    kind: Literal["elastoplastic"] = "elastoplastic"
    size_param: str
    shear_modulus_param: str
    yield_stress_param: str
    disorder_param: str
    plastic_strain_param: str
    shear_rate_param: str
    dt_param: str
    duration_param: str
    redistribution: Literal["quadrupolar", "uniform"] = "quadrupolar"


class CollidingCascadesRule(_Frozen):
    """Colliding cascades in a ternary hierarchy, after Gabrielov, Keilis-Borok,
    Zaliapin and Newman (Phys. Rev. E 62 (2000) 237; engine E7, the tree is built by
    the engine), in the dimensionless form of Sec. II F.  A ternary tree of
    ``depth_param`` levels is loaded at the top; load flows down at rate
    gamma sigma/(1 - sigma) from a whole element (``gamma_param``) and alpha sigma
    from a broken one (``alpha_param``), a share ``transfer_param`` (C) of an element's
    inflow coming from its parent and the rest from its siblings (Eq. 2.10).  A whole
    element fails when its load reaches q^-(broken children) s^-(broken siblings)
    (Eq. 2.7, ``q_param``, ``s_param``); bottom elements loaded within
    ``epsilon_param`` of the whole steady state crack after an exponential delay of mean
    ``crack_delay_param``.  A broken element heals after an exponential delay of mean
    ``heal_delay_param`` during which at least ``heal_children_param`` children are
    whole and its load is below its threshold (Eqs. 2.8-2.9).  Steps of ``dt_param``;
    the run lasts ``duration_param`` time units.  ``healing`` says whether the healing
    delay starts at failure (healing at its end once the conditions hold) or must be
    spent wholly with the conditions holding."""

    kind: Literal["colliding-cascades"] = "colliding-cascades"
    depth_param: str
    gamma_param: str
    alpha_param: str
    transfer_param: str
    q_param: str
    s_param: str
    epsilon_param: str
    crack_delay_param: str
    heal_delay_param: str
    heal_children_param: str
    dt_param: str
    duration_param: str
    healing: Literal["after_delay", "held_throughout"] = "after_delay"


class UrnTriggeringRule(_Frozen):
    """The urn model with triggering of Tria, Loreto, Servedio and Strogatz
    (Sci. Rep. 4 (2014) 5890; engine E6, no network).  An urn starts with
    ``initial_param`` distinct balls.  Each draw picks a ball, records it and
    returns it with ``rho_param`` extra copies; a ball drawn for the first
    time also brings ``nu_param`` + 1 brand-new balls into the urn.  With
    ``semantic`` set, the initial balls are split into groups of
    ``nu_param`` + 1 sharing a label, the new balls of each novelty share a
    brand-new label, and the next draw gives weight 1 to the balls of the
    last ball's label, to the ball that brought that label in and to the
    balls the last ball brought in, and weight ``eta_param`` to all others.
    ``draws_param`` draws are made, recorded at ``steps_param`` points
    spaced on a log scale."""

    kind: Literal["urn-triggering"] = "urn-triggering"
    rho_param: str
    nu_param: str
    eta_param: str
    initial_param: str
    draws_param: str
    steps_param: str
    semantic: bool = False


class WordOfMouthElectionRule(_Frozen):
    """The word-of-mouth election model of Fortunato and Castellano (Phys.
    Rev. Lett. 99 (2007) 138701; engine E6, no network).  A party list has
    ``candidates_param`` candidates, each the root of its own tree of voters.
    Every voter has k acquaintances with p(k) ~ k^-``alpha_param`` for k >=
    ``kmin_param``; a candidate's acquaintances are all undecided voters
    below it, a voter's are its persuader and k - 1 undecided voters below it
    (all k below it when ``parent_counts`` is off).  In each iteration every
    convinced voter tries each undecided acquaintance once, persuading with
    probability ``persuasion_param``; the list stops as soon as
    ``electorate_param`` voters (candidates included) are convinced.  One
    step simulates one list; ``lists_param`` lists are run."""

    kind: Literal["word-of-mouth-election"] = "word-of-mouth-election"
    alpha_param: str
    kmin_param: str
    persuasion_param: str
    candidates_param: str
    electorate_param: str
    lists_param: str
    parent_counts: bool = True


class SkillTransmissionRule(_Frozen):
    """Henrich's demographic model of cumulative cultural skill (Am.
    Antiquity 69 (2004) 197; engine E6, no network).  A pool of
    ``learners_param`` social learners each copies the most skilled member of
    the previous generation (with probability ``vertical_share_param`` of not
    doing so and copying a parent instead) and ends up with that model's
    skill minus ``alpha_param`` plus a random error of spread ``beta_param``:
    Gumbel (mode at the model's skill minus alpha) or, with
    ``noise`` "logistic", logistic (mean there).  Skills start at
    ``initial_param`` plus one such error; one step is one generation, run
    for ``generations_param`` generations."""

    kind: Literal["skill-transmission"] = "skill-transmission"
    alpha_param: str
    beta_param: str
    learners_param: str
    vertical_share_param: str
    initial_param: str
    generations_param: str
    noise: Literal["gumbel", "logistic"] = "gumbel"


class DiscussionThreadRule(_Frozen):
    """The growing tree model of discussion threads of Gomez, Kappen, Litvak
    and Kaltenbrunner (World Wide Web 16 (2013) 645; engine E6, no network).
    A thread starts with its root post; at each time t the new comment
    replies to an earlier node k with probability proportional to
    phi(k) = ``alpha_param`` d_k + b_k + ``tau_param``^(t - k + 1), where
    d_k is k's degree and b_k is ``beta_param`` for the root and 0
    otherwise.  ``form`` picks the full model or one of the reduced models
    of Table 1 (alpha = 0, tau = 1 or beta = 0).  Each thread grows to
    ``size_param`` nodes; one step is one thread, ``threads_param`` in all."""

    kind: Literal["discussion-thread"] = "discussion-thread"
    alpha_param: str
    beta_param: str
    tau_param: str
    size_param: str
    threads_param: str
    form: Literal["full", "no_alpha", "no_tau", "no_bias"] = "full"


class RecursiveIncentiveRule(_Frozen):
    """The recursive incentive mechanism of the MIT team in the DARPA Network
    Challenge (Pickard et al., Science 334 (2011) 509; engine E6, no
    network).  ``roots_param`` people hear of the task directly; each
    recruited person recruits K others, K = 0 with probability 1 - q and
    otherwise drawn with P(K >= k) = k^-``exponent_param`` (k <= 10^4), q set
    so that the mean is ``branching_param``.  One step is one generation of
    recruitment; the forest stops growing when no one recruits or after
    ``max_recruits_param`` people.  Then each of ``tasks_param`` balloons is
    found by a uniformly random recruit, and every person on the chain from
    the root to the finder, at position k of r, is paid v / 2^(r - k + 1)
    with v = ``reward_param`` (Eqs. 1-2)."""

    kind: Literal["recursive-incentive"] = "recursive-incentive"
    roots_param: str
    branching_param: str
    exponent_param: str
    max_recruits_param: str
    tasks_param: str
    reward_param: str


class MemeMutationRule(_Frozen):
    """The Yule process of meme variants of Adamic, Lento, Adar and Ng
    (WSDM 2016; engine E6, no network).  A meme starts as one instance of
    one variant.  Each new copy is made from an existing instance picked with
    probability proportional to its variant's fitness; with probability
    ``mutation_param`` the copy is a brand-new variant, otherwise the same
    variant.  Fitness is 1 for every variant, or drawn for each new variant
    from a normal law of mean 1 and spread ``fitness_spread_param`` (cut at
    0.01 and 1 + 6 spread).  ``copies_param`` copies are made, recorded at
    ``steps_param`` points spaced on a log scale."""

    kind: Literal["meme-mutation"] = "meme-mutation"
    mutation_param: str
    fitness_spread_param: str
    copies_param: str
    steps_param: str


class FitnessWaveRule(_Frozen):
    """Beneficial mutation-selection balance of Desai and Fisher (Genetics
    176 (2007) 1759; engine E6, no network), run as a Wright-Fisher
    population of ``population_param`` asexual individuals.  An individual
    with k beneficial mutations has fitness k s, s = ``selection_param``;
    each generation parents are drawn in proportion to 1 + s (k - mean k) and
    each offspring gains one more mutation with probability
    ``mutation_param``.  One step is ``chunk_param`` generations;
    ``generations_param`` generations are run."""

    kind: Literal["fitness-wave"] = "fitness-wave"
    population_param: str
    mutation_param: str
    selection_param: str
    generations_param: str
    chunk_param: str


class GraphMfgRule(_Frozen):
    """A mean field game on a graph with congestion (Guéant, Appl. Math. Optim.
    72 (2015) 291-303; engine E13).  A continuum of players moves between
    nodes by choosing jump rates to out-neighbours, paying (1 + kappa m_i)/2
    times the sum of squared rates at node i (``kappa_param``), earning
    -c m_i per unit time (``aversion_param``) and, at the horizon
    ``horizon_param``, ``prize_param`` at node ``target_param`` minus c_T
    m_i (``terminal_aversion_param``).  Everyone starts at node
    ``start_param`` (or spread evenly when ``start_spread`` is set).  The
    forward-backward G-MFG equations are solved on ``time_steps_param`` time
    steps (or more, for stability) by at most ``iterations_param`` rounds of
    damped fixed-point iteration (new distribution weighted ``damping_param``,
    or 1/(k + 1) when that is 0) starting from ``initial_guess``, stopping
    when the distribution changes by less than ``tolerance_param``."""

    kind: Literal["graph-mfg"] = "graph-mfg"
    horizon_param: str
    kappa_param: str
    aversion_param: str
    terminal_aversion_param: str
    prize_param: str
    start_param: str
    target_param: str
    time_steps_param: str
    iterations_param: str
    tolerance_param: str
    damping_param: str
    start_spread: bool = False
    initial_guess: Literal["stay", "at_target"] = "stay"


class VertexModelRule(_Frozen):
    """The vertex model of an epithelium of Farhadifar, Röper, Aigouy, Eaton
    and Jülicher (Curr. Biol. 17 (2007) 2095-2104; engine E13).  Cells are
    polygons in a periodic box whose vertices sit at a local minimum of
    area elasticity (K = 1, preferred area A0 = 1), line tension
    ``tension_param`` on every bond and perimeter contractility
    ``contractility_param``.  The run starts from a ``start_side_param`` by
    ``start_side_param`` honeycomb and makes ``divisions_param`` divisions:
    a random cell's preferred area is doubled in ``growth_steps_param``
    relaxed steps and the cell is cut through its centre along a random
    direction.  Bonds shorter than ``t1_length_param`` undergo T1 processes
    and triangles smaller than ``t2_area_param`` are removed (T2); each
    relaxation stops when the relative energy change falls below
    ``tolerance_param``."""

    kind: Literal["vertex-model"] = "vertex-model"
    tension_param: str
    contractility_param: str
    start_side_param: str
    divisions_param: str
    growth_steps_param: str
    t1_length_param: str
    t2_area_param: str
    tolerance_param: str


class PushRelabelRule(_Frozen):
    """The push-relabel maximum-flow algorithm of Goldberg and Tarjan (J. ACM
    35 (1988) 921-940; engine E8).  Edge weights are capacities (on an
    unweighted graph, whole numbers drawn from 1..``max_capacity_param``, or
    all ones when that is 0, drawn with seed
    ``capacity_seed_param``); the flow goes from node ``source_param`` to node
    ``sink_param``.  ``selection`` is the first-in, first-out algorithm
    ("fifo", Section 4), the maximum-distance method ("highest") or the
    generic algorithm with random choices ("generic"); ``labels`` is the
    simple or the exact initial labeling; ``discharge`` stops a discharge at
    the first relabeling (Figure 4) or only when the vertex is inactive;
    ``min_cut_only`` is the minimum-cut variant (active only below label n);
    ``audit`` checks the labeling after every step."""

    kind: Literal["push-relabel"] = "push-relabel"
    source_param: str
    sink_param: str
    max_capacity_param: str
    capacity_seed_param: str
    selection: Literal["fifo", "highest", "generic"] = "fifo"
    labels: Literal["simple", "exact"] = "simple"
    discharge: Literal["until_relabel", "until_inactive"] = "until_relabel"
    min_cut_only: bool = False
    audit: bool = False


class GraphPebblingRule(_Frozen):
    """Graph pebbling (F. R. K. Chung, SIAM J. Discrete Math. 2 (1989)
    467-472; engine E8).  ``pebbles_param`` pebbles are laid on the nodes
    (``distribution`` "random", the target excluded unless ``allow_target``,
    or "farthest": all on a node farthest from the target, -1 pebbles
    meaning 2^n on the n-cube); a step removes ``cost_param`` pebbles from a
    node and puts one on a neighbour; the plan brings ``request_param``
    pebbles to node ``target_param`` (-1: the last node), found by the
    algorithm of Theorem 2 on an n-cube (``solver`` "chung") or by exact
    search (``solver`` "search", only towards the target when
    ``toward_only``)."""

    kind: Literal["graph-pebbling"] = "graph-pebbling"
    pebbles_param: str
    target_param: str
    request_param: str
    cost_param: str
    solver: Literal["chung", "search"] = "chung"
    distribution: Literal["random", "farthest"] = "random"
    allow_target: bool = False
    toward_only: bool = False


class NetworkBargainingRule(_Frozen):
    """Bargaining in stationary networks (M. Manea, Amer. Econ. Rev. 101
    (2011) 2042-2080; engine E11).  Links are drawn with probabilities p_ij
    (``probabilities`` "uniform": 1/e each, "weights": proportional to edge
    weights, "fixed": ``link_probability_param`` each), a random member of
    the pair proposes how to split a unit surplus, and agreeing players are
    replaced by clones; players discount by ``delta_param``.  The run
    iterates the equilibrium map (Eq. 2) to ``tolerance_param`` and computes
    the limit payoffs of Theorem 4 on small graphs."""

    kind: Literal["network-bargaining"] = "network-bargaining"
    delta_param: str
    tolerance_param: str
    link_probability_param: str
    probabilities: Literal["uniform", "weights", "fixed"] = "uniform"


class DoomLoopRule(_Frozen):
    """The sovereign-bank loop of bailouts of Acharya, Drechsler and Schnabl
    (J. Finance 69 (2014) 2689-2739, Sections I-II; engine E11, no
    substrate).  The government picks the tax rate and the insolvency ratio
    H to maximise welfare given the banks' debt overhang ``l1_param``, the
    outstanding debt ``n_d_param`` and the banks' share of it ``k_a_param``,
    production ``alpha_param`` K0^(1 - s) s0^s (K0 ``k0_param``) (``share_param``), service
    cost ``beta_param`` s0^m / m (``m_param``), investment payoff K1^gamma
    (``gamma_param``) times a shock uniform on [``r_low_param``,
    ``r_high_param``] and default loss ``default_loss_param``.  ``regime``
    is the uncertain case (Section II.E), certainty with solvency (II.C) or
    certainty with default allowed (II.D).  The run sweeps ``sweep`` over
    ``points_param`` values from ``sweep_from_param`` to ``sweep_to_param``."""

    kind: Literal["doom-loop"] = "doom-loop"
    alpha_param: str
    k0_param: str
    share_param: str
    gamma_param: str
    beta_param: str
    m_param: str
    default_loss_param: str
    k_a_param: str
    n_d_param: str
    l1_param: str
    r_low_param: str
    r_high_param: str
    sweep_from_param: str
    sweep_to_param: str
    points_param: str
    regime: Literal["uncertain", "certain_solvent", "certain_default"] = "uncertain"
    sweep: Literal["L1", "N_D", "none"] = "L1"


class RiskSharingRule(_Frozen):
    """Consumption risk-sharing with social collateral (A. Ambrus, M. Mobius
    and A. Szeidl, Amer. Econ. Rev. 104 (2014) 149-182, read as the working
    paper of November 2012; engine E8).  Each link carries a capacity, the
    edge weight or ``capacity_param`` over the mean degree; every period
    endowments are drawn (``shocks`` "uniform" on [-1, 1] or "binary" +-1) and
    the constrained-efficient transfers with equal weights and quadratic
    utility (|t_ij| <= c(i, j)) are computed, for ``periods_param`` periods."""

    kind: Literal["risk-sharing"] = "risk-sharing"
    capacity_param: str
    periods_param: str
    shocks: Literal["uniform", "binary"] = "uniform"


class CacheNetworkRule(_Frozen):
    """Networks of LRU caches and the a-NET approximation of Rosensweig,
    Kurose and Towsley (IEEE INFOCOM 2010; engine E11).  Every node caches
    up to ``cache_size_param`` of ``files_param`` files, requests arrive at
    every node with Zipf popularity (exponent ``zipf_param``), misses go
    along shortest paths to one of ``sources_param`` content sources
    (``placement`` random or the first nodes).  a-NET iterates Eqs. (3)-(6)
    to ``tolerance_param`` with the single-cache approximation ``sca``; the
    network is then simulated for ``requests_param`` requests after
    ``warmup_param``."""

    kind: Literal["cache-network"] = "cache-network"
    files_param: str
    cache_size_param: str
    zipf_param: str
    sources_param: str
    requests_param: str
    warmup_param: str
    tolerance_param: str
    placement: Literal["random", "first"] = "random"
    sca: Literal["characteristic_time", "exact"] = "characteristic_time"


class SampleSpaceReducingRule(_Frozen):
    """Noisy sample-space-reducing process (Corominas-Murtra, Hanel and Thurner,
    PNAS 112 (2015) 5348-5353; engine E9, no substrate).  States 1..N
    (``states_param``).  From state j > 1 the next state is, with probability
    ``mixing_param`` (lambda), drawn evenly from 1..j-1 (the SSR step phi) and
    otherwise evenly from 1..N (the unconstrained step phi_R); from state 1 the
    process restarts evenly on 1..N (Eq. 4).  ``restarts_param`` restarts are
    run, recorded at ``steps_param`` log-spaced points."""

    kind: Literal["sample-space-reducing"] = "sample-space-reducing"
    states_param: str
    mixing_param: str
    restarts_param: str
    steps_param: str


class ActivatedRandomWalkRule(_Frozen):
    """Activated random walk (Rolla and Sidoravicius, Invent. Math. 188 (2012)
    127-150; engine E9, on a ring or a segment of Z).  Particles are active (A)
    or sleeping (S).  Each active particle jumps at rate 1 to a neighbour
    (right with probability ``bias_param``) and falls asleep at rate
    ``sleep_param`` (lambda) when it is alone on its site; a sleeping particle
    is woken when another particle arrives on its site.  Initially each site
    holds a Poisson(``density_param``) number of active particles.  On a ring
    (``boundary`` "ring") the run ends at fixation or ``max_time``; on a segment
    (``boundary`` "open") particles that step off the ends are lost (the
    driven-dissipative setting of the paper's title)."""

    kind: Literal["activated-random-walk"] = "activated-random-walk"
    sleep_param: str
    density_param: str
    bias_param: str
    boundary: Literal["ring", "open"] = "ring"


class ContainerMobilityRule(_Frozen):
    """Container model of human mobility (Alessandretti, Aslak and Lehmann,
    Nature 587 (2020) 402-407; engine E9, no substrate).  Space is a nested grid
    of ``levels_param`` levels; each container splits into ``branching_param``
    x ``branching_param`` squares, so containers at level l have side
    branching^(l-1) cells.  Children's attractiveness is a power law of rank
    with exponent ``exponent_param``; the level-distance probabilities p(d, d_h)
    are drawn uniformly and normalised per row (Supplementary Note 3).  Each of
    ``displacements_param`` moves picks a level-distance from p(., d_h), then a
    container at that level other than the current one, then containers down to
    a location, by attractiveness (Methods, Generating traces)."""

    kind: Literal["container-mobility"] = "container-mobility"
    levels_param: str
    branching_param: str
    exponent_param: str
    displacements_param: str


class IntermittentSearchRule(_Frozen):
    """Intermittent search in one dimension with a static detection phase
    (Benichou, Loverdo, Moreau and Voituriez, Rev. Mod. Phys. 83 (2011) 81-129,
    Appendix A.1.a; engine E9, no substrate).  ``searchers_param`` independent
    searchers start uniformly on a ring of circumference 2 ``half_length_param``
    (b) with one target of radius ``radius_param`` (a), in the detection phase.
    Phase 1 lasts Exp(``tau1_param``); the searcher stays put and, within a of
    the target, finds it at rate ``rate_param`` (k).  Phase 2 lasts
    Exp(``tau2_param``); the searcher moves at ``speed_param`` (V) in a random
    direction and cannot detect."""

    kind: Literal["intermittent-search"] = "intermittent-search"
    tau1_param: str
    tau2_param: str
    radius_param: str
    half_length_param: str
    speed_param: str
    rate_param: str
    searchers_param: str


class FashionPreferenceRule(_Frozen):
    """Fashion cycles from copying preferences (Acerbi, Ghirlanda and Enquist,
    PLoS ONE 7 (2012) e32541, Model 1; engine E12, well mixed, no substrate).
    Individuals are of type 0, P (preference only), T (trait only) or PT.  Each
    unit of time every individual observes a random other; each feature on which
    they differ is copied independently with probability ``base_param`` (u), with
    ``preferred_param`` (w) when the observer has the preference and the model
    the trait (P observing T or PT, PT observing T), and with
    ``abandon_param`` (v) when a T observer meets a 0 model.  A population of
    ``population_param`` starts with preference frequency ``preference_param``
    (g(0)) and trait frequency ``trait_param`` (f(0)), the trait held by
    preferrers.  ``solver`` "agents" simulates individuals; "ode" integrates
    Eqs. 1-4."""

    kind: Literal["fashion-preference"] = "fashion-preference"
    base_param: str
    preferred_param: str
    abandon_param: str
    preference_param: str
    trait_param: str
    population_param: str
    solver: Literal["agents", "ode"] = "agents"


class NetworkExplorationRule(_Frozen):
    """Parallel problem solving on a network (Lazer and Friedman, Administrative
    Science Quarterly 52 (2007) 667-694; engine E12, on a static network).  Each
    node is an actor with a solution of ``bits_param`` (N) bits on an NK landscape
    with ``epistasis_param`` (K) partners per bit.  Each round, with probability
    ``velocity_param``, an actor looks at its contacts and copies the best one if
    it is better (each differing bit copied with probability 1 -
    ``error_param``, the result kept unless worse); otherwise it flips one random
    bit and keeps the change if it scores higher.  Scores are reported as the
    share of the global maximum raised to ``exponent_param`` (8 in the paper)."""

    kind: Literal["network-exploration"] = "network-exploration"
    bits_param: str
    epistasis_param: str
    velocity_param: str
    error_param: str
    exponent_param: str


class IssuePolarizationRule(_Frozen):
    """Issue interest and political polarization (Baldassarri and Bearman,
    American Sociological Review 72 (2007) 784-811; engine E12, no substrate).
    ``actors_param`` actors hold interests in [-100, 100] on ``issues_param``
    issues, initially normal with standard deviation ``spread_param``.  Each
    iteration pairs talk with probability eta [m_a^2 + m_b^2] (1 - lambda_ab) /
    100 (Eq. 3, eta = ``rate_param``, m the mean absolute interest, lambda the
    perceived distance), discuss their most salient shared issue (Eq. 4) and
    change by mu | |a| - |b| | / |a| (Eq. 5, mu = ``scale_param``) in the
    direction of Table 2 (reinforcement, conflict or compromise)."""

    kind: Literal["issue-polarization"] = "issue-polarization"
    actors_param: str
    issues_param: str
    spread_param: str
    rate_param: str
    scale_param: str


class GarbageCanRule(_Frozen):
    """The garbage can model of organizational choice (Cohen, March and Olsen,
    Administrative Science Quarterly 17 (1972) 1-25, Fortran version five; engine
    E12, no substrate).  Ten choices, twenty problems and ten decision makers over
    twenty periods.  ``load_param`` (0-2) sets each problem's energy requirement
    to 1.1, 2.2 or 3.3; ``access_param`` and ``decision_param`` (0-2) pick the
    unsegmented, hierarchical or specialized access and decision structures;
    ``energy_param`` (0-2) the energy distributions E0-E2;
    ``choice_order_param`` and ``problem_order_param`` (0, 1) the entry
    sequences; ``coefficient_param`` the solution coefficient."""

    kind: Literal["garbage-can"] = "garbage-can"
    load_param: str
    access_param: str
    decision_param: str
    energy_param: str
    choice_order_param: str
    problem_order_param: str
    coefficient_param: str


class TechnologyEvolutionRule(_Frozen):
    """The evolution of technology by combination (Arthur and Polak, SFI working
    paper 2004-12-042, published in Complexity 11(5) (2006) 23-31; engine E12, no
    substrate).  Each step combines up to ``components_param`` components, each
    drawn from the NAND primitive and technologies that meet a need exactly
    (probability ``primitive_param``), the constants (``constant_param``) or the
    other active technologies; each input of a later component becomes a new
    input with probability ``fresh_param``.  A circuit closer to a need of
    ``goals`` ("all": Table 1; "adders": the streamlined set; "adders_no_full":
    without the full adder) than the technologies kept for it, or as close and
    cheaper, is encapsulated as a new technology.  Needs with more than
    ``max_inputs`` inputs are left out."""

    kind: Literal["technology-evolution"] = "technology-evolution"
    components_param: str
    primitive_param: str
    constant_param: str
    fresh_param: str
    goals: Literal["all", "adders", "adders_no_full"] = "all"
    max_inputs: int = 16


class RunTumbleRule(_Frozen):
    """Interacting run-and-tumble particles in one dimension (Tailleur and Cates,
    Phys. Rev. Lett. 100 (2008) 218103, Eq. 10 and Fig. 1; engine E12, no
    substrate).  ``particles_param`` particles on a periodic line of
    ``length_param`` follow dx = (v v'/alpha) dt + (2 v^2/alpha)^(1/2) dW with
    v = ``speed_param`` exp[-lambda phi arctan(rho~/phi)] (lambda =
    ``slowing_param``, phi = ``saturation_param``), alpha = ``tumble_param`` and
    rho~ the density smoothed over +-``range_param``, on ``cells_param`` cells
    with time step ``dt_param``.  ``start`` "uniform" or "separated" (a dense
    slab at the binodal densities)."""

    kind: Literal["run-and-tumble"] = "run-and-tumble"
    particles_param: str
    length_param: str
    speed_param: str
    slowing_param: str
    saturation_param: str
    tumble_param: str
    range_param: str
    dt_param: str
    cells_param: str
    start: Literal["uniform", "separated"] = "uniform"


class RecommenderLoopRule(_Frozen):
    """The recommendation feedback loop (Chaney, Stewart and Engelhardt, RecSys
    2018, arXiv:1710.11214v2; engine E12, no substrate).  ``users_param`` users
    with Dirichlet preferences in ``dimensions_param`` dimensions; each iteration
    ``new_param`` items with Dirichlet attributes arrive and each user takes one
    unseen item maximising rank^-``exponent_param`` times the known utility (share
    ``known_param`` of the true one).  After ``startup_param`` iterations of
    newest-first lists, ``recommender`` (popularity, content, mf, social,
    random, ideal) ranks the items, retrained every iteration
    (``schedule`` "repeated") or once ("single")."""

    kind: Literal["recommender-loop"] = "recommender-loop"
    users_param: str
    new_param: str
    dimensions_param: str
    startup_param: str
    known_param: str
    exponent_param: str
    recommender: Literal["popularity", "content", "mf", "social", "random", "ideal"] = "mf"
    schedule: Literal["repeated", "single"] = "repeated"


class ModelCollapseRule(_Frozen):
    """Model collapse under recursive training (Shumailov et al., Nature 631
    (2024) 755-759, 'Theoretical intuition'; engine E12, no substrate).  Each
    generation draws ``samples_param`` (M) points from the current model and fits
    the next model to them: for ``family`` "gaussian" the unbiased sample mean and
    covariance in ``dimension_param`` dimensions (Theorem 3.1, starting from the
    standard normal D_0), for "discrete" the empirical frequencies over
    ``states_param`` states (exact approximation F(p) = p, starting from a
    geometric distribution with ratio ``ratio_param``).  A share
    ``original_param`` of each generation's sample is drawn from D_0 instead (0:
    the setting of the theory)."""

    kind: Literal["model-collapse"] = "model-collapse"
    samples_param: str
    dimension_param: str
    states_param: str
    ratio_param: str
    original_param: str
    family: Literal["gaussian", "discrete"] = "gaussian"


class WorkStealingRule(_Frozen):
    """Randomized work stealing (Blumofe and Leiserson, J. ACM 46 (1999)
    720-748, Section 4; engine E9, no substrate).  ``processors_param`` (P)
    processors execute a fully strict fork-join computation: a binary spawn tree
    of depth ``depth_param`` whose internal threads do ``work_param`` unit
    instructions, spawn two children and join them, and whose leaves do
    ``leaf_param`` instructions (``shape`` "balanced"), or a Fibonacci-style
    tree in which a thread of size n spawns threads of sizes n-1 and n-2
    (``shape`` "fibonacci", n = depth).  Each processor keeps a ready deque; an
    idle processor with an empty deque steals the top thread of a random
    victim's deque, one successful thief per victim per step."""

    kind: Literal["work-stealing"] = "work-stealing"
    processors_param: str
    depth_param: str
    work_param: str
    leaf_param: str
    shape: Literal["balanced", "fibonacci"] = "balanced"


class VehicularMessageRule(_Frozen):
    """Store-carry-forward message propagation on a two-way highway (Agarwal,
    Starobinski and Little, IEEE Trans. ITS 13 (2012) 249-263, Section 4.1;
    engine E9, no substrate).  Eastbound and westbound vehicles form Poisson
    processes of densities ``east_param`` and ``west_param`` (vehicles per km),
    all moving at speed ``speed_param`` (m/s).  Two vehicles within the radio
    range ``range_param`` (m) are linked.  An eastbound message hops along
    linked vehicles of either direction at ``radio_param`` (m/s; 0 means
    instantly) and otherwise rides with the eastbound vehicle holding it.
    ``vehicles_param`` eastbound vehicles are traversed; a wait for a bridge
    longer than ``horizon_param`` km of passing westbound traffic ends the run."""

    kind: Literal["vehicular-message"] = "vehicular-message"
    east_param: str
    west_param: str
    range_param: str
    speed_param: str
    radio_param: str
    vehicles_param: str
    horizon_param: str


class RetryStormRule(_Frozen):
    """Metastable failure of a database under client retries (Bronson,
    Aghayev, Charapko and Zhu, HotOS '21, 221-227, Section 2.1 and Fig. 2;
    engine E9, no substrate).  User requests arrive as a Poisson stream; each
    sends a query to a FIFO database of fixed capacity whose queue holds at
    most ``queue_limit_param`` seconds of work, and a retry when a
    query has not returned within the timeout, up to ``max_retries_param``
    retries, optionally capped by a retry budget.  A network outage holds all
    queries and delivers them together when the link returns; the load can
    change at a set time."""

    kind: Literal["retry-storm"] = "retry-storm"
    load_param: str
    capacity_param: str
    queue_limit_param: str
    timeout_param: str
    max_retries_param: str
    retry_budget_param: str
    outage_start_param: str
    outage_param: str
    new_load_param: str
    change_at_param: str
    horizon_param: str


class KnowledgeHierarchyRule(_Frozen):
    """Problem escalation in a knowledge-based hierarchy (Garicano, J. Polit.
    Econ. 108 (2000) 874-904, Sections II-III; engine E9, no substrate).
    Problems drawn from an exponential density are solved on the production
    floor when they fall in the workers' knowledge interval, and otherwise
    passed up one layer of problem solvers at a time until someone knows the
    answer.  Knowledge intervals are the closed-form optimum of Section III.A
    (``knowledge="optimal"``) or given as parameters."""

    kind: Literal["knowledge-hierarchy"] = "knowledge-hierarchy"
    lam_param: str
    cost_param: str
    helping_param: str
    layers_param: str
    problems_param: str
    worker_knowledge_param: str
    solver_knowledge_param: str
    knowledge: Literal["optimal", "given"] = "optimal"


class BlockingNetworkRule(_Frozen):
    """Open queueing network with blocking between bed-limited stations
    (Koizumi, Kuno and Smith, Health Care Manag. Sci. 8 (2005) 49-60; engine
    E9, no substrate).  Stations E -> R -> S with c_i beds and exponential
    stays; Poisson arrivals from outside (A to E, A to R, X to R, X to S);
    a patient routed downstream to a full station keeps her bed (blocks it)
    until admitted there.  ``blocking=False`` frees the bed at once (the
    paper's no-blocking comparison)."""

    kind: Literal["blocking-network"] = "blocking-network"
    lam_ae_param: str
    lam_ar_param: str
    lam_xr_param: str
    lam_xs_param: str
    r_er_param: str
    r_rs_param: str
    beds_e_param: str
    beds_r_param: str
    beds_s_param: str
    stay_e_param: str
    stay_r_param: str
    stay_s_param: str
    horizon_param: str
    warmup_param: str
    report_param: str
    blocking: bool = True


class DeflectionRoutingRule(_Frozen):
    """Hot-potato (deflection) routing with handover-number learning (Baran,
    'On distributed communications networks', RAND P-2626, 1962, pp. 27-37 =
    IEEE Trans. Commun. Syst. 12 (1964) 1-9; engine E9, no substrate).
    Stations on a square array with redundancy level 2, 3 or 4 hold no
    transit storage: every block leaves at once on the free link with the
    lowest handover-table entry for its destination, and the tables learn
    from the handover numbers of passing blocks (``learning="perfect"``
    keeps the minimum, ``"forgetting"`` uses two learning constants).  Ties
    between links are broken at random or in a fixed order
    (``tie_break``)."""

    kind: Literal["deflection-routing"] = "deflection-routing"
    size_param: str
    redundancy_param: str
    load_param: str
    k_up_param: str
    k_down_param: str
    cut_param: str
    cut_at_param: str
    move_at_param: str
    max_hops_param: str
    slots_param: str
    warmup_param: str
    report_param: str
    learning: Literal["perfect", "forgetting"] = "perfect"
    tie_break: Literal["random", "fixed"] = "random"


class FrogRule(_Frozen):
    """Frog model on Z^d (Alves, Machado and Popov, Ann. Appl. Probab. 12
    (2002) 533-546, Section 1; engine E9, no substrate).  Sleeping frogs sit
    on every site; awake frogs make independent simple random walks and wake
    all frogs on the sites they land on.  ``distribution`` is ``constant``
    (``frogs_param`` per site) or ``heavy`` (eta = (2d)^K with P[K >= k] =
    k^-delta, Theorem 1.3)."""

    kind: Literal["frog"] = "frog"
    dim_param: str
    frogs_param: str
    delta_param: str
    horizon_param: str
    report_param: str
    distribution: Literal["constant", "heavy"] = "constant"


class InclusionRule(_Frozen):
    """Inclusion process (Grosskinsky, Redig and Vafayi, J. Stat. Phys. 142
    (2011) 952-974, Sections 2-4; engine E9, no substrate).  Particles jump
    from i to j at rate p(i, j) eta_i (m/2 + eta_j) on a ring (SIP), a closed
    asymmetric chain (ASIP) or a complete graph (``walk``)."""

    kind: Literal["inclusion"] = "inclusion"
    sites_param: str
    density_param: str
    m_param: str
    p_param: str
    q_param: str
    horizon_param: str
    warmup_param: str
    report_param: str
    walk: Literal["ring", "chain", "complete"] = "ring"


class BucketBrigadeRule(_Frozen):
    """Bucket-brigade (TSS) production line (Bartholdi and Eisenstein, Oper.
    Res. 44 (1996) 21-34, Sections 1-5; engine E9, no substrate).  Workers
    move along the unit of work content, split into ``stations_param`` equal
    stations (or the contents ``work``), each carrying an item forward at its
    own velocity; a worker waits while her successor occupies the station
    she needs.  When the last worker finishes, everyone walks back
    instantly and takes over the predecessor's item; the first starts a new
    one.  ``workers_param`` velocities run evenly from ``slowest_param`` to
    ``fastest_param`` in ``order`` (or are given as ``velocities``); each
    station multiplies every worker's velocity by a common factor within
    1 +/- ``variation_param``.  The line produces ``items_param`` items."""

    kind: Literal["bucket-brigade"] = "bucket-brigade"
    workers_param: str
    slowest_param: str
    fastest_param: str
    stations_param: str
    variation_param: str
    items_param: str
    order: Literal["slowest_first", "fastest_first"] = "slowest_first"
    velocities: tuple[float, ...] = ()
    work: tuple[float, ...] = ()


class HughesCrowdRule(_Frozen):
    """Hughes' continuum theory of pedestrian flow (Transp. Res. B 36 (2002)
    507-535; engine E13, on a floor grid).  Pedestrians walk at the speed of
    the local density, ``law`` "linear" (Eq. 3.3, free speed ``speed_param``
    minus ``slope_param`` times density) or "piecewise" (Eq. 6.2, with
    ``rho_trans_param``, ``rho_crit_param`` and ``rho_max_param``), in the
    direction that lowers a potential fastest; the potential is the travel
    time to the exit weighted by the discomfort g of Eq. (6.3) when
    ``discomfort`` is set (as g/f, or as 1/(g f) as printed in Eq. 2.5b when
    ``discomfort_as_printed`` is set).  ``scenario`` picks the floor: a
    corridor, a passage with a pillar of radius ``radius_param`` to walk
    around, or a passage whose pillar barrier is the goal.  The floor is
    ``length_param`` by ``width_param`` in cells of side ``cell_param``;
    pedestrians enter on the left at density ``inflow_param``, the floor
    starts at that density with ``pulse_param`` added in a strip, and the run
    lasts ``duration_param`` seconds recorded at ``steps_param`` points, with
    time steps at Courant number ``cfl_param``."""

    kind: Literal["hughes-crowd"] = "hughes-crowd"
    speed_param: str
    slope_param: str
    rho_trans_param: str
    rho_crit_param: str
    rho_max_param: str
    inflow_param: str
    pulse_param: str
    length_param: str
    width_param: str
    radius_param: str
    cell_param: str
    duration_param: str
    steps_param: str
    cfl_param: str
    law: Literal["linear", "piecewise"] = "linear"
    scenario: Literal["corridor", "around_pillar", "to_pillar"] = "to_pillar"
    discomfort: bool = False
    discomfort_as_printed: bool = False


AnyRule = (CompartmentalRule | ActivationRule | LinearRule | OdeRule | PointProcessRule
           | BranchingRule | LoadRule | StructuralRule
           | TemporalOdeRule | GroupUpdateRule | AgentRule | AssignmentRule | NetworkSolveRule
           | ClearingRule | QueueRule | SandpileRule | DirectedPercolationRule | InvasionRule
           | ExtinctionRule | ClusterDemandRule
           | PairInfluenceRule | ImitationRule | StepContagionRule
           | FiberBundleRule | EfficiencyRule
           | FieldSweepRule | ThresholdUnitRule | TransportRule
           | UrnContagionRule | PairExchangeRule
           | VehicleCellRule
           | AwarenessEpidemicRule | FailureRecoveryRule
           | TippingCascadeRule
           | EdgeChoiceRule | GrowthOverloadRule | PacketRoutingRule
           | OpinionUpdateRule
           | WalkerLoadRule | SelfAvoidingWalkRule
           | DiscountedGrowthRule | CascadingPoissonRule | SpikeChainRule
           | DelayedOffspringRule | AgeingAttachmentRule
           | PopularityMarketRule
           | RenewalContagionRule | TrafficEpidemicRule
           | FluxCascadeRule | ActivityEnergyRule
           | ActivityRewiringRule | ExplorationReturnRule | PaymentQueueRule
           | ReactionDiffusionRule
           | RotorWalkRule
           | LoadPropagationRule
           | PortfolioContagionRule
           | TrapHoppingRule | CatalyticNetworkRule | TangledNatureRule
           | SignedCascadeRule | BestResponseRule | TagDonationRule
           | IntensityRecursionRule
           | MatrixGameRule | NeighbourLearningRule
           | DepositRunRule | LeverageCycleRule
           | IntegrodifferenceRule
           | DemandDepositRule
           | AdaptiveFlowRule
           | DispatchCascadeRule
           | PowerFlowRule
           | ReinforcedWalkRule | GraphWaveRule | FastMarchingRule
           | ComplementsGameRule | SocialLearningRule
           | ProductionNetworkRule
           | TwoLevelMixingRule | SpatialHawkesRule
           | MarkedHawkesRule | LogGaussianCoxRule
           | OrderBookRule
           | GossipAveragingRule | ConsensusSubgradientRule | ExpressedPrivateRule
           | InfluenceGraphRule | TransmissionDelayRule
           | SetActivationRule
           | PushSumRule | BlockPropagationRule | PathVectorRule
           | JobContactRule
           | GraphSelectionRule | ImageScoringRule
           | DistributedShortestPathRule
           | FeatureCopyRule | RelocationRule
           | GreedyNavigationRule | HeadwayControlRule | PumpedDiffusionRule
           | GroupGameImitationRule
           | ThresholdReleaseRule | NeighbourhoodTableRule
           | ThresholdPlayRule | FundingWithdrawalRule
           | BackpressureRule | RandomAccessRule | BeliefPropagationRule
           | RoadRiemannRule
           | ProportionalGrowthRule
           | OrderUpToRule | AdaptiveWalkRule
           | SecondOrderWalkRule | ElephantWalkRule
           | LimitedImitationRule | TriadBalanceRule
           | TargetGossipRule | SynergyRule | FalseEnforcementRule
           | GroupSplittingRule
           | HerdingClusterRule
           | CoherentNoiseRule
           | SpinMarketRule
           | BackgammonRule
           | DependencyAgeingRule
           | OperatorSpreadingRule
           | TriadicPercolationRule
           | SchumpeterRule
           | DragonKingRule
           | VegetationFacilitationRule
           | TokenRingRule
           | DiffusingComputationRule
           | SearchWalkRule
           | DeferredAcceptanceRule
           | DirectedDiffusionRule
           | ApproximateMajorityRule
           | BroadcastStormRule
           | PeerSamplingRule
           | ResilientConsensusRule
           | ColourRefinementRule
           | SpanningTreeRule
           | ChangRobertsRule
           | LamportClockRule
           | SnapshotRule
           | LubyMISRule
           | LinkReversalRule
           | QuantumRepeaterRule
           | GraphBurningRule
           | ArgumentationRule
           | ArcConsistencyRule
           | TakeGrantRule
           | SequentialDefaultRule
           | StopLossCascadeRule
           | BubbleRidingRule
           | TileAssemblyRule
           | SelfishMiningRule
           | HubsAuthoritiesRule
           | PowerControlRule
           | SecondOrderConsensusRule
           | ValueIterationRule
           | QuantumStochasticWalkRule
           | LinearNoisyNetworkRule
           | TrustDistrustRule
           | MarketScoringRule
           | PropagatorRule
           | GeomorphologicIUHRule
           | MomentumDiffusionRule
           | BackpropagationRule
           | OnOffAggregationRule
           | TargetCellViralRule
           | CollectiveMemoryRule
           | AdaptiveContactRule
           | ChemotaxisAggregationRule
           | CrossDiffusionRule
           | HitchhikingRule
           | CoverageControlRule
           | BiasedAssimilationRule
           | HipsterDelayRule
           | AdaptiveOscillatorRule
           | InertialSpinRule
           | AdaptiveDynamicsRule
           | StefanIceRule
           | LeakyAccumulatorRule
           | StdpRule
           | QuorumSensingRule
           | SelfOrganizingMapRule
           | DynamicalSynapseRule
           | PredictiveCodingRule
           | KineticProofreadingRule
           | AuxinTransportRule
           | IdiotypicNetworkRule
           | PlanarPolarityRule
           | BudwormRule
           | ProgressiveCollapseRule
           | DaisyworldRule
           | BitTorrentRule
           | ShellTurbulenceRule
           | PonziRule
           | SeismicityRule
           | NeuralCellularAutomatonRule
           | RecurrentMobilityRule
           | CorePeripheryRule
           | CreditCyclesRule
           | TrafficGktRule
           | OtcRule
           | HedgingFeedbackRule
           | LatentBookRule
           | RadiationRule
           | CliquePercolationRule
           | JigsawRule
           | ObservabilityRule
           | ShortestPathPercolationRule
           | ColorAvoidingRule
           | SelfHealingRule
           | EntanglementPercolationRule
           | RandomAdsorptionRule
           | LiquidDemocracyRule
           | DistributedMstRule
           | CoulombStressRule
           | ElastoplasticRule
           | CollidingCascadesRule
           | UrnTriggeringRule
           | HughesCrowdRule
           | GraphMfgRule
           | VertexModelRule
           | PushRelabelRule
           | GraphPebblingRule
           | SampleSpaceReducingRule
           | ActivatedRandomWalkRule
           | ContainerMobilityRule
           | IntermittentSearchRule
           | FashionPreferenceRule
           | NetworkExplorationRule
           | IssuePolarizationRule
           | GarbageCanRule
           | TechnologyEvolutionRule
           | RunTumbleRule
           | RecommenderLoopRule
           | ModelCollapseRule
           | WorkStealingRule
           | VehicularMessageRule
           | BucketBrigadeRule
           | RetryStormRule
           | KnowledgeHierarchyRule
           | BlockingNetworkRule
           | DeflectionRoutingRule
           | FrogRule
           | InclusionRule
           | NetworkBargainingRule
           | DoomLoopRule
           | CacheNetworkRule
           | RiskSharingRule
           | WordOfMouthElectionRule
           | SkillTransmissionRule
           | DiscussionThreadRule
           | RecursiveIncentiveRule
           | MemeMutationRule
           | FitnessWaveRule)
Rule = Annotated[AnyRule, Field(discriminator="kind")]


class ModelSpec(_Frozen):
    """A registered model: a dynamic, the engine that runs it, and its provenance."""

    id: str
    name: str
    engine: Literal["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13"]
    summary: str
    rule: Rule
    variants: dict[str, Rule] = Field(default_factory=dict)
    params: tuple[ParamSpec, ...]
    substrates: tuple[SubstrateKind, ...] = ("static",)
    source: SourceRef
    analytic: tuple[str, ...] = ()
    verification: tuple[str, ...] = ()
    notes: str = ""

    def rule_for(self, variant: str | None) -> AnyRule:
        """The main rule, or a named alternative formulation of the same model."""
        if variant is None:
            return self.rule
        if variant not in self.variants:
            raise KeyError(f"{self.id} has no variant {variant!r}; has {sorted(self.variants)}")
        return self.variants[variant]

    def param(self, name: str) -> ParamSpec:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(f"{self.id} has no parameter {name!r}")

    def resolve_params(self, given: dict[str, object]) -> dict[str, object]:
        """Fill defaults, reject unknown or missing parameters, check bounds."""
        import numpy as np

        names = {p.name for p in self.params}
        unknown = set(given) - names
        if unknown:
            raise ValueError(f"{self.id}: unknown parameter(s) {sorted(unknown)}; has {sorted(names)}")
        out: dict[str, object] = {}
        for p in self.params:
            if p.name in given:
                v = given[p.name]
            elif p.default is not None:
                v = p.default
            else:
                raise ValueError(f"{self.id}: parameter {p.name!r} ({p.meaning}) has no default")
            if p.kind == "choice":
                if v not in p.choices:
                    raise ValueError(f"{self.id}: {p.name} must be one of {p.choices}")
            else:
                arr = np.asarray(v, dtype=float)
                if p.kind == "scalar" and arr.ndim != 0:
                    raise ValueError(f"{self.id}: {p.name} must be a number")
                if p.kind == "vector" and (arr.ndim != 1 or arr.size == 0):
                    raise ValueError(f"{self.id}: {p.name} must be a list of numbers")
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"{self.id}: {p.name} must be finite")
                if p.lower is not None and np.any(arr < p.lower):
                    raise ValueError(f"{self.id}: {p.name} must be >= {p.lower}")
                if p.upper is not None and np.any(arr > p.upper):
                    raise ValueError(f"{self.id}: {p.name} must be <= {p.upper}")
                v = float(arr) if arr.ndim == 0 else arr
            out[p.name] = v
        return out
