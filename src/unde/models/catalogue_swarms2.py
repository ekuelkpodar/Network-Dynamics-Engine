"""Reasons why Boids (PM-063), particle swarm optimization (PM-288) and the
Lux-Marchesi market (PM-194) are blocked.  The package adds no model; the
reasons are added to :data:`unde.models.catalogue.BLOCKED`.

(The module is named ``swarms2`` because ``catalogue_swarms`` already holds
the flocking package of an earlier batch.)
"""

from __future__ import annotations

BLOCKED_SWARMS2: dict[str, str] = {
    "PM-063": "Boids: the source (Reynolds, 'Flocks, Herds, and Schools: A Distributed Behavioral "
              "Model', Computer Graphics 21(4), 25-34 (1987), the published article, read in full "
              "from a university course page) describes the model in words only. It has no "
              "equation for any of the three behaviours (collision avoidance, velocity matching, "
              "flock centering), none for the 'inverse exponential' sensitivity of the "
              "neighbourhood or for the flight model (speed limit, damping, banking), and no value "
              "of any parameter (radius, exponent, strengths, maximum speed and acceleration, time "
              "step, start); its only numbers are a flock of 80 boids and a test of 300 frames. "
              "Its result is the look of the animation, so there is nothing published to check an "
              "implementation against. Any simulator would be the implementer's own model, or "
              "that of a later text. Nothing was implemented; see REGISTRY_ISSUES 22.E.1.",
    "PM-288": "Particle swarm optimization: the source (Kennedy, Eberhart, 'Particle Swarm "
              "Optimization', Proc. ICNN'95, vol. 4, 1942-1948, the published paper, read in full "
              "from a university page) prints the velocity rule of its 'current simplified "
              "version' (Sec. 3.6) but leaves open how positions follow from velocities, the "
              "start, any limit on the velocity, and the test problems (Schaffer's f6 is only "
              "cited; the networks are not described). Read literally (x <- x + v after "
              "v <- v + 2 rand (pbest - x) + 2 rand (gbest - x), no limit) the velocities "
              "grow without bound (their mean square by a factor 1.387 per step about a fixed "
              "best point, exactly; about 1.5e5 after 50 steps and 1e12 after 200 in the "
              "paper's own two-dimensional 'cornfield' problem), and the paper's result for "
              "this version on f6, 'found the global optimum each run', is not reproduced: with "
              "20 particles, 0 of 200 runs came within 0.001 of the optimum and at most 11 of "
              "200 reached its basin. The average of 30.7 iterations for the XOR network belongs "
              "to an earlier version whose two increments are not given. Built on trial, "
              "measured and not kept; see REGISTRY_ISSUES 22.E.2.",
    "PM-194": "Lux-Marchesi: the registry's source (Lux, Marchesi, 'Scaling and criticality in a "
              "stochastic multi-agent model of a financial market', Nature 397, 498-500 (1999), "
              "doi 10.1038/17290) could not be read. The publisher's page gives the abstract and "
              "the figure captions and offers the text for purchase; the authors' discussion "
              "paper of the same title (SFB 303, University of Bonn, B-438, 1998) is listed by "
              "its institute as 'not available online'; OpenAlex and Semantic Scholar list no "
              "open copy; a repository page that lists a copy answered a plain request with "
              "HTTP 403. Later papers by the authors and others that restate the model are "
              "different texts and were not used. Nothing was implemented; see REGISTRY_ISSUES "
              "22.E.3.",
}
