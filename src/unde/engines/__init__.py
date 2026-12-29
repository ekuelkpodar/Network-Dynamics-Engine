"""Computational engines: E1-E13.

``ENGINES`` holds the main implementation of each engine code.  A code can have
further implementations for other kinds of rule (``RULE_ENGINES``); callers get
the right one from :func:`engine_for`.
"""

from __future__ import annotations

from . import e4_attention as _e4_attention  # noqa: F401  (registers its differential-equation system)
from . import e4_biology as _e4_biology  # noqa: F401  (registers its differential-equation systems)
from . import e4_boxes as _e4_boxes  # noqa: F401  (registers its differential-equation systems)
from . import e4_bursts as _e4_bursts  # noqa: F401  (registers its differential-equation systems)
from . import e4_chains as _e4_chains  # noqa: F401  (registers its differential-equation system)
from . import e4_circuits as _e4_circuits  # noqa: F401  (registers its differential-equation systems)
from . import e4_ecology as _e4_ecology  # noqa: F401  (registers its differential-equation systems)
from . import e4_ecology2 as _e4_ecology2  # noqa: F401  (registers its differential-equation systems)
from . import e4_foodwebs as _e4_foodwebs  # noqa: F401  (registers its differential-equation system)
from . import e4_growth as _e4_growth  # noqa: F401  (registers its differential-equation systems)
from . import e4_interface as _e4_interface  # noqa: F401  (registers its differential-equation system)
from . import e4_lattices as _e4_lattices  # noqa: F401  (registers its differential-equation system)
from . import e4_markets as _e4_markets  # noqa: F401  (registers its differential-equation system)
from . import e4_mutation as _e4_mutation  # noqa: F401  (registers its differential-equation system)
from . import e4_neural as _e4_neural  # noqa: F401  (registers its differential-equation systems)
from . import e4_neurons2 as _e4_neurons2  # noqa: F401  (registers its systems)
from . import e4_oscillators3 as _e4_oscillators3  # noqa: F401  (registers its system)
from . import e4_ratecontrol as _e4_ratecontrol  # noqa: F401  (registers its differential-equation systems)
from . import e4_seizure as _e4_seizure  # noqa: F401  (registers its differential-equation system)
from . import e4_spatial as _e4_spatial  # noqa: F401  (registers its differential-equation system)
from . import e4_spiking as _e4_spiking  # noqa: F401  (registers its differential-equation systems)
from . import e4_strains as _e4_strains  # noqa: F401  (registers its differential-equation system)
from . import e4_traffic as _e4_traffic  # noqa: F401  (registers its differential-equation system)
from . import e4_transients as _e4_transients  # noqa: F401  (registers its system)
from . import e4_worm as _e4_worm  # noqa: F401  (registers its differential-equation system)
from . import e12_argument as _e12_argument  # noqa: F401  (registers its agent model)
from . import e12_barter as _e12_barter  # noqa: F401  (registers its agent model)
from . import e12_collective as _e12_collective  # noqa: F401  (registers its agent models)
from . import e12_flock as _e12_flock  # noqa: F401  (registers its agent models)
from . import e12_formation as _e12_formation  # noqa: F401  (registers its agent model)
from . import e12_insects as _e12_insects  # noqa: F401  (registers its agent models)
from . import e12_medium as _e12_medium  # noqa: F401  (registers its agent model)
from . import e12_pairwise as _e12_pairwise  # noqa: F401  (registers its agent models)
from . import e12_social as _e12_social  # noqa: F401  (registers its agent models)
from . import e12_swarm as _e12_swarm  # noqa: F401  (registers its agent model)
from .base import STOP_REASONS, BatchOutput, Compiled, Engine
from .dispatch import RuleDispatch
from .e1_avoid import SelfAvoidingWalkEngine
from .e1_awareness import AwarenessEpidemicEngine
from .e1_bistable import ActivityEnergyEngine
from .e1_cooperation import BestResponseEngine, TagDonationEngine
from .e1_culture import FeatureCopyEngine
from .e1_discrete import DiscreteStateEngine
from .e1_exchange import PairExchangeEngine
from .e1_field import FieldSweepEngine, ThresholdUnitEngine
from .e1_games import MatrixGameEngine
from .e1_group import GroupUpdateEngine
from .e1_groupgame import GroupGameEngine
from .e1_households import TwoLevelMixingEngine
from .e1_imitation import ImitationEngine
from .e1_jobs import JobContactEngine
from .e1_layers import LoadPropagationEngine
from .e1_market import PopularityMarketEngine
from .e1_neighbour_learning import NeighbourLearningEngine
from .e1_opinion import OpinionUpdateEngine
from .e1_packets import TrafficEpidemicEngine
from .e1_pair import PairInfluenceEngine
from .e1_protocols import BlockPropagationEngine, PathVectorEngine
from .e1_recovery import FailureRecoveryEngine
from .e1_reinforced import ReinforcedWalkEngine
from .e1_renewal import RenewalContagionEngine
from .e1_rewire import ActivityRewiringEngine
from .e1_rotor import RotorWalkEngine
from .e1_selection import GraphSelectionEngine, ImageScoringEngine
from .e1_step import StepContagionEngine
from .e1_traffic import VehicleCellEngine
from .e1_traps import TrapHoppingEngine
from .e1_urn import UrnContagionEngine
from .e2_delay import TransmissionDelayEngine
from .e2_deposit import DemandDepositEngine
from .e2_monotone import MonotoneActivationEngine
from .e2_portfolio import PortfolioContagionEngine
from .e2_sets import SetActivationEngine
from .e2_signed import SignedCascadeEngine
from .e3_complements import ComplementsGameEngine
from .e3_consensus import ConsensusSubgradientEngine, ExpressedPrivateEngine, GossipAveragingEngine
from .e3_distance import DistributedShortestPathEngine
from .e3_linear import LinearOperatorEngine
from .e3_production import ProductionNetworkEngine
from .e3_pushsum import PushSumEngine
from .e3_walkers import WalkerLoadEngine
from .e4_bursts import FiledOdeEngine
from .e4_dispersal import IntegrodifferenceEngine
from .e4_leverage import LeverageCycleEngine
from .e4_metapop import ReactionDiffusionEngine
from .e4_ode import OdeEngine
from .e4_social_learning import SocialLearningEngine
from .e4_temporal import TemporalOdeEngine
from .e4_tipping import TippingCascadeEngine
from .e4_wave import GraphWaveEngine
from .e5_activity import CascadingPoissonEngine, DiscountedGrowthEngine, SpikeChainEngine
from .e5_intensity import IntensityRecursionEngine
from .e5_point import PointProcessEngine
from .e5_popularity import AgeingAttachmentEngine, DelayedOffspringEngine
from .e5_spatial import SpatialHawkesEngine
from .e6_branching import BranchingEngine
from .e6_influence import InfluenceGraphEngine
from .e7_dispatch import DispatchCascadeEngine
from .e7_efficiency import EfficiencyCascadeEngine
from .e7_fiber import FiberBundleEngine
from .e7_growth import GrowthOverloadEngine
from .e7_load import LoadEngine
from .e8_cascade import FluxCascadeEngine
from .e8_flow import FlowEngine
from .e9_mobility import ExplorationReturnEngine
from .e9_orderbook import OrderBookEngine
from .e9_payments import PaymentQueueEngine
from .e9_queueing import QueueingEngine
from .e9_routing import PacketRoutingEngine
from .e9_transport import TransportEngine
from .e10_choice import EdgeChoiceEngine
from .e10_clusters import ClusterDemandEngine
from .e10_extinction import ExtinctionEngine
from .e10_growth import DirectedPercolationEngine, InvasionEngine
from .e10_marching import FastMarchingEngine
from .e10_structural import StructuralEngine
from .e11_clearing import ClearingEngine
from .e11_deposits import DepositRunEngine
from .e12_agent import AgentEngine
from .e12_evolution import CatalyticNetworkEngine, TangledNatureEngine
from .e12_relocation import RelocationEngine
from .e13_adaptive import AdaptiveFlowEngine
from .e13_network_solver import NetworkSolverEngine
from .e13_power import PowerFlowEngine

ENGINES: dict[str, Engine] = {
    "E1": DiscreteStateEngine(),
    "E2": MonotoneActivationEngine(),
    "E3": LinearOperatorEngine(),
    "E4": RuleDispatch({"ode": OdeEngine(), "temporal-ode": TemporalOdeEngine()}),
    "E5": PointProcessEngine(),
    "E6": BranchingEngine(),
    "E7": LoadEngine(),
    "E8": FlowEngine(),
    "E10": StructuralEngine(),
    "E12": AgentEngine(),
    "E13": NetworkSolverEngine(),
    "E11": ClearingEngine(),
    "E9": QueueingEngine(),
}

#: further implementations of an engine code, by (engine code, rule kind)
RULE_ENGINES: dict[tuple[str, str], Engine] = {
    ("E1", "group-update"): GroupUpdateEngine(),
    ("E10", "directed-percolation"): DirectedPercolationEngine(),
    ("E10", "invasion"): InvasionEngine(),
    ("E10", "co-extinction"): ExtinctionEngine(),
    ("E10", "cluster-demand"): ClusterDemandEngine(),
    ("E1", "pair-influence"): PairInfluenceEngine(),
    ("E1", "imitation"): ImitationEngine(),
    ("E1", "step-contagion"): StepContagionEngine(),
    ("E7", "fiber-bundle"): FiberBundleEngine(),
    ("E7", "efficiency-cascade"): EfficiencyCascadeEngine(),
    ("E1", "field-sweep"): FieldSweepEngine(),
    ("E1", "threshold-unit"): ThresholdUnitEngine(),
    ("E9", "transport"): TransportEngine(),
    ("E1", "urn-contagion"): UrnContagionEngine(),
    ("E1", "pair-exchange"): PairExchangeEngine(),
    ("E1", "vehicle-cells"): VehicleCellEngine(),
    ("E1", "awareness-epidemic"): AwarenessEpidemicEngine(),
    ("E1", "failure-recovery"): FailureRecoveryEngine(),
    ("E4", "tipping-cascade"): TippingCascadeEngine(),
    ("E10", "edge-choice"): EdgeChoiceEngine(),
    ("E7", "growth-overload"): GrowthOverloadEngine(),
    ("E9", "packet-routing"): PacketRoutingEngine(),
    ("E1", "opinion-update"): OpinionUpdateEngine(),
    ("E3", "walker-load"): WalkerLoadEngine(),
    ("E1", "self-avoiding-walk"): SelfAvoidingWalkEngine(),
    ("E5", "discounted-growth"): DiscountedGrowthEngine(),
    ("E5", "cascading-poisson"): CascadingPoissonEngine(),
    ("E5", "spike-chain"): SpikeChainEngine(),
    ("E5", "delayed-offspring"): DelayedOffspringEngine(),
    ("E5", "ageing-attachment"): AgeingAttachmentEngine(),
    ("E1", "popularity-market"): PopularityMarketEngine(),
    ("E1", "renewal-contagion"): RenewalContagionEngine(),
    ("E1", "traffic-epidemic"): TrafficEpidemicEngine(),
    ("E8", "flux-cascade"): FluxCascadeEngine(),
    ("E1", "activity-energy"): ActivityEnergyEngine(),
    ("E1", "activity-rewiring"): ActivityRewiringEngine(),
    ("E9", "exploration-return"): ExplorationReturnEngine(),
    ("E9", "payment-queue"): PaymentQueueEngine(),
    ("E4", "reaction-diffusion"): ReactionDiffusionEngine(),
    ("E1", "rotor-walk"): RotorWalkEngine(),
    ("E1", "load-propagation"): LoadPropagationEngine(),
    ("E2", "portfolio-contagion"): PortfolioContagionEngine(),
    ("E1", "trap-hopping"): TrapHoppingEngine(),
    ("E12", "catalytic-network"): CatalyticNetworkEngine(),
    ("E12", "tangled-nature"): TangledNatureEngine(),
    ("E2", "signed-cascade"): SignedCascadeEngine(),
    ("E1", "best-response"): BestResponseEngine(),
    ("E1", "tag-donation"): TagDonationEngine(),
    ("E5", "intensity-recursion"): IntensityRecursionEngine(),
    ("E1", "matrix-game"): MatrixGameEngine(),
    ("E1", "neighbour-learning"): NeighbourLearningEngine(),
    ("E11", "deposit-run"): DepositRunEngine(),
    ("E4", "leverage-cycle"): LeverageCycleEngine(),
    ("E4", "integrodifference"): IntegrodifferenceEngine(),
    ("E13", "adaptive-flow"): AdaptiveFlowEngine(),
    ("E2", "demand-deposit"): DemandDepositEngine(),
    ("E7", "dispatch-cascade"): DispatchCascadeEngine(),
    ("E13", "ac-power-flow"): PowerFlowEngine(),
    ("E1", "reinforced-walk"): ReinforcedWalkEngine(),
    ("E4", "graph-wave"): GraphWaveEngine(),
    ("E10", "fast-marching"): FastMarchingEngine(),
    ("E3", "complements-game"): ComplementsGameEngine(),
    ("E4", "social-learning"): SocialLearningEngine(),
    ("E3", "production-network"): ProductionNetworkEngine(),
    ("E1", "two-level-mixing"): TwoLevelMixingEngine(),
    ("E5", "spatial-hawkes"): SpatialHawkesEngine(),
    ("E9", "order-book"): OrderBookEngine(),
    ("E3", "gossip-averaging"): GossipAveragingEngine(),
    ("E3", "consensus-subgradient"): ConsensusSubgradientEngine(),
    ("E3", "expressed-private-opinion"): ExpressedPrivateEngine(),
    ("E6", "influence-graph"): InfluenceGraphEngine(),
    ("E2", "transmission-delay"): TransmissionDelayEngine(),
    ("E2", "set-activation"): SetActivationEngine(),
    ("E5", "ode"): FiledOdeEngine("E5"),
    ("E1", "ode"): FiledOdeEngine("E1"),
    ("E3", "push-sum"): PushSumEngine(),
    ("E1", "block-propagation"): BlockPropagationEngine(),
    ("E1", "path-vector"): PathVectorEngine(),
    ("E1", "job-contact"): JobContactEngine(),
    ("E1", "graph-selection"): GraphSelectionEngine(),
    ("E1", "image-scoring"): ImageScoringEngine(),
    ("E3", "distributed-shortest-path"): DistributedShortestPathEngine(),
    ("E1", "feature-copy"): FeatureCopyEngine(),
    ("E12", "relocation"): RelocationEngine(),
    ("E1", "group-game-imitation"): GroupGameEngine(),
}
from .e3_pumped import PumpedDiffusionEngine  # noqa: E402
from .e4_headway import HeadwayControlEngine  # noqa: E402
from .e10_navigation import GreedyNavigationEngine  # noqa: E402

RULE_ENGINES.update({("E10", "greedy-navigation"): GreedyNavigationEngine(),
                     ("E4", "headway-control"): HeadwayControlEngine(),
                     ("E3", "pumped-diffusion"): PumpedDiffusionEngine()})
from .e7_release import ThresholdReleaseEngine  # noqa: E402

RULE_ENGINES[("E7", "threshold-release")] = ThresholdReleaseEngine()
from .e2_markets3 import FundingWithdrawalEngine, ThresholdPlayEngine  # noqa: E402

RULE_ENGINES.update({("E2", "threshold-play"): ThresholdPlayEngine(),
                     ("E2", "funding-withdrawal"): FundingWithdrawalEngine()})


from .e1_aloha import RandomAccessEngine  # noqa: E402
from .e4_beliefs import BeliefPropagationEngine  # noqa: E402
from .e9_backpressure import BackpressureEngine  # noqa: E402

RULE_ENGINES.update({("E9", "backpressure"): BackpressureEngine(),
                     ("E1", "random-access"): RandomAccessEngine(),
                     ("E4", "belief-propagation"): BeliefPropagationEngine()})
from .e4_roadflow import RoadRiemannEngine  # noqa: E402

RULE_ENGINES[("E4", "road-riemann")] = RoadRiemannEngine()

from .e1_automaton import NeighbourhoodTableEngine  # noqa: E402

RULE_ENGINES[("E1", "neighbourhood-table")] = NeighbourhoodTableEngine()

from .e6_proportional import ProportionalGrowthEngine  # noqa: E402

RULE_ENGINES[("E6", "proportional-growth")] = ProportionalGrowthEngine()
from .e4_supply import OrderUpToEngine  # noqa: E402
from .e12_landscape import AdaptiveWalkEngine  # noqa: E402

RULE_ENGINES[("E4", "order-up-to")] = OrderUpToEngine()
RULE_ENGINES[("E12", "adaptive-walk")] = AdaptiveWalkEngine()
from .e5_cox import LogGaussianCoxEngine  # noqa: E402
from .e5_marked import MarkedHawkesEngine  # noqa: E402

RULE_ENGINES.update({("E5", "marked-hawkes"): MarkedHawkesEngine(),
                     ("E5", "log-gaussian-cox"): LogGaussianCoxEngine()})

from .e1_memorywalk import ElephantWalkEngine, SecondOrderWalkEngine  # noqa: E402

RULE_ENGINES.update({("E1", "second-order-walk"): SecondOrderWalkEngine(),
                     ("E1", "elephant-walk"): ElephantWalkEngine()})
from .e1_imitation_limited import LimitedImitationEngine  # noqa: E402

RULE_ENGINES[("E1", "limited-imitation")] = LimitedImitationEngine()
from .e1_balance import TriadBalanceEngine  # noqa: E402

RULE_ENGINES[("E1", "triad-balance")] = TriadBalanceEngine()
from .e1_gossip import TargetGossipEngine  # noqa: E402

RULE_ENGINES[("E1", "target-gossip")] = TargetGossipEngine()
from .e1_synergy import SynergyEngine  # noqa: E402

RULE_ENGINES[("E1", "synergy-sir")] = SynergyEngine()
from .e1_enforcement import FalseEnforcementEngine  # noqa: E402

RULE_ENGINES[("E1", "false-enforcement")] = FalseEnforcementEngine()
from .e1_multilevel import GroupSplittingEngine  # noqa: E402

RULE_ENGINES[("E1", "group-splitting")] = GroupSplittingEngine()
from .e1_herding import HerdingClusterEngine  # noqa: E402

RULE_ENGINES[("E1", "herding-clusters")] = HerdingClusterEngine()

from .e1_coherent import CoherentNoiseEngine  # noqa: E402

RULE_ENGINES[("E1", "coherent-noise")] = CoherentNoiseEngine()

from .e1_spinmarket import SpinMarketEngine  # noqa: E402

RULE_ENGINES[("E1", "spin-market")] = SpinMarketEngine()

from .e1_backgammon import BackgammonEngine  # noqa: E402

RULE_ENGINES[("E1", "backgammon")] = BackgammonEngine()

from .e1_ageing import DependencyAgeingEngine  # noqa: E402

RULE_ENGINES[("E1", "dependency-ageing")] = DependencyAgeingEngine()

from .e1_operator import OperatorSpreadingEngine  # noqa: E402

RULE_ENGINES[("E1", "operator-spreading")] = OperatorSpreadingEngine()

from .e1_triadic import TriadicPercolationEngine  # noqa: E402

RULE_ENGINES[("E1", "triadic-percolation")] = TriadicPercolationEngine()

from .e1_schumpeter import SchumpeterEngine  # noqa: E402

RULE_ENGINES[("E1", "schumpeter")] = SchumpeterEngine()

from .e1_dragonking import DragonKingEngine  # noqa: E402

RULE_ENGINES[("E1", "dragon-king")] = DragonKingEngine()

from .e1_vegetation import VegetationEngine  # noqa: E402

RULE_ENGINES[("E1", "vegetation-facilitation")] = VegetationEngine()


from .e1_tokenring import TokenRingEngine  # noqa: E402

RULE_ENGINES[("E1", "token-ring")] = TokenRingEngine()

from .e1_diffusing import DiffusingComputationEngine  # noqa: E402

RULE_ENGINES[("E1", "diffusing-computation")] = DiffusingComputationEngine()

from .e1_searchwalk import SearchWalkEngine  # noqa: E402

RULE_ENGINES[("E1", "search-walk")] = SearchWalkEngine()

from .e1_matching import DeferredAcceptanceEngine  # noqa: E402

RULE_ENGINES[("E1", "deferred-acceptance")] = DeferredAcceptanceEngine()

from .e1_directed_diffusion import DirectedDiffusionEngine  # noqa: E402

RULE_ENGINES[("E1", "directed-diffusion")] = DirectedDiffusionEngine()

from .e1_majority import ApproximateMajorityEngine  # noqa: E402

RULE_ENGINES[("E1", "approximate-majority")] = ApproximateMajorityEngine()

from .e1_broadcast import BroadcastStormEngine  # noqa: E402

RULE_ENGINES[("E1", "broadcast-storm")] = BroadcastStormEngine()

from .e1_peer_sampling import PeerSamplingEngine  # noqa: E402

RULE_ENGINES[("E1", "peer-sampling")] = PeerSamplingEngine()

from .e1_resilient import ResilientConsensusEngine  # noqa: E402

RULE_ENGINES[("E1", "resilient-consensus")] = ResilientConsensusEngine()

from .e1_colour_refinement import ColourRefinementEngine  # noqa: E402

RULE_ENGINES[("E1", "colour-refinement")] = ColourRefinementEngine()

from .e1_spanning_tree import SpanningTreeEngine  # noqa: E402

RULE_ENGINES[("E1", "spanning-tree")] = SpanningTreeEngine()

from .e1_chang_roberts import ChangRobertsEngine  # noqa: E402

RULE_ENGINES[("E1", "chang-roberts")] = ChangRobertsEngine()

from .e1_lamport import LamportClockEngine  # noqa: E402

RULE_ENGINES[("E1", "lamport-clocks")] = LamportClockEngine()

from .e1_snapshot import SnapshotEngine  # noqa: E402

RULE_ENGINES[("E1", "snapshot")] = SnapshotEngine()

from .e1_luby import LubyMISEngine  # noqa: E402

RULE_ENGINES[("E1", "luby-mis")] = LubyMISEngine()

from .e1_link_reversal import LinkReversalEngine  # noqa: E402

RULE_ENGINES[("E1", "link-reversal")] = LinkReversalEngine()

from .e1_quantum_repeater import QuantumRepeaterEngine  # noqa: E402

RULE_ENGINES[("E1", "quantum-repeater")] = QuantumRepeaterEngine()

from .e2_burning import GraphBurningEngine  # noqa: E402

RULE_ENGINES[("E2", "graph-burning")] = GraphBurningEngine()

from .e2_argumentation import ArgumentationEngine  # noqa: E402

RULE_ENGINES[("E2", "argumentation")] = ArgumentationEngine()

from .e2_arc_consistency import ArcConsistencyEngine  # noqa: E402

RULE_ENGINES[("E2", "arc-consistency")] = ArcConsistencyEngine()

from .e2_take_grant import TakeGrantEngine  # noqa: E402

RULE_ENGINES[("E2", "take-grant")] = TakeGrantEngine()

from .e2_sequential_default import SequentialDefaultEngine  # noqa: E402

RULE_ENGINES[("E2", "sequential-default")] = SequentialDefaultEngine()

from .e2_stop_loss import StopLossCascadeEngine  # noqa: E402

RULE_ENGINES[("E2", "stop-loss-cascade")] = StopLossCascadeEngine()

from .e2_bubble_riding import BubbleRidingEngine  # noqa: E402

RULE_ENGINES[("E2", "bubble-riding")] = BubbleRidingEngine()

from .e2_tile_assembly import TileAssemblyEngine  # noqa: E402

RULE_ENGINES[("E2", "tile-assembly")] = TileAssemblyEngine()

from .e1_selfish_mining import SelfishMiningEngine  # noqa: E402

RULE_ENGINES[("E1", "selfish-mining")] = SelfishMiningEngine()

from .e3_hubs_authorities import HubsAuthoritiesEngine  # noqa: E402

RULE_ENGINES[("E3", "hubs-authorities")] = HubsAuthoritiesEngine()

from .e3_power_control import PowerControlEngine  # noqa: E402

RULE_ENGINES[("E3", "power-control")] = PowerControlEngine()

from .e3_second_order import SecondOrderConsensusEngine  # noqa: E402

RULE_ENGINES[("E3", "second-order-consensus")] = SecondOrderConsensusEngine()

from .e3_value_iteration import ValueIterationEngine  # noqa: E402

RULE_ENGINES[("E3", "value-iteration")] = ValueIterationEngine()

from .e3_qsw import QuantumStochasticWalkEngine  # noqa: E402

RULE_ENGINES[("E3", "quantum-stochastic-walk")] = QuantumStochasticWalkEngine()

from .e3_ou_network import LinearNoisyNetworkEngine  # noqa: E402

RULE_ENGINES[("E3", "linear-noisy-network")] = LinearNoisyNetworkEngine()

from .e3_trust_distrust import TrustDistrustEngine  # noqa: E402

RULE_ENGINES[("E3", "trust-distrust")] = TrustDistrustEngine()

from .e3_market_scoring import MarketScoringEngine  # noqa: E402

RULE_ENGINES[("E3", "market-scoring-rule")] = MarketScoringEngine()

from .e3_propagator import PropagatorEngine  # noqa: E402

RULE_ENGINES[("E3", "impact-propagator")] = PropagatorEngine()

from .e3_giuh import GeomorphologicIUHEngine  # noqa: E402

RULE_ENGINES[("E3", "geomorphologic-iuh")] = GeomorphologicIUHEngine()

from .e3_momentum import MomentumDiffusionEngine  # noqa: E402

RULE_ENGINES[("E3", "momentum-diffusion")] = MomentumDiffusionEngine()

from .e3_backprop import BackpropagationEngine  # noqa: E402

RULE_ENGINES[("E3", "backpropagation")] = BackpropagationEngine()

from .e5_onoff import OnOffAggregationEngine  # noqa: E402

RULE_ENGINES[("E5", "onoff-aggregation")] = OnOffAggregationEngine()

from .e4_viral import TargetCellViralEngine  # noqa: E402

RULE_ENGINES[("E4", "target-cell-viral")] = TargetCellViralEngine()

from .e4_memory import CollectiveMemoryEngine  # noqa: E402

RULE_ENGINES[("E4", "collective-memory")] = CollectiveMemoryEngine()

from .e4_adaptive import AdaptiveContactEngine  # noqa: E402

RULE_ENGINES[("E4", "adaptive-contact")] = AdaptiveContactEngine()

from .e4_chemotaxis import ChemotaxisEngine  # noqa: E402

RULE_ENGINES[("E4", "chemotaxis-aggregation")] = ChemotaxisEngine()

from .e4_crossdiff import CrossDiffusionEngine  # noqa: E402

RULE_ENGINES[("E4", "cross-diffusion")] = CrossDiffusionEngine()

from .e4_hitchhiking import HitchhikingEngine  # noqa: E402

RULE_ENGINES[("E4", "hitchhiking")] = HitchhikingEngine()

from .e4_coverage import CoverageControlEngine  # noqa: E402

RULE_ENGINES[("E4", "coverage-control")] = CoverageControlEngine()

from .e4_assimilation import BiasedAssimilationEngine  # noqa: E402

RULE_ENGINES[("E4", "biased-assimilation")] = BiasedAssimilationEngine()

from .e4_hipster import HipsterDelayEngine  # noqa: E402

RULE_ENGINES[("E4", "hipster-delay")] = HipsterDelayEngine()

from .e4_adaptosc import AdaptiveOscillatorEngine  # noqa: E402

RULE_ENGINES[("E4", "adaptive-oscillator")] = AdaptiveOscillatorEngine()

from .e4_inertialspin import InertialSpinEngine  # noqa: E402

RULE_ENGINES[("E4", "inertial-spin")] = InertialSpinEngine()

from .e4_adaptivedyn import AdaptiveDynamicsEngine  # noqa: E402

RULE_ENGINES[("E4", "adaptive-dynamics")] = AdaptiveDynamicsEngine()

from .e4_stefan import StefanIceEngine  # noqa: E402

RULE_ENGINES[("E4", "stefan-ice")] = StefanIceEngine()

from .e4_lca import LeakyAccumulatorEngine  # noqa: E402

RULE_ENGINES[("E4", "leaky-accumulator")] = LeakyAccumulatorEngine()

from .e4_stdp import StdpEngine  # noqa: E402

RULE_ENGINES[("E4", "stdp")] = StdpEngine()

from .e4_quorum import QuorumSensingEngine  # noqa: E402

RULE_ENGINES[("E4", "quorum-sensing")] = QuorumSensingEngine()

from .e4_som import SelfOrganizingMapEngine  # noqa: E402

RULE_ENGINES[("E4", "self-organizing-map")] = SelfOrganizingMapEngine()

from .e4_dynsyn import DynamicalSynapseEngine  # noqa: E402

RULE_ENGINES[("E4", "dynamical-synapses")] = DynamicalSynapseEngine()

from .e4_predcode import PredictiveCodingEngine  # noqa: E402

RULE_ENGINES[("E4", "predictive-coding")] = PredictiveCodingEngine()

from .e4_proofread import KineticProofreadingEngine  # noqa: E402

RULE_ENGINES[("E4", "kinetic-proofreading")] = KineticProofreadingEngine()

from .e4_auxin import AuxinTransportEngine  # noqa: E402

RULE_ENGINES[("E4", "auxin-transport")] = AuxinTransportEngine()

from .e4_idiotypic import IdiotypicNetworkEngine  # noqa: E402

RULE_ENGINES[("E4", "idiotypic-network")] = IdiotypicNetworkEngine()

from .e4_pcp import PlanarPolarityEngine  # noqa: E402

RULE_ENGINES[("E4", "planar-polarity")] = PlanarPolarityEngine()

from .e4_budworm import BudwormEngine  # noqa: E402

RULE_ENGINES[("E4", "budworm")] = BudwormEngine()

from .e4_collapse import ProgressiveCollapseEngine  # noqa: E402

RULE_ENGINES[("E4", "progressive-collapse")] = ProgressiveCollapseEngine()

from .e4_daisyworld import DaisyworldEngine  # noqa: E402

RULE_ENGINES[("E4", "daisyworld")] = DaisyworldEngine()

from .e4_bittorrent import BitTorrentEngine  # noqa: E402

RULE_ENGINES[("E4", "bittorrent")] = BitTorrentEngine()

from .e4_shells import ShellTurbulenceEngine  # noqa: E402

RULE_ENGINES[("E4", "shell-turbulence")] = ShellTurbulenceEngine()

from .e4_ponzi import PonziEngine  # noqa: E402

RULE_ENGINES[("E4", "ponzi")] = PonziEngine()

from .e4_seismicity import SeismicityEngine  # noqa: E402

RULE_ENGINES[("E4", "seismicity")] = SeismicityEngine()

from .e4_nca import NeuralCellularAutomatonEngine  # noqa: E402

RULE_ENGINES[("E4", "neural-cellular-automaton")] = NeuralCellularAutomatonEngine()

from .e4_metapopulation import RecurrentMobilityEngine  # noqa: E402

RULE_ENGINES[("E4", "recurrent-mobility")] = RecurrentMobilityEngine()

from .e4_core_periphery import CorePeripheryEngine  # noqa: E402

RULE_ENGINES[("E4", "core-periphery")] = CorePeripheryEngine()

from .e4_credit_cycles import CreditCyclesEngine  # noqa: E402

RULE_ENGINES[("E4", "credit-cycles")] = CreditCyclesEngine()

from .e4_traffic_gkt import TrafficGktEngine  # noqa: E402

RULE_ENGINES[("E4", "traffic-gkt")] = TrafficGktEngine()

from .e4_otc import OtcEngine  # noqa: E402

RULE_ENGINES[("E4", "otc-search")] = OtcEngine()

from .e4_hedging import HedgingFeedbackEngine  # noqa: E402

RULE_ENGINES[("E4", "hedging-feedback")] = HedgingFeedbackEngine()

from .e4_llob import LatentBookEngine  # noqa: E402

RULE_ENGINES[("E4", "latent-book")] = LatentBookEngine()

from .e10_radiation import RadiationEngine  # noqa: E402

RULE_ENGINES[("E10", "radiation")] = RadiationEngine()

from .e10_cliques import CliquePercolationEngine  # noqa: E402

RULE_ENGINES[("E10", "clique-percolation")] = CliquePercolationEngine()

from .e10_jigsaw import JigsawEngine  # noqa: E402

RULE_ENGINES[("E10", "jigsaw")] = JigsawEngine()

from .e10_observability import ObservabilityEngine  # noqa: E402

RULE_ENGINES[("E10", "observability")] = ObservabilityEngine()

from .e10_spp import ShortestPathPercolationEngine  # noqa: E402

RULE_ENGINES[("E10", "shortest-path-percolation")] = ShortestPathPercolationEngine()

from .e10_coloravoid import ColorAvoidingEngine  # noqa: E402

RULE_ENGINES[("E10", "color-avoiding")] = ColorAvoidingEngine()

from .e10_selfhealing import SelfHealingEngine  # noqa: E402

RULE_ENGINES[("E10", "self-healing")] = SelfHealingEngine()

from .e10_entanglement import EntanglementPercolationEngine  # noqa: E402

RULE_ENGINES[("E10", "entanglement-percolation")] = EntanglementPercolationEngine()

from .e10_adsorption import RandomAdsorptionEngine  # noqa: E402

RULE_ENGINES[("E10", "random-sequential-adsorption")] = RandomAdsorptionEngine()

from .e10_liquid import LiquidDemocracyEngine  # noqa: E402

RULE_ENGINES[("E10", "liquid-democracy")] = LiquidDemocracyEngine()

from .e10_ghs import DistributedMstEngine  # noqa: E402

RULE_ENGINES[("E10", "distributed-mst")] = DistributedMstEngine()

from .e7_coulomb import CoulombStressEngine  # noqa: E402

RULE_ENGINES[("E7", "coulomb-stress")] = CoulombStressEngine()

from .e7_elastoplastic import ElastoplasticEngine  # noqa: E402

RULE_ENGINES[("E7", "elastoplastic")] = ElastoplasticEngine()

from .e7_colliding import CollidingCascadesEngine  # noqa: E402

RULE_ENGINES[("E7", "colliding-cascades")] = CollidingCascadesEngine()

from .e6_urn import UrnTriggeringEngine  # noqa: E402

RULE_ENGINES[("E6", "urn-triggering")] = UrnTriggeringEngine()

from .e13_hughes import HughesCrowdEngine  # noqa: E402

RULE_ENGINES[("E13", "hughes-crowd")] = HughesCrowdEngine()

from .e13_graph_mfg import GraphMfgEngine  # noqa: E402

RULE_ENGINES[("E13", "graph-mfg")] = GraphMfgEngine()

from .e13_vertex import VertexModelEngine  # noqa: E402

RULE_ENGINES[("E13", "vertex-model")] = VertexModelEngine()

from .e6_election import WordOfMouthElectionEngine  # noqa: E402

RULE_ENGINES[("E6", "word-of-mouth-election")] = WordOfMouthElectionEngine()

from .e6_skill import SkillTransmissionEngine  # noqa: E402

RULE_ENGINES[("E6", "skill-transmission")] = SkillTransmissionEngine()

from .e6_threads import DiscussionThreadEngine  # noqa: E402

RULE_ENGINES[("E6", "discussion-thread")] = DiscussionThreadEngine()

from .e6_recruitment import RecursiveIncentiveEngine  # noqa: E402

RULE_ENGINES[("E6", "recursive-incentive")] = RecursiveIncentiveEngine()

from .e6_meme import MemeMutationEngine  # noqa: E402

RULE_ENGINES[("E6", "meme-mutation")] = MemeMutationEngine()

from .e6_wave import FitnessWaveEngine  # noqa: E402

RULE_ENGINES[("E6", "fitness-wave")] = FitnessWaveEngine()


from .e8_push_relabel import PushRelabelEngine  # noqa: E402

RULE_ENGINES[("E8", "push-relabel")] = PushRelabelEngine()

from .e8_pebbling import GraphPebblingEngine  # noqa: E402

RULE_ENGINES[("E8", "graph-pebbling")] = GraphPebblingEngine()

from .e11_bargaining import NetworkBargainingEngine  # noqa: E402

RULE_ENGINES[("E11", "network-bargaining")] = NetworkBargainingEngine()

from .e11_doom_loop import DoomLoopEngine  # noqa: E402

RULE_ENGINES[("E11", "doom-loop")] = DoomLoopEngine()

from .e8_risk_sharing import RiskSharingEngine  # noqa: E402
from .e11_cache_network import CacheNetworkEngine  # noqa: E402

RULE_ENGINES[("E11", "cache-network")] = CacheNetworkEngine()
RULE_ENGINES[("E8", "risk-sharing")] = RiskSharingEngine()

from .e9_ssr import SampleSpaceReducingEngine  # noqa: E402

RULE_ENGINES[("E9", "sample-space-reducing")] = SampleSpaceReducingEngine()

from .e9_arw import ActivatedRandomWalkEngine  # noqa: E402

RULE_ENGINES[("E9", "activated-random-walk")] = ActivatedRandomWalkEngine()

from .e9_container import ContainerMobilityEngine  # noqa: E402

RULE_ENGINES[("E9", "container-mobility")] = ContainerMobilityEngine()

from .e9_intermittent import IntermittentSearchEngine  # noqa: E402

RULE_ENGINES[("E9", "intermittent-search")] = IntermittentSearchEngine()

from .e12_fashion import FashionPreferenceEngine  # noqa: E402

RULE_ENGINES[("E12", "fashion-preference")] = FashionPreferenceEngine()

from .e12_exploration import NetworkExplorationEngine  # noqa: E402

RULE_ENGINES[("E12", "network-exploration")] = NetworkExplorationEngine()

from .e12_polarization import IssuePolarizationEngine  # noqa: E402

RULE_ENGINES[("E12", "issue-polarization")] = IssuePolarizationEngine()

from .e12_garbage_can import GarbageCanEngine  # noqa: E402

RULE_ENGINES[("E12", "garbage-can")] = GarbageCanEngine()

from .e12_mips import RunTumbleEngine  # noqa: E402

RULE_ENGINES[("E12", "run-and-tumble")] = RunTumbleEngine()

from .e12_recommender import RecommenderLoopEngine  # noqa: E402

RULE_ENGINES[("E12", "recommender-loop")] = RecommenderLoopEngine()

from .e12_model_collapse import ModelCollapseEngine  # noqa: E402

RULE_ENGINES[("E12", "model-collapse")] = ModelCollapseEngine()

from .e12_technology import TechnologyEvolutionEngine  # noqa: E402

RULE_ENGINES[("E12", "technology-evolution")] = TechnologyEvolutionEngine()

from .e9_work_stealing import WorkStealingEngine  # noqa: E402

RULE_ENGINES[("E9", "work-stealing")] = WorkStealingEngine()

from .e9_dtn import VehicularMessageEngine  # noqa: E402

RULE_ENGINES[("E9", "vehicular-message")] = VehicularMessageEngine()

from .e9_bucket_brigade import BucketBrigadeEngine  # noqa: E402

RULE_ENGINES[("E9", "bucket-brigade")] = BucketBrigadeEngine()

from .e9_retry_storm import RetryStormEngine  # noqa: E402

RULE_ENGINES[("E9", "retry-storm")] = RetryStormEngine()

from .e9_knowledge_hierarchy import KnowledgeHierarchyEngine  # noqa: E402

RULE_ENGINES[("E9", "knowledge-hierarchy")] = KnowledgeHierarchyEngine()

from .e9_blocking_network import BlockingNetworkEngine  # noqa: E402

RULE_ENGINES[("E9", "blocking-network")] = BlockingNetworkEngine()

from .e9_deflection_routing import DeflectionRoutingEngine  # noqa: E402

RULE_ENGINES[("E9", "deflection-routing")] = DeflectionRoutingEngine()

from .e9_frog import FrogEngine  # noqa: E402

RULE_ENGINES[("E9", "frog")] = FrogEngine()

from .e9_inclusion import InclusionEngine  # noqa: E402

RULE_ENGINES[("E9", "inclusion")] = InclusionEngine()

def engine_for(code: str, rule: object) -> Engine:
    """The implementation of engine ``code`` that executes ``rule``."""
    return RULE_ENGINES.get((code, getattr(rule, "kind", "")), ENGINES[code])


__all__ = ["ENGINES", "RULE_ENGINES", "STOP_REASONS", "BatchOutput", "Compiled", "Engine",
           "engine_for"]
