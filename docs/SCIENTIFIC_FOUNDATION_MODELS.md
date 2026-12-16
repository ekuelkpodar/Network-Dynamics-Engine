# Scientific foundation models in USDE

Status: **proposed**. Nothing in this document is built. No model weights or datasets
were downloaded for it, and none may be without the owner's approval.

## What a foundation-model adapter would be

A capability-catalogue entry (D34 "Scientific foundation model adapters", D35
"Network-dynamics foundation model") that wraps a pretrained model behind the same
`DiscoveryEngine` interface as every other engine. Each adapter declares the data kinds
it accepts in `data_kinds` and **refuses** every other kind through its compatibility
check, with the reason. An adapter's output is a candidate (forecast, field, or
equation), never a verified UNDE model.

## Walrus (Polymathic AI)

Walrus is a pretrained model of **continuum dynamics**: physical fields (velocity,
density, pressure, temperature and similar) sampled on **regular spatial grids** over
time, in the format of Polymathic AI's *The Well* collection of simulation datasets.

Consequences for USDE:

* It applies to **spatiotemporal grids only**. It does not apply to tables, to event
  sequences, to node time series on a network, or to graphs. UNDE's state lives on
  network nodes and edges; even a UNDE model run on a lattice graph produces
  node-indexed series, not a continuum field in The Well's format, and would need an
  explicit, tested conversion before an adapter could accept it.
* A future adapter would declare `data_kinds=["spatiotemporal-grid"]`. That data kind
  does not exist in `usde.schemas.DataKind` yet; adding it is part of the adapter work,
  together with an ingestion reader for The Well's file layout.
* The adapter would refuse tabular, time-series, event and network data with a message
  saying that Walrus models continuum fields on grids.
* It would not be offered as a route to network discovery. Network tasks are mapped in
  [NETWORK_DISCOVERY.md](NETWORK_DISCOVERY.md); the network-dynamics foundation model
  (D35, an ND2-style model) is a separate research track in
  [USDE_ROADMAP.md](USDE_ROADMAP.md).

## Before any adapter is built

The track "scientific foundation models" in [USDE_ROADMAP.md](USDE_ROADMAP.md) sets the
question, pilot, baseline, compute cap and go/no-go decision. The licence of the
weights and of the training data must be checked on the publisher's page, and the
download approved, before any code fetches them.
