# Mandatory Lucid-Native Naming & Originality

Every architectural component, kernel, optimizer tier, memory mechanism, and user-facing label in this repository belongs to **Lucid Machines** / **Junkie** and must be named and described strictly in our own technical voice.

## 1. Own Our Mechanisms Directly
- Refer to Lucid Machines capabilities by their **Lucid-native names and mathematical mechanisms**:
  - *Layer Streaming* / *On-Demand CPU-RAM Offload* (never `AirLLM-style` or `ZeRO-3 style`)
  - *Auxiliary-Loss-Free Dynamic Bias Routing* / *Decoupled Affinity Selection* (never `DeepSeek-style` or `DeepSeek-V3 inspired`)
  - *In-Place Fused SwiGLU* (never `Unsloth/Liger style`)
  - *Sandwich Elastic Fixed-Point Looped Core* (`Prelude -> Looped Core -> Coda` with `JEV` / `CALM` halting — never `Ouro` or `Huginn`)
  - *3-Tier Hash Engram & Episodic Memory* and *Memory Residual Gate*
  - *Polysom CLI Status Header* (never `Claude-Code/Hermes-style`)

## 2. Ban Derivative Framing Everywhere
- Never write `"<ExternalPaper>-like"`, `"<ExternalPaper>-style"`, or `"<ExternalPaper>-inspired"` in source code, docstrings, comments, CLI flags/help strings, API labels, UI copy, commit messages, or design docs.
- Never bolt outside paper acronyms onto existing or new Lucid Machines mechanisms.

## 3. Legitimate External References Only
- External names are permitted **only** when technically required for third-party interoperability, attribution in a dedicated bibliography/references section, or reporting published external baselines:
  - Hugging Face model IDs and external checkpoint architecture detection (e.g., `lucid_machines/model/transmuter.py`, HF config inspectors in `lucid_machines/api/routes.py`)
  - Published baseline entries in benchmark tables/scripts
  - Formal citation lists in dedicated `References` sections of documentation
