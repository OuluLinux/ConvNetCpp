# Era demos roadmap — covering the Transformer → 2026 span

The collection's known missing era coverage is everything after the 2017
Transformer paper. Instead of piling more option flags onto MiniTransformer,
each post-transformer technique gets its **own demo program** whose screen
visualizes what the technique actually changes. Timeline reference:
<https://museumofmodernai.art/#s=0> (June 2017 → December 2026 architecture
timeline; hall numbers below refer to it).

Decided 2027-01-01. One concept per example, distinct visual grammar per
example.

## Lineup

| Demo | Era technique (timeline refs) | What the screen shows | Status |
|---|---|---|---|
| **AttentionBands** | Sliding-window attention — Mistral 7B (Hall 2, Sep 2023), Gemma 3, gpt-oss | causal heatmap ∩ distance band; band-width slider live; receptive-field compare | **landed 2027-01-01** — `examples/AttentionBands`, streaming generation + speed slider included |
| **HeadShare** | Multi-head QA compressions — MQA/GQA (Llama 3, Gemma 3/4), MLA lineage (DeepSeek-V2→V3) | head-topology diagram: Q heads fanning into shared K/V groups; per-group attention grids | planned |
| **RouterMoE** | Mixture-of-experts FFNs — Mixtral 8x7B (Hall 3, Dec 2023) onward | per-token router chips lighting up experts; router-probability bars; load-balance gauge over training | **landed 2027-01-02** — `examples/RouterMoE`, top-2 of 8 experts + Switch aux loss; total-vs-active nameplate |
| **StateScan** | Linear/recurrent blocks — Mamba 2 (Hall 4), DeltaNet (Qwen3-Next), KDA (Kimi Linear), xLSTM | rolling state-norm scan instead of an attention matrix; sequence-length scaling readout | planned |
| **ChatAgent** | Completion → chat → agents — instruct/chat templates (2022+) and tool-use loops | two-pane transcript; template toggle (raw completion vs chat-formatted); mini agent loop where the harness parses/executes/feeds back the model's pseudo tool-calls | planned |

The ChatAgent demo carries the era narrative explicitly: plain text completion
later changed to chat-style generation, and that in turn led to agent-based
pair programming — a harness wrapping an observation loop around the model.
Each demo's `docs/index.md` gallery caption gets one sentence placing it on
the timeline.

## Shared conventions (apply to every demo)

- **Data layer reused unchanged**: `TokenizeToyCorpus`, `GetMiniTransformerCorpus()`
  with `$…_CORPUS` override → repo-root `corpus.txt` → embedded default
  resolution; committed runner scripts in `bin/run-<Demo>.sh`.
- **Math is copied per example, not linked** (the `RefNet.{h,cpp}` precedent):
  each demo owns its core file(s) and diverges deliberately — that divergence
  *is* the feature. Upstream MiniNet fixes must be ported by hand.
- **Widget extraction deferred**: TokenPane / StageInspector / control-column
  patterns are duplicated until two demos prove they need the identical
  version; only then extract a shared package. (Keeps every example
  independently buildable while uppbuilder/BazaarCore migration settles.)
- **Every demo ships a headless self-test** (train → loss collapse → sampler
  recall, nonzero exit on failure) plus the `MINITRANSFORMER_SELFTEST`-style
  env hook, and keeps train/use separated in both GUI and headless paths.
- Toy-design rules apply throughout: simple yet complete, dataset a plain
  viewable/editable file, tokens viewable in-program.

## Notes

- MiniTransformer itself stays the 2017-era baseline (vanilla single-head MHA,
  learned absolute positions); its existing ablation/improvement flags are
  untouched by this roadmap.
- Small dense models on the timeline sometimes revert to plain MHA at small
  scale (Ouro 2.6B, Olmicro 2.7B) — worth a sentence in the eventual docs:
  the fancy machinery only pays above a certain scale, and these toys live
  below it by design; the point is visualization, not competitiveness.