# Monitoring Latent World States With Propositional Probes

## Sources

| Field | Value |
| :--- | :--- |
| Paper | [link](https://arxiv.org/abs/2406.19501) |
| Code | [jiahai-feng/prop-probes-iclr](https://github.com/jiahai-feng/prop-probes-iclr) |
| Commit | Not recorded |
| License | MIT |
| Activation cache | None in the HF bucket |
| Data / entry points | See Release Audit |

Registry: `data/upstream_repos.csv`.

The paper introduces compositional probes that decode propositions from
Tulu-2-13B activations. Layer-20 domain probes identify names, countries,
occupations, and foods; a Hessian-derived binding subspace at layer 15 binds
the detected values into propositions.

## Baseline Target

Reproduce the standard columns of Table 1 using the released probes and
Hessian: `synth`, paraphrased English `para`, and Spanish `trans`, evaluated
with exact match and Jaccard.

## Release Audit

| Item                              | State                                                                   |
| :-------------------------------- | :---------------------------------------------------------------------- |
| Tulu-2-13B                        | Released code loads`allenai/tulu-2-13b`; revision is not pinned       |
| Domain probes                     | Released for Tulu and Llama                                             |
| Hessian binding subspace          | Released for Tulu and Llama                                             |
| Proposition labels and`synth`   | Deterministically regenerable from the released template and prompt IDs |
| Exact`para` and `trans` texts | Not released                                                            |
| Evaluation configs                | Generated interactively by a notebook; not committed                    |
| Environment                       | Torch 2.1.0, Transformers 4.35.2, custom bundled TransformerLens        |
| Paper compute                     | At most four A100 80GB; Hessian about five hours                        |

## Current Verdict

**Exact baseline blocked by missing evaluation texts.** We checked
all remote refs, the complete Git history, the authors' public repositories,
the arXiv source bundle, Hugging Face, and the official Drive archive. The
labels can be regenerated exactly, but the GPT-3.5-generated `para` and
`trans` texts that determine the reported scores are unavailable. A new
generation would be a different evaluation set, so no GPU run was launched.
