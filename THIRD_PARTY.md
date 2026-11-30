# Third-party attribution

## Gensyn OPEN-1B-SFT

Pinned source: https://huggingface.co/Gensyn/open-1b-sft/tree/f478f330f171dc5fa30bb772e48c1b9e7507ddc2

The upstream model card declares Apache License 2.0. The copied configuration, tokenizer, template, model source and card in `research/residual-open1b/upstream-source/` are preserved without modification. The base checkpoint is not distributed here. Retained source notices apply; a copy of the Apache license is in `licenses/Apache-2.0.txt`.

`residual_open1b/verified_base.py` and the reference harness implement or adapt the pinned model's computation. Any portions derived from upstream remain subject to its Apache terms. Research adapters depend on the upstream checkpoint and are not independent replacement model distributions. The manuscript describes local implementation and arithmetic differences.

## AllenAI ARC

Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick and Oyvind Tafjord. *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge* (2018). https://arxiv.org/abs/1803.05457

Dataset source: https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453

The pinned dataset card declares Creative Commons Attribution-ShareAlike 4.0 International: https://creativecommons.org/licenses/by-sa/4.0/ . Full legal terms: https://creativecommons.org/licenses/by-sa/4.0/legalcode.en . These terms apply to the redistributed ARC content and adaptations of it, including ARC prompt text embedded in evidence, not to unrelated original code.

Study adaptations select subsets, format questions and choices as prompts, construct answer aliases, separate visible/evaluator fields, and add IDs and scoring metadata. Dataset manifests record source revision, sampling seeds, exclusions and hashes. Archived data-v1/v2 folders preserve intermediate protocol versions. The final analysis uses data-v3. No endorsement by AllenAI, Gensyn or the original authors is asserted.

## Cited research

Related-work references are in `research/residual-open1b/manuscript/references.bib`. Citation does not imply incorporation of another project's code or a claim to its results.
