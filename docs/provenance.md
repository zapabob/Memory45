# Sources and evaluation

The native model uses the published Inkling‑2‑Mini configuration and tokenizer. Its reduced-width language model keeps the 24-block layout and the original recurrent interval. The 2-layer compact vision tower maps 16 × 16 RGB input to four image tokens before recurrent language inference. Training updated the vision tower, the message gate in language block 17, and five vocabulary rows. Model weights and tokenizer assets are separate downloads from the source code in this repository.

| Component | Revision or SHA‑256 |
|---|---|
| Thinking Machines Lab Inkling‑2‑Mini configuration and tokenizer | [fcd43a42](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) |
| Distillation teacher, Abiray Inkling‑2‑Mini Unbound Uncensored IQ3_S | [f13ee549](https://huggingface.co/Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF/tree/f13ee5490a117e52a49150d8c017bc5f8011d126), file `777066c24b4a97701d3db1fd06e1555613c7ff59a7948023bfea157de04ca8f1` |
| Trained native VLT checkpoint | `350474c36d232f3b8c5530aa1cf0e1d292ac1e3c30f2166528fdb12f1611bbf3` |
| Source of the compact VLT and training recipe | `zapabob/inkling2-os` local revision `605b2ecc7a95205f2e2bd422e581115ac37df015`, MIT |
| Optional Hakua ledger | [public base](https://github.com/zapabob/hakua-memory/tree/2908c6b973dcac1048c1973426dc17ffb7b25d45) plus the [included source patch](../integrations/hakua/portable-memory.patch), Apache‑2.0 |
| Tested llama.cpp source base | [33aeb17f](https://github.com/ggml-org/llama.cpp/tree/33aeb17f85869279e3821f746bc645357139bc2c), local Inkling/mtmd-capable build |

The language model started from random parameters and was distilled on 93 bilingual final-answer examples. The vision stage used 16 synthetic image/question combinations. The independently frozen follow-up visual test contained four other questions and four new PNGs. Exact colour plus end-of-generation was required. When the image changed, the model had to identify the new colour from its own vocabulary. The two colours within a pair shared their texture. [Invocation counts](../evaluation/graph-trace.json) · [Outputs and image hashes](../evaluation/visual-confirmation.json)

The memory study used synthetic identities. Twelve independently generated identities formed the unit of analysis, with translated questions evaluated together. In the first whole-question comparison the native reader passed 0/12 identities and the local MemT reader passed 12/12. Two-sided exact McNemar p = 0.00048828125. A new study used explicitly registered aliases, two registered codes and an unknown identity per case. Each reader passed all six questions for all 12 identities. The matched test gave p = 1. Neither study compares visual perception with the original research MemT model. [First study](../evaluation/paired-whole-question.json) · [Registered-alias study](../evaluation/paired-aliases.json)

For external GGUF chat, the VLT lookup feeds a selected value or an abstention to the target. The native visual model ran on CPU. The stock LoRA studies also ran on CPU and used a separately installed compatible llama-server. The standalone output-head LoRA study used the same 34 prompts per experimental arm. In the final withdrawal state, the control-sensitive fit emitted a recorded string on 3/18 unrelated prompts, retained 4/6 cue answers, and scored 0/6 on unseen paraphrases with a retained answer. Ordinary questions and actual memory retrieval have separate scores. [LoRA results](../evaluation/standard-lora.json)
