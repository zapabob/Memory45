# Attribution

Thinking Machines Lab developed the Inkling-2-Mini architecture, tokenizer and chat template (Hugging Face revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9). This compact language model began from random weights and trained on 93 local bilingual examples with reviewed teacher answers. Its teacher was Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF, revision f13ee5490a117e52a49150d8c017bc5f8011d126, IQ3_S file SHA-256 777066c24b4a97701d3db1fd06e1555613c7ff59a7948023bfea157de04ca8f1. The teacher credits Thinking Machines Lab, nokeepai and ISTA-DASLab.

The compact native visual model jointly fitted its vision tower and language loop on 16 synthetic colour examples. The persona uses synthetic bilingual records. The project owner selected Apache-2.0 for these weights. The tokenizer and template are embedded in the model. The local llama.cpp binary is separately installed. The native training, conversion and writer code are separate development dependencies.
