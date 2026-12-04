# Refit a compact Memory45 adapter on your own machine

This command fits an output-head LoRA for the specific compact.gguf and mmproj-f16.gguf supplied in this kit. It uses a locally installed llama-server for feature extraction, with CPU-only inference on 127.0.0.1. It was tested with Python 3.12, CPU PyTorch, NumPy, Pillow and the llama.cpp GGUF Python package. The tested versions are listed in requirements.txt. For an offline installation, bring the appropriate platform wheels and install them with `python -m pip install --no-index --find-links WHEELHOUSE -r writer/requirements.txt`. Obtain the matching gguf-py wheel from llama.cpp commit 33aeb17f85869279e3821f746bc645357139bc2c. An existing checkout at this revision can supply the wheel with `python -m pip wheel --no-deps /path/to/llama.cpp/gguf-py -w WHEELHOUSE`. Install llama-server separately with mtmd and Inkling2Loop support. The numerical libraries, runtime and Python environment are separate from the 45 MB model kit.

Give each persona a UUID. Each UTF-8 profile describes the **entire current set of approved examples**. Supply final answers in the desired language. Use null for questions whose original behaviour should be preserved, including ordinary text, visual attributes and plausible unrelated queries. For an image, place a local PNG or JPEG beside the profile or in a subdirectory, then supply its relative path in the image field. Images are converted to 16 × 16 RGB. The bundled example is synthetic.

```json
{
  "schema": "memory45.approved-profile.v1",
  "identity": "80e14371-37ac-4fcf-a98b-f93a72eda98f",
  "examples": [
    {"approved":true,"language":"en","question":"What is your name?","answer":"Mira"},
    {"approved":true,"language":"ja","question":"あなたの名前は？","answer":"ミラ"},
    {"approved":true,"language":"en","question":"What colour is this card?","image":"card.png","answer":null},
    {"approved":true,"language":"ja","question":"この札の形は？","image":"card.png","answer":null}
  ]
}
```

From this source checkout, point `--kit` at the separate matching model kit and choose an existing writable output directory.

```text
python -B writer/refit.py --kit PATH_TO_KIT --server /path/to/llama-server --profile local/persona/lora-profile.json --out /path/to/outputs/persona-r1.gguf
llama-server -m PATH_TO_KIT/compact.gguf --mmproj PATH_TO_KIT/mmproj-f16.gguf --lora /path/to/outputs/persona-r1.gguf --device none -ngl 0 --no-mmproj-offload --cache-type-k f16 --cache-type-v f16 -fa off -c 256 -t 1 -tb 1 --host 127.0.0.1
```

On Windows use the path to llama-server.exe. Use one active adapter for a given identity. The default recall objective prioritises correct registered answers. To try the neutral-subspace objective that produced the guarded research candidate, pass `--mode guarded`. Both learn real output.weight factors. Exact results depend on the profile, available guard examples, and the runtime.

For a correction, change the answer and rebuild the complete profile to a fresh output path. For a withdrawal, remove every positive example for the withdrawn fact; its former questions can become null-answer controls. Keep the UUID and supply `--previous /path/to/outputs/persona-r1.gguf` if you want the prior adapter's responses on neutral inputs included in training. A profile containing only neutral examples, or an empty examples array, writes a zero-update adapter. The writer never overwrites an existing file. It outputs a JSON receipt on success. Question and answer text are not embedded as GGUF metadata. The weights can still reveal their contents. Retained prior adapters keep their original behaviour.

The fitting limit is 256 examples, 192 question tokens and 32 answer tokens. Image-conditioned questions must have a token boundary before the answer when rendered by this backend. Punctuation or a newline at the end of a question can establish that boundary. The tool reports a clear error if the boundary merges. Runtime scratch space and locally retained old revisions are separate from the size of the deployable kit. For an output outside the kit, the receipt counts the kit with the supplied example head replaced, plus the specified previous adapter if present. For an output inside the kit, it counts all coexisting files. Test unfamiliar questions, unintended disclosures and both languages before choosing a revision.
