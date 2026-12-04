# Hakua integration

The optional ledger integration uses revision-aware identities, scoped correction, withdrawal and sleep. The reference implementation ran against Hakua source revision `3afe3e8369c222d5eaae788b63681f68d6252690`. To build its required Python source using a public checkout, clone the repository into a separate directory and apply the included source patch from this Memory45 checkout:

```sh
git clone https://github.com/zapabob/hakua-memory.git local/hakua-memory
git -C local/hakua-memory switch --detach 2908c6b973dcac1048c1973426dc17ffb7b25d45
git -C local/hakua-memory apply ../../integrations/hakua/portable-memory.patch
python -m pip install ./local/hakua-memory
```

Run this setup once in a fresh clone. The patch covers only the Python source under `src/hakua_memory`. Hakua is [Apache-2.0](LICENSE). Point the Memory45 integration at an explicit ledger and an explicit bindings file. Each approved person or synthetic character uses a separate identity UUID. `--sleep` changes the selected episodes in the ledger.
