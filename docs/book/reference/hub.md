# vibehash hub

Look at a Hugging Face model before you use it.

- [`vibehash hub check`](#vibehash-hub-check): audit a Hugging Face model repo without running anything in it: pickles, remote code, NumPy object arrays, safetensors headers, checksums and pinning

## vibehash hub check

Audit a Hugging Face model repo without running anything in it: pickles, remote code, NumPy object arrays, safetensors headers, checksums and pinning.

```
vibehash hub check [-h] [--json] [--strict] [--max-pickle-mb MB] model
```

Arguments:

- `model`: org/name, org/name@revision, or the model's huggingface.co address.

Flags:

- `--json`: machine-readable output.
- `--strict`: exit 1 on warnings too, not only on failures.
- `--max-pickle-mb MB`: read at most this much of each pickle; the rest is reported as unchecked (default 64).

Examples:

```bash
vibehash hub check VibeHash/laya-ledgar
vibehash hub check org/model@main --json --strict
```
