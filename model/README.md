# model/

Put GGUF weights here, for example the Qwen 0.8B BF16 GGUF. Git ignores everything in this folder except this README.

```sh
./build/release/bin/vanta-cli model/<file>.gguf
```

Re-run `cmake --preset release` after adding a model. Each `model/*.gguf` gets its own `ctest` that checks it parses.
