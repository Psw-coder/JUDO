import json, sys
from pathlib import Path
from safetensors import safe_open

root=Path(sys.argv[1])
state=json.loads((root/"trainer_state.json").read_text())
assert state["global_step"] > 0 and state["global_step"] == state["max_steps"], state
weights=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
for filename in sorted(set(weights.values())):
    with safe_open(root/filename,framework="pt",device="cpu") as f:
        assert set(f.keys()) == {k for k, v in weights.items() if v==filename}
assert (root/"config.json").is_file() and (root/"tokenizer_config.json").is_file()
print(root.name, "verified",state["global_step"], "steps and",len(weights),"tensors",flush=True)

