import re

def sub(path, old, new, count=1):
    s = open(path).read()
    assert s.count(old) >= 1, f"{path}: pattern not found: {old!r}"
    open(path, "w").write(s.replace(old, new, count))

# 1) pack.py never saved fly_pos.npy, which vqvae.py needs when --fly_w > 0
with open("pack.py", "a") as f:
    f.write('''
fly = np.full((len(files), first["fly_pos"].shape[0], 2, 2), np.nan, np.float32)
for i, path in enumerate(files):
    p = np.load(path)["fly_pos"]
    fly[i, :, : p.shape[1]] = p
np.save(f"{a.out}/fly_pos.npy", fly)
''')

# 2) multi-GPU (DDP) world-model training, fp16 for T4
sub("dynamics_rope.py", "    def forward_seq(",
    "    def forward(self, *args):\n        return self.forward_seq(*args)\n\n    def forward_seq(")

t = "train_rope.py"
sub(t, "import argparse\n", "import argparse\nimport datetime\n")
sub(t, "import torch\n", "import torch\nimport torch.distributed as dist\nfrom torch.nn.parallel import DistributedDataParallel as DDP\n")
sub(t, 'torch.autocast("cuda", dtype=torch.bfloat16)', 'torch.autocast("cuda", dtype=torch.float16)')
sub(t, '    a.rope = True\n', '''    a.rope = True
    ddp = "LOCAL_RANK" in os.environ
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if ddp:
        if DEVICE == "cuda":
            torch.cuda.set_device(local)
        dist.init_process_group(
            "nccl" if DEVICE == "cuda" else "gloo",
            timeout=datetime.timedelta(hours=1),  # rank 1 waits during snapshots
        )
''')
sub(t, "manual_seed(0)", "manual_seed(rank)")  # each GPU samples different data
sub(t, "    t0 = time.time()\n", '''    net = DDP(model, device_ids=[local] if DEVICE == "cuda" else None) if ddp else model
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    t0 = time.time()
''')
sub(t, "    if first == 1:\n        progress.snapshot", "    if first == 1 and rank == 0:\n        progress.snapshot")
sub(t, "logits = model.forward_seq(\n                inp, fa, times, anchor, a_time\n            ).float()",
       "logits = net(inp, fa, times, anchor, a_time).float()")
sub(t, "        loss.backward()\n        torch.nn.utils", "        scaler.scale(loss).backward()\n        scaler.unscale_(opt)\n        torch.nn.utils")
sub(t, "        opt.step()\n", "        scaler.step(opt)\n        scaler.update()\n")
sub(t, "if step % 500 == 0 or step == a.steps:", "if rank == 0 and (step % 500 == 0 or step == a.steps):")
sub(t, "if step % a.snapshot_every == 0 or step == a.steps:", "if rank == 0 and (step % a.snapshot_every == 0 or step == a.steps):")
s = open(t).read()
s = s.replace('\n\nif __name__ == "__main__":', '\n    if ddp:\n        dist.destroy_process_group()\n\n\nif __name__ == "__main__":')
open(t, "w").write(s)
print("patched")

# 3) tokenizing 16 episodes of 257 frames at once can run out of memory: chunk it
sub("tokenize_frames.py", "ids = model.encode(VQVAE.to_input(x.flatten(0, 1)))",
    "ids = torch.cat([model.encode(VQVAE.to_input(c)) for c in x.flatten(0, 1).split(512)])")
print("patched tokenizer")

# 4) same DDP + fp16 changes for the first stage, which trains on its own predictions
d = "train_dynamics.py"
s = open(d).read()
def rep(old, new):
    global s
    assert old in s, f"{d}: pattern not found: {old!r}"
    s = s.replace(old, new)

rep("import argparse\n", "import argparse\nimport datetime\n")
rep("import torch\n", "import torch\nimport torch.distributed as dist\nfrom torch.nn.parallel import DistributedDataParallel as DDP\n")
rep('torch.autocast("cuda", dtype=torch.bfloat16)', 'torch.autocast("cuda", dtype=torch.float16)')
rep('    os.makedirs(a.out, exist_ok=True)\n', '''    os.makedirs(a.out, exist_ok=True)
    ddp = "LOCAL_RANK" in os.environ
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if ddp:
        if DEVICE == "cuda":
            torch.cuda.set_device(local)
        dist.init_process_group(
            "nccl" if DEVICE == "cuda" else "gloo",
            timeout=datetime.timedelta(hours=1),
        )
''')
rep("manual_seed(0)", "manual_seed(rank)")
rep("    t0 = time.time()\n", '''    net = DDP(model, device_ids=[local] if DEVICE == "cuda" else None) if ddp else model
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    t0 = time.time()
''')
rep("    if first == 1:\n        progress.snapshot", "    if first == 1 and rank == 0:\n        progress.snapshot")
rep("logits = model(\n                    corrupt_context", "logits = net(\n                    corrupt_context")
rep("loss.backward()\n", "scaler.scale(loss).backward()\n            scaler.unscale_(opt)\n")
rep("opt.step()\n", "scaler.step(opt)\n            scaler.update()\n")
rep("if step % 500 == 0 or step == a.steps:", "if rank == 0 and (step % 500 == 0 or step == a.steps):")
rep("if step % a.snapshot_every == 0 or step == a.steps:", "if rank == 0 and (step % a.snapshot_every == 0 or step == a.steps):")
rep('\n\nif __name__ == "__main__":', '\n    if ddp:\n        dist.destroy_process_group()\n\n\nif __name__ == "__main__":')
# forward() is now the sequence forward in the RoPE model only; this model keeps its own
open(d, "w").write(s)
print("patched stage 1")
