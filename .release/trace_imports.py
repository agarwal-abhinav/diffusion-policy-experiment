#!/usr/bin/env python3
"""AST import-trace: find which diffusion_policy/* modules are reachable from
train.py + the config/iros _target_ seeds (plus the robomimic eval entry points)."""
import ast, os, sys
from collections import deque

ROOT = "/home/abhinav/RLG_new/diffusion-policy-experiment"
PKG = "diffusion_policy"

# --- seeds: config/iros targets (module part only) ---
seed_modules = set()
for line in sys.stdin.read().splitlines():
    line = line.strip()
    if not line:
        continue
    # strip trailing ClassName -> module
    parts = line.split(".")
    seed_modules.add(".".join(parts[:-1]))

# also seed from the entry-point python files we KEEP at root
ENTRY_FILES = ["train.py", "eval.py", "run_robomimic_eval.py",
               "scripts/verify_longsquare_robodiff.py"]

def mod_to_file(mod):
    """diffusion_policy.policy.foo -> abs path to .py or package __init__."""
    rel = mod.replace(".", "/")
    cand = os.path.join(ROOT, rel + ".py")
    if os.path.isfile(cand):
        return cand
    initp = os.path.join(ROOT, rel, "__init__.py")
    if os.path.isfile(initp):
        return initp
    return None

def file_to_mod(path):
    rel = os.path.relpath(path, ROOT)
    if rel.endswith("/__init__.py"):
        rel = rel[:-len("/__init__.py")]
    elif rel.endswith(".py"):
        rel = rel[:-3]
    return rel.replace("/", ".")

def resolve_relative(cur_mod, node):
    """Resolve 'from . import x' / 'from ..a import b' to absolute module bases."""
    level = node.level
    base_parts = cur_mod.split(".")
    if level > len(base_parts):
        return []
    # package of cur module: drop `level-1` trailing if it's a module (not pkg)
    # Treat cur_mod's parent package as base for level=1
    pkg_parts = base_parts[:-1] if mod_to_file(cur_mod) and not mod_to_file(cur_mod).endswith("__init__.py") else base_parts
    base = pkg_parts[: len(pkg_parts) - (level - 1)]
    mod = node.module
    full = ".".join(base + (mod.split(".") if mod else []))
    return [full]

def extract_dp_imports(path, cur_mod):
    out = set()
    try:
        tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    except Exception as e:
        print(f"  !! parse error {path}: {e}", file=sys.stderr)
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                if n.name.startswith(PKG):
                    out.add(n.name)
        elif isinstance(node, ast.ImportFrom):
            mods = []
            if node.level and node.level > 0:
                mods = resolve_relative(cur_mod, node)
            elif node.module and node.module.startswith(PKG):
                mods = [node.module]
            for m in mods:
                if not m.startswith(PKG):
                    continue
                out.add(m)
                # also try module.name for `from pkg.sub import name` where name is a submodule
                for n in node.names:
                    out.add(m + "." + n.name)
    return out

# BFS
reached_files = set()
queue = deque()

for ef in ENTRY_FILES:
    p = os.path.join(ROOT, ef)
    if os.path.isfile(p):
        reached_files.add(p)
        queue.append((p, file_to_mod(p) if ef.startswith(("diffusion_policy",)) else "__root__"))

for m in seed_modules:
    f = mod_to_file(m)
    if f:
        if f not in reached_files:
            reached_files.add(f)
            queue.append((f, file_to_mod(f)))
    else:
        print(f"  !! seed module not found on disk: {m}", file=sys.stderr)

while queue:
    path, cur_mod = queue.popleft()
    for mod in extract_dp_imports(path, cur_mod):
        f = mod_to_file(mod)
        if f and f not in reached_files:
            reached_files.add(f)
            queue.append((f, file_to_mod(f)))

# All diffusion_policy/*.py on disk
all_dp = set()
for dirpath, _, files in os.walk(os.path.join(ROOT, PKG)):
    if "__pycache__" in dirpath:
        continue
    for fn in files:
        if fn.endswith(".py"):
            all_dp.add(os.path.join(dirpath, fn))

reached_dp = {f for f in reached_files if f.startswith(os.path.join(ROOT, PKG))}
unreached_dp = sorted(all_dp - reached_dp)

def rel(p):
    return os.path.relpath(p, ROOT)

print("=" * 70)
print(f"diffusion_policy .py files total : {len(all_dp)}")
print(f"REACHED (keep)                   : {len(reached_dp)}")
print(f"UNREACHED (remove candidates)    : {len(unreached_dp)}")
print("=" * 70)

# Break down by subdir for the interesting categories
def by_subdir(files, sub):
    return sorted(rel(f) for f in files if f"/{PKG}/{sub}/" in f)

for sub in ["workspace", "policy", "dataset", "env_runner"]:
    r = by_subdir(reached_dp, sub)
    u = by_subdir(unreached_dp if isinstance(unreached_dp, set) else set(unreached_dp), sub)
    print(f"\n### {sub}/  (keep {len(r)} / remove {len(u)})")
    print("  KEEP:")
    for x in r: print("    +", x)
    print("  REMOVE:")
    for x in u: print("    -", x)

print("\n\n### FULL UNREACHED LIST (all subdirs) ###")
for x in unreached_dp:
    print("  -", rel(x))
