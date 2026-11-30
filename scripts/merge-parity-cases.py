"""Add one interface's freshly recorded parity cases to the vendored fixtures, leaving the rest.

`yapocis-tools bundle --parity` rewrites every case of a device (and .npz files carry
timestamps), so to add an interface record it alone into a scratch directory:

    yapocis-tools bundle --out SCRATCH --interfaces colorspace --parity metal,ocl

then merge:  python3 scripts/merge-parity-cases.py SCRATCH crates/yapocis/bundle colorspace

For each <backend>/<device> under SCRATCH/parity that the bundle also has, the interface's old
cases and files are dropped, the new files copied, and the new cases put after the cases of the
interface that precedes it in the manifest.
"""
import json, os, shutil, sys

scratch, bundle, name = sys.argv[1:4]
order = [i["id"] for i in json.load(open(os.path.join(bundle, "manifest.json")))["interfaces"]]
for backend in sorted(os.listdir(os.path.join(scratch, "parity"))):
    if backend == "lib":
        continue
    for device in sorted(os.listdir(os.path.join(scratch, "parity", backend))):
        src = os.path.join(scratch, "parity", backend, device)
        dst = os.path.join(bundle, "parity", backend, device)
        if not os.path.isdir(dst):
            print(f"{backend}/{device}: not in the bundle, skipped")
            continue
        new = json.load(open(os.path.join(src, "index.json")))
        path = os.path.join(dst, "index.json")
        index = json.load(open(path))
        for key in ("backend", "device", "seed", "rtol", "atol"):
            assert index[key] == new[key], (key, index[key], new[key])
        for case in index["cases"]:
            if case["interface"] == name:
                os.remove(os.path.join(dst, case["file"]))
        cases = [c for c in index["cases"] if c["interface"] != name]
        fresh = [c for c in new["cases"] if c["interface"] == name]
        for case in fresh:
            shutil.copyfile(os.path.join(src, case["file"]), os.path.join(dst, case["file"]))
        rank = {iface: i for i, iface in enumerate(order)}
        at = sum(1 for c in cases if rank.get(c["interface"], len(order)) < rank[name])
        index["cases"] = cases[:at] + fresh + cases[at:]
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(index, f, indent=1)
            f.write("\n")
        print(f"{backend}/{device}: {len(fresh)} {name} cases, {len(index['cases'])} in all")
