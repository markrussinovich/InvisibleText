"""LENGTHGEN gen-cell canary validation (counts only; coordinator 10-01).
Flags any budget x arm output set with degenerate-generation signatures:
nonempty fraction < 0.9 or distinct-output ratio < 0.3."""
import glob, json, sys
flags = 0
for f in sorted(glob.glob("results/gemma3_lg_gen*_*.json*")):
    outs = []
    for l in open(f):
        try: outs.append((json.loads(l).get("output") or "").strip())
        except Exception: pass
    if not outs:
        print(f"{f.split('/')[-1]} EMPTY_FILE"); flags += 1; continue
    ne = sum(1 for o in outs if o)
    dr = len(set(outs)) / len(outs)
    bad = (ne / len(outs) < 0.9) or (dr < 0.3)
    print(f"{f.split('/')[-1]} n={len(outs)} nonempty={ne} distinct_ratio={dr:.2f} "
          f"{'SUSPECT' if bad else 'ok'}")
    flags += bad
print(f"LG_GENVALIDATE {'FLAGS=' + str(flags) if flags else 'ALL_OK'}")
sys.exit(0)
