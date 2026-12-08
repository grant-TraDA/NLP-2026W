"""Step 11: aggregate measured runtime/memory of all stages into results/runtime/runtime_memory.{json,csv}."""

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

from emnlp_audit import paths
from emnlp_audit.runtime import aggregate


def main():
    out = aggregate()
    hw = out["hardware"]
    print(f"Hardware: {hw['cpu_model']}, {hw['logical_cores']} logical cores, {hw['ram_gb']} GB RAM, {hw['os']}, "
          f"Python {hw['python']}")
    if out.get("n_distinct_machines", 1) > 1:
        print(f"[NOTE] the log mixes records from {out['n_distinct_machines']} machines; see cpu_model per row in "
              "runtime_memory.csv (e.g. the authors' records plus yours).")
    print(f"{'stage':<14}{'split':<12}{'run':<44}{'n':>6}{'wall s':>9}{'cpu s':>8}{'peak MB':>9}")
    for r in out["stages"]:
        split = str(r.get("split", ""))
        print(f"{r['stage']:<14}{(split if len(split) < 12 else 'all'):<12}{str(r.get('run_id', ''))[:43]:<44}"
              f"{str(r.get('n_items') or ''):>6}{r['wall_time_sec']:>9.1f}{r['cpu_time_sec']:>8.1f}"
              f"{r['peak_rss_mb']:>9.1f}")
    print(f"-> {paths.RUNTIME_DIR / 'runtime_memory.json'}")


if __name__ == "__main__":
    main()
