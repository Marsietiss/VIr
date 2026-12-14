"""OWN-LEADS-1 B: the LARP_* environment a play launch sets, one KEY=VALUE a line.

Usage: python -I play_env.py <set-file> <launch-vir.ps1>
<set-file>: the play launcher's `-Set` value (a comma list KEY=VALUE, as in the launcher; a copy
of the merged launcher's is tools/native-gen/play-set-merged.txt). The launch script's fixed
`$env:LARP_X = 'v'` lines are read first, then the set (which wins, as launch-vir.ps1 applies it
after its own). `%~dp0` is left as is (only path-valued switches use it; device tests do not).
"""
import re
import sys


def main() -> None:
    set_file, ps1 = sys.argv[1], sys.argv[2]
    env: dict[str, str] = {}
    for line in open(ps1, encoding="utf-8", errors="replace"):
        if line.lstrip().startswith("#"):
            continue
        for k, v in re.findall(r"\$env:(LARP_[A-Z0-9_]+)\s*=\s*'([^']*)'", line):
            env[k] = v
    text = open(set_file, encoding="utf-8", errors="replace").read().strip()
    for kv in text.split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            env[k.strip()] = v.strip()
    for k in sorted(env):
        print(f"{k}={env[k]}")


if __name__ == "__main__":
    main()
