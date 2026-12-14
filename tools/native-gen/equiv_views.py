"""NATIVE-RECOMP-1: a program's table entries for the device harness's LARP_EQUIV_VIEWS, read from the
`dxc -dumpbin` text of its translation (the launch form: `equiv_dump_translation`, LARP_EQUIV_DUMP).

Usage: python -I equiv_views.py <translation.dxil.txt> [--compare <views file>]

Every `createHandleFromHeap` of the translation is traced back to the table-list word it takes its
slot from (`t252 space1`, read at ((user data dword + byte) >> 5) << 2) and printed as the harness
reads it: `<user-data dword> <byte in the table> <kind>` (the kind as `annotateHandle` prints it).
A handle that does not trace to one user-data dword plus a constant byte is reported (`UNTRACED`),
never guessed; an entry seen with two kinds is reported (`CONFLICT`). `zero=` places are the
program's own facts (which words of a raw view must be 0 for the synthetic inputs) and are not
derived: copy them from the reviewed file or add them by hand. Exit code 1 when anything is
reported or `--compare` finds another list.
"""
import re
import sys


def main() -> int:
    text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    compare = sys.argv[sys.argv.index("--compare") + 1] if "--compare" in sys.argv else None
    defs: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"\s*(%[\w.]+) = (.*)", line)
        if m:
            defs[m.group(1)] = m.group(2)

    def args(rhs: str) -> list[str]:
        return [n for n in re.findall(r"%[\w.]+", rhs.split(";")[0]) if not n.startswith("%dx.types.")]

    # Handles by what they are: the user data (b0 space0), the table lists (t252 space1).
    binding: dict[str, tuple[int, int, int]] = {}
    for name, rhs in defs.items():
        m = re.search(r"createHandleFromBinding\(i32 217, %dx\.types\.ResBind \{ i32 (\d+), i32 (\d+), i32 (\d+), i8 (\d+) \}", rhs)
        if m:
            binding[name] = (int(m.group(1)), int(m.group(3)), int(m.group(4)))  # lower bound, space, class
    annotated: dict[str, str] = {}  # annotateHandle result -> the handle it annotates
    kind_of: dict[str, str] = {}  # raw handle -> kind text
    for name, rhs in defs.items():
        m = re.search(r"annotateHandle\(i32 216, %dx\.types\.Handle (%[\w.]+),.*resource: (.*)$", rhs)
        if m:
            annotated[name] = m.group(1)
            kind_of[m.group(1)] = m.group(2).strip()

    def is_binding(handle: str, lower: int, space: int, klass: int) -> bool:
        return binding.get(annotated.get(handle, handle)) == (lower, space, klass)

    def user_dword(name: str) -> int | None:
        rhs = defs.get(name, "")
        m = re.match(r"extractvalue %dx\.types\.CBufRet\.i32 (%[\w.]+), (\d+)", rhs)
        if not m:
            return None
        load = defs.get(m.group(1), "")
        l = re.search(r"cbufferLoadLegacy\.i32\(i32 59, %dx\.types\.Handle (%[\w.]+), i32 (\d+)\)", load)
        if not l or not is_binding(l.group(1), 0, 0, 2):
            return None
        return int(l.group(2)) * 4 + int(m.group(2))

    def list_offsets(name: str, seen: frozenset[str]) -> set[tuple[int, int] | None]:
        """The (dword, byte) places a t252 read offset comes from; None for a path not understood."""
        if name in seen:
            return set()
        seen = seen | {name}
        rhs = defs.get(name)
        if rhs is None:
            return {None}
        d = user_dword(name)
        if d is not None:
            return {(d, 0)}
        m = re.match(r"add (?:nuw |nsw )*i32 (%[\w.]+), (\d+)", rhs)
        if m and user_dword(m.group(1)) is not None:
            return {(user_dword(m.group(1)), int(m.group(2)))}
        # ((x >> 5) << 2), the bounds clamp, a lane-uniform read: the place is x's.
        m = re.match(r"(?:shl|lshr) (?:nuw |nsw |exact )*i32 (%[\w.]+), (\d+)", rhs)
        if m:
            return list_offsets(m.group(1), seen)
        if "dx.op.binary.i32(i32 40," in rhs or "waveReadLaneFirst" in rhs:
            out: set = set()
            for a in args(rhs):
                out |= list_offsets(a, seen)
            return out or {None}
        if rhs.startswith("phi ") or rhs.startswith("select "):
            out = set()
            names = args(rhs)
            if rhs.startswith("select "):
                names = names[1:]
            for a in names:
                out |= list_offsets(a, seen)
            return out or {None}
        return {None}

    def slot_places(name: str, seen: frozenset[str]) -> set[tuple[int, int] | None]:
        """The table places a heap slot comes from."""
        if name in seen:
            return set()
        seen = seen | {name}
        rhs = defs.get(name)
        if rhs is None:
            return {None}
        m = re.search(r"rawBufferLoad\.\w+\(i32 139, %dx\.types\.Handle (%[\w.]+), i32 (%[\w.]+|\d+)", rhs)
        if m:
            if not is_binding(m.group(1), 252, 1, 0):
                return {None}
            if m.group(2).isdigit():
                return {None}
            return list_offsets(m.group(2), frozenset())
        names = args(rhs)
        if rhs.startswith("select "):
            names = names[1:]
        passes = (
            rhs.startswith(("select ", "phi ", "bitcast ", "extractvalue %dx.types.ResRet", "and i32", "or i32"))
            or "dx.op.binary.i32(i32 40," in rhs
            or "waveReadLaneFirst" in rhs
        )
        if not passes:
            return {None}
        out: set = set()
        for a in names:
            out |= slot_places(a, seen)
        return out or {None}

    entries: dict[tuple[int, int], set[str]] = {}
    problems = 0
    for name, rhs in defs.items():
        m = re.search(r"createHandleFromHeap\(i32 218, i32 (%[\w.]+|\d+), i1 false", rhs)
        if not m:
            continue
        kind = kind_of.get(name, "?")
        places = {(0, 0, "const")} if m.group(1).isdigit() else slot_places(m.group(1), frozenset())
        if m.group(1).isdigit():
            print(f"# {name}: heap slot {m.group(1)} (a constant slot: the layer's own view) {kind}")
            continue
        for p in places:
            if p is None:
                print(f"UNTRACED {name} {kind}: {rhs[:120]}")
                problems += 1
            else:
                entries.setdefault(p, set()).add(kind)
    lines = []
    for (dword, byte), kinds in sorted(entries.items()):
        if len(kinds) > 1:
            print(f"CONFLICT {dword} {byte}: {sorted(kinds)}")
            problems += 1
        for k in sorted(kinds):
            lines.append(f"{dword} {byte} {k}")
    print("\n".join(lines))
    if compare:
        want = []
        for l in open(compare, encoding="utf-8"):
            f = l.split()
            if f and not l.startswith("#"):
                want.append(" ".join(f[:3]))
        if sorted(want) != sorted(lines):
            print("DIFFERENT from", compare)
            for l in sorted(set(want) - set(lines)):
                print("  only in the file:", l)
            for l in sorted(set(lines) - set(want)):
                print("  only in the translation:", l)
            problems += 1
        else:
            print(f"# same {len(lines)} entries as {compare}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
