"""List, and only on an explicit second step remove, the stale entries of larp's shader and pipeline caches.

Nothing in the caches is ever pruned by larp itself: every translator change or switch flip adds a generation of
translated shaders (`shaders\\`) and of compiled pipelines (`pipelines\\blobs-*\\`) beside the earlier ones.

    python cache_prune.py plan  <cache dir> --list plan.txt [--keep-days 7] [--read-time]
    python cache_prune.py apply <cache dir> --list plan.txt [--keep-days 7] [--read-time]

`plan` is the dry run: it reads names, sizes and times only, prints what it would remove and keep, and writes the
files it would remove to the list. It never deletes. `apply` removes the files of a list that `plan` wrote, each
only if it still qualifies now, and refuses while a larp process runs. So nothing is removed until someone has
read a plan and runs `apply` on it.

What qualifies (PIPELINE-SPEED-1):

- A compiled pipeline (`pipelines\\blobs-*\\xx\\<30 hex>`) that no warm manifest beside it names
  (`warm-manifest-v1*.bin`: every pipeline of the builds and settings run lately, made, loaded or passed over,
  up to 17 files), and that was not written in the last `--keep-days` days. Without any manifest no pipeline
  qualifies.
- A translated shader (`shaders\\xx\\<62 hex>`) not written in the last `--keep-days` days. There is no list of
  the entries the current build uses: an entry removed while still in use is translated again at the next start
  that needs it (some 0.1 to 0.2 s of one worker each; at worst every program of the title once, a few minutes
  of the workers), nothing else.
- A temporary file a crashed run left (`.tmp-*`, `*.tmp`), older than a day.

`--read-time` also keeps an entry read in the last `--keep-days` days, by the file system's last access time. It
is off by default because that time says little: on the PC this was written on, every one of 1.1 million entries
read as accessed the same day (a scan of the folder is enough), and Windows may not keep it at all (`fsutil
behavior query disablelastaccess`). Lists, manifests, `dstorage\\` and anything not named as above are never
touched.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

MAGIC = b"VICMAN01"
HEADER = len(MAGIC) + 32
RECORD = 32
DAY = 86400.0
BLOB = re.compile(r"[0-9a-f]{30}")
SHADER = re.compile(r"[0-9a-f]{62}")
SHARD = re.compile(r"[0-9a-f]{2}")
ENGINES = ("vir.exe", "larp.exe")


def manifest_names(path):
    """The blob names (32 hex digits) a warm manifest holds; none for a file that is not one."""
    data = Path(path).read_bytes()
    if len(data) < HEADER or data[: len(MAGIC)] != MAGIC:
        return set()
    body = data[HEADER:]
    # A torn last record is left out, as the engine leaves it.
    return {body[i + 16 : i + RECORD].hex() for i in range(0, len(body) - RECORD + 1, RECORD)}


def is_temp(name):
    return name.startswith(".tmp-") or name.endswith(".tmp")


def last_use(stat, read_time):
    """When the entry was written, or with `read_time` the later of written and read."""
    return max(stat.st_mtime, stat.st_atime) if read_time else stat.st_mtime


def stale(stat, now, keep_days, read_time=False):
    """Not written (with `read_time`: nor read) in the last `keep_days` days."""
    return now - last_use(stat, read_time) > keep_days * DAY


def shard_files(root):
    """(shard folder name, entry) for every file in the two-hex-digit folders of `root`."""
    try:
        found = [e for e in os.scandir(root) if e.is_dir(follow_symlinks=False) and SHARD.fullmatch(e.name)]
        shards = sorted(found, key=lambda e: e.name)
    except FileNotFoundError:
        return
    for shard in shards:
        for entry in os.scandir(shard.path):
            if entry.is_file(follow_symlinks=False):
                yield shard.name, entry


class Tally:
    def __init__(self):
        self.rows = {}

    def add(self, what, size):
        n, total = self.rows.get(what, (0, 0))
        self.rows[what] = (n + 1, total + size)

    def text(self):
        return "\n".join(f"  {what}: {n:,} files, {size / 1e9:.2f} GB" for what, (n, size) in sorted(self.rows.items()))


AGES = (1, 2, 3, 7, 14, 30)


def age_row(days):
    """The row of the ages' table for an entry last written or read `days` ago."""
    for limit in AGES:
        if days < limit:
            return f"under {limit} days"
    return f"{AGES[-1]} days or more"


def judge(cache, now, keep_days, read_time=False):
    """Yields (path, size, reason to remove or None, what it is counted as, days since its last use) for every
    cache file looked at."""
    cache = Path(cache)
    for shard, entry in shard_files(cache / "shaders"):
        stat = entry.stat(follow_symlinks=False)
        if is_temp(entry.name):
            old = now - stat.st_mtime > DAY
            yield entry.path, stat.st_size, "temporary file of a crashed run" if old else None, "shader temporary", None
        elif SHADER.fullmatch(entry.name):
            old = stale(stat, now, keep_days, read_time)
            days = (now - last_use(stat, read_time)) / DAY
            yield entry.path, stat.st_size, "shader not written lately" if old else None, "shader", days
    pipelines = cache / "pipelines"
    stores = sorted(p for p in pipelines.glob("blobs*") if p.is_dir()) if pipelines.is_dir() else []
    for store in stores:
        manifests = sorted(store.glob("warm-manifest-v1*.bin"))
        named = set()
        for manifest in manifests:
            named |= manifest_names(manifest)
        for shard, entry in shard_files(store):
            stat = entry.stat(follow_symlinks=False)
            if is_temp(entry.name):
                old = now - stat.st_mtime > DAY
                yield entry.path, stat.st_size, "temporary file of a crashed run" if old else None, "pipeline temporary", None
            elif BLOB.fullmatch(entry.name):
                if shard + entry.name in named:
                    yield entry.path, stat.st_size, None, "pipeline named by a manifest", None
                elif not named:
                    yield entry.path, stat.st_size, None, "pipeline of a store without a manifest", None
                else:
                    old = stale(stat, now, keep_days, read_time)
                    days = (now - last_use(stat, read_time)) / DAY
                    reason = "pipeline no manifest names, not written lately" if old else None
                    yield entry.path, stat.st_size, reason, "pipeline no manifest names", days


def plan(cache, keep_days, now=None, ages=None, read_time=False):
    """(files to remove as (path, size, reason), tally of what is kept, tally of what would go). `ages`, a
    Tally, is given the entries a longer or shorter `keep_days` would decide on, by days since their last use."""
    now = time.time() if now is None else now
    remove, kept, gone = [], Tally(), Tally()
    for path, size, reason, what, days in judge(cache, now, keep_days, read_time):
        if ages is not None and days is not None:
            ages.add(f"{what}, {age_row(days)}", size)
        if reason:
            remove.append((path, size, reason))
            gone.add(reason, size)
        else:
            kept.add(what, size)
    return remove, kept, gone


def engine_running(names=ENGINES):
    """The first of `names` that runs now (Windows' tasklist); None elsewhere or when none does."""
    if os.name != "nt":
        return None
    for name in names:
        out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}", "/NH"], capture_output=True, text=True).stdout
        if name.lower() in out.lower():
            return name
    return None


def apply(cache, listed, keep_days, now=None, running=engine_running, read_time=False):
    """Removes the files of `listed` that a plan made now would also remove; (removed, bytes, skipped)."""
    busy = running()
    if busy:
        raise SystemExit(f"{busy} is running: nothing removed")
    remove, _, _ = plan(cache, keep_days, now, read_time=read_time)
    still = {os.path.normcase(os.path.abspath(path)): size for path, size, _ in remove}
    removed = freed = skipped = 0
    for line in listed:
        path = line.split("\t")[0].strip()
        if not path:
            continue
        size = still.get(os.path.normcase(os.path.abspath(path)))
        if size is None:
            skipped += 1
            continue
        try:
            # The file's own times, read now: a folder's listing may hold older ones.
            exact = os.stat(path, follow_symlinks=False)
            at = time.time() if now is None else now
            if not is_temp(os.path.basename(path)) and not stale(exact, at, keep_days, read_time):
                skipped += 1
                continue
            os.remove(path)
        except OSError as e:
            print(f"not removed: {path}: {e}", file=sys.stderr)
            skipped += 1
            continue
        removed += 1
        freed += size
    return removed, freed, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["plan", "apply"])
    parser.add_argument("cache", type=Path, help="the cache folder (LARP_CACHE_DIR): holds shaders\\ and pipelines\\")
    parser.add_argument("--list", type=Path, required=True, help="plan: written; apply: read")
    parser.add_argument("--keep-days", type=float, default=7.0)
    parser.add_argument("--read-time", action="store_true", help="also keep what was read in the last --keep-days days")
    args = parser.parse_args(argv)
    if args.keep_days < 1:
        parser.error("--keep-days below 1")
    if not (args.cache / "shaders").is_dir() and not (args.cache / "pipelines").is_dir():
        parser.error(f"{args.cache} holds neither shaders nor pipelines")
    if args.step == "plan":
        ages = Tally()
        remove, kept, gone = plan(args.cache, args.keep_days, ages=ages, read_time=args.read_time)
        with args.list.open("w", encoding="utf-8", newline="\n") as out:
            for path, size, reason in remove:
                out.write(f"{path}\t{size}\t{reason}\n")
        total = sum(size for _, size, _ in remove)
        print(f"dry run, nothing removed. Kept (--keep-days {args.keep_days:g}):")
        print(kept.text() or "  nothing")
        print(f"Would remove {len(remove):,} files, {total / 1e9:.2f} GB:")
        print(gone.text() or "  nothing")
        print(f"By days since last written{' or read' if args.read_time else ''} (what another --keep-days would decide on):")
        print(ages.text() or "  nothing")
        print(f"The list: {args.list}\nTo remove them: python cache_prune.py apply {args.cache} --list {args.list} --keep-days {args.keep_days:g}{' --read-time' if args.read_time else ''}")
    else:
        with args.list.open(encoding="utf-8") as listed:
            removed, freed, skipped = apply(args.cache, listed, args.keep_days, read_time=args.read_time)
        print(f"removed {removed:,} files, {freed / 1e9:.2f} GB; {skipped:,} of the list no longer qualify or could not be removed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
