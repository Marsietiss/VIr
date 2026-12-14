import os
import tempfile
import time
import unittest
from pathlib import Path

import cache_prune
from cache_prune import DAY, MAGIC, apply, manifest_names, plan

NOW = 2_000_000_000.0


def blob_name(i):
    return f"{i:032x}"


def write(path, size, age_days, read_days=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    read_days = age_days if read_days is None else read_days
    os.utime(path, (NOW - read_days * DAY, NOW - age_days * DAY))
    return path


def manifest(path, names, torn=b""):
    body = b"".join(bytes(16) + bytes.fromhex(name) for name in names)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(MAGIC + bytes(32) + body + torn)


class PruneTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.cache = Path(self.dir.name)
        self.store = self.cache / "pipelines" / "blobs-windows-v1-test-plain"
        self.shaders = self.cache / "shaders"

    def tearDown(self):
        self.dir.cleanup()

    def blob(self, i, **times):
        name = blob_name(i)
        return write(self.store / name[:2] / name[2:], 100, **times)

    def shader(self, i, **times):
        name = f"{i:064x}"
        return write(self.shaders / name[:2] / name[2:], 10, **times)

    def paths(self, remove):
        return sorted(Path(path) for path, _, _ in remove)

    def test_a_manifest_holds_names_and_ignores_a_torn_record(self):
        path = self.store / "warm-manifest-v1.bin"
        manifest(path, [blob_name(1), blob_name(2)], torn=b"\x01" * 20)
        self.assertEqual(manifest_names(path), {blob_name(1), blob_name(2)})
        path.write_bytes(b"NOTAMANI" + bytes(64))
        self.assertEqual(manifest_names(path), set())

    def test_only_old_unnamed_pipelines_and_old_shaders_qualify(self):
        named_old = self.blob(1, age_days=90)
        other_set = self.blob(2, age_days=90)
        old = self.blob(3, age_days=90)
        # (in another two-digit folder than the others: every folder is looked at)
        old_elsewhere = self.blob(0xAB << 120, age_days=90)
        written_lately = self.blob(4, age_days=2)
        read_lately = self.blob(5, age_days=90, read_days=1)
        manifest(self.store / "warm-manifest-v1.bin", [blob_name(1)])
        manifest(self.store / "warm-manifest-v1-0011223344556677.bin", [blob_name(2)])
        old_shader = self.shader(1, age_days=30)
        self.shader(2, age_days=3)
        self.shader(3, age_days=30, read_days=6)
        crashed = write(self.shaders / "00" / ".tmp-123-4", 5, age_days=2)
        write(self.shaders / "00" / ".tmp-123-5", 5, age_days=0.1)
        # Never looked at: lists, manifests, other folders, names of another shape.
        write(self.cache / "pipelines" / "created-pipelines.bin", 50, age_days=400)
        write(self.cache / "dstorage" / "data.bin", 50, age_days=400)
        write(self.store / "zz" / blob_name(9)[2:], 50, age_days=400)
        write(self.store / "00" / "short", 50, age_days=400)
        remove, kept, gone = plan(self.cache, 7, NOW, read_time=True)
        self.assertEqual(self.paths(remove), sorted([old, old_elsewhere, old_shader, crashed]))
        self.assertEqual(old_elsewhere.parent.name, "ab")
        self.assertEqual(sum(n for n, _ in gone.rows.values()), 4)
        self.assertEqual(kept.rows["pipeline named by a manifest"][0], 2)
        self.assertEqual(kept.rows["pipeline no manifest names"][0], 2)
        self.assertEqual(kept.rows["shader"][0], 2)
        for path in (named_old, other_set, written_lately, read_lately):
            self.assertTrue(path.exists())
        # Without --read-time (the default) a read protects nothing: the write time alone decides.
        by_write, _, _ = plan(self.cache, 7, NOW)
        self.assertEqual(len(by_write), 6)
        self.assertIn(read_lately, self.paths(by_write))
        self.assertNotIn(written_lately, self.paths(by_write))
        self.assertNotIn(named_old, self.paths(by_write))
        ages = cache_prune.Tally()
        plan(self.cache, 7, NOW, ages=ages, read_time=True)
        self.assertEqual(ages.rows["pipeline no manifest names, 30 days or more"][0], 2)
        self.assertEqual(ages.rows["pipeline no manifest names, under 2 days"][0], 1)
        self.assertEqual(ages.rows["pipeline no manifest names, under 3 days"][0], 1)
        self.assertEqual(ages.rows["shader, under 7 days"][0], 2)
        self.assertNotIn("pipeline named by a manifest, 30 days or more", ages.rows)
        # A plan removes nothing.
        self.assertTrue(old.exists() and old_shader.exists() and crashed.exists())

    def test_without_a_manifest_no_pipeline_qualifies(self):
        self.blob(3, age_days=400)
        remove, kept, _ = plan(self.cache, 7, NOW)
        self.assertEqual(remove, [])
        self.assertEqual(kept.rows["pipeline of a store without a manifest"][0], 1)

    def test_apply_removes_only_listed_files_that_still_qualify(self):
        old = self.blob(3, age_days=90)
        old_too = self.blob(6, age_days=90)
        named_since = self.blob(7, age_days=90)
        read_since = self.blob(8, age_days=90)
        kept = self.blob(1, age_days=90)
        manifest(self.store / "warm-manifest-v1.bin", [blob_name(1)])
        listed = [f"{path}\t{size}\t{reason}\n" for path, size, reason in plan(self.cache, 7, NOW, read_time=True)[0]]
        self.assertEqual(len(listed), 4)
        # Since the plan: a run named one and read another; a file never planned is put on the list.
        manifest(self.store / "warm-manifest-v1-0011223344556677.bin", [blob_name(7)])
        os.utime(read_since, (NOW - DAY, NOW - 90 * DAY))
        listed = [line for line in listed if str(old_too) not in line] + [f"{kept}\t100\tforged\n", "\n"]
        with self.assertRaises(SystemExit):
            apply(self.cache, listed, 7, NOW, running=lambda: "vir.exe", read_time=True)
        self.assertTrue(old.exists(), "removed while the engine runs")
        removed, freed, skipped = apply(self.cache, listed, 7, NOW, running=lambda: None, read_time=True)
        self.assertEqual((removed, freed, skipped), (1, 100, 3))
        self.assertFalse(old.exists())
        for path in (old_too, named_since, read_since, kept):
            self.assertTrue(path.exists(), path)

    def test_the_plan_step_writes_a_list_and_deletes_nothing(self):
        old = self.shader(1, age_days=400)
        # (the step reads the clock itself)
        long_ago = time.time() - 400 * DAY
        os.utime(old, (long_ago, long_ago))
        listing = self.cache / "plan.txt"
        self.assertEqual(cache_prune.main(["plan", str(self.cache), "--list", str(listing), "--keep-days", "7"]), 0)
        self.assertTrue(old.exists())
        self.assertIn(str(old), listing.read_text(encoding="utf-8"))
        with self.assertRaises(SystemExit):
            cache_prune.main(["plan", str(self.cache), "--list", str(listing), "--keep-days", "0"])


if __name__ == "__main__":
    unittest.main()
