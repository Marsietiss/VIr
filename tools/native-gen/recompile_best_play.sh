#!/usr/bin/env bash
# OWN-LEADS-1 B: the LARP_RECOMPILE=best candidates re-timed and re-checked on the device UNDER THE
# PLAY FLAGS (LARP_EQUIV_BASE=launch: the base is the launch's own translation with the play set's
# LARP_* switches, the candidate set on top as LARP_RECOMPILE=best adds it; each arm first proves
# that base = the launch's translation and best = the measured form, byte for byte).
#
#   SET   = the play launcher's -Set list copy (default tools/native-gen/play-set-merged.txt)
#   PS1   = the launch script with the fixed LARP_* (required: <play package>/bin/launch-vir.ps1)
#   FOG   = folder with containers/<hash>.<stage>.cdxil and fog.equiv-views.txt (W\builds\larp-dc-native-3)
#   OUT   = folder for the logs
#   LOCK  = the build lock command ("python -I <W>/tools/lock.py run --kind test --owner OWN-LEADS-1 --")
#   ONLY  = a regex of step names; SKIP_DONE = steps whose log has a cargo result are not run again
# Programs the play launch replaces natively (LARP_NATIVE_34FB51B8 / _2DC364DF / _940C2635 = 1) are
# not run: their translation does not run in play, a table row for them would act on nothing.
# The game must not be up (the timing shares the card).
set -uo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
: "${FOG:?FOG names the fog folder}"; : "${OUT:?OUT names the log folder}"
SET="${SET:-$here/tools/native-gen/play-set-merged.txt}"
: "${PS1:?PS1 names the play package's bin/launch-vir.ps1}"
LOCK="${LOCK:-}"
mkdir -p "$OUT"
cd "$here"
FOGW=$(cygpath -m "$FOG" 2>/dev/null || echo "$FOG")
# the play environment (path-valued entries with the launcher's %~dp0 left out: no test reads them)
mapfile -t PLAY < <(python -I tools/native-gen/play_env.py "$SET" "$PS1" | grep -v '%')
printf '%s\n' "${PLAY[@]}" > "$OUT/play-env.txt"
echo "play env: ${#PLAY[@]} switches ($OUT/play-env.txt)"

step() { # name, command...
  local name=$1; shift
  if [ -n "${ONLY:-}" ] && ! [[ "$name" =~ $ONLY ]]; then return; fi
  if [ -n "${SKIP_DONE:-}" ] && grep -q "^test result:" "$OUT/$name.log" 2>/dev/null; then echo "DONE $name"; return; fi
  if env "${PLAY[@]}" LARP_EQUIV_BASE=launch "$@" >"$OUT/$name.log" 2>&1; then echo "PASS $name"; else echo "FAIL $name (log $OUT/$name.log)"; fi
}

# 1. Fog gathers (translated in play: LARP_NATIVE_87DF9971 / _915ED81E unset, _8BBCBDA6=0): the drafted
#    set of each, and the single routes it is made of, at fill 1 and s2.
fog() { # hash set fill
  step "fog-$1-${2//,/+}-$3" env LARP_EQUIV_CONTAINER="$FOG/containers/$1.compute.cdxil" LARP_EQUIV_VIEWS="$FOG/fog.equiv-views.txt" \
    LARP_EQUIV_SWITCHES="$2" LARP_EQUIV_FILL="$3" LARP_EQUIV_GROUPS="${FOG_GROUPS:-4096}" LARP_EQUIV_REPS="${REPS:-64}" \
    $LOCK cargo test -p larp-shader --lib equiv_switches_write_what_the_translation_writes -- --ignored --nocapture --test-threads=1
}
declare -A DRAFT=([87df99711607dd60]="ir,loads=all,loadspec,remat=2" [915ed81ea580a276]="ir,loads=all,loadspec" [8bbcbda6008eaa37]="loadspec,remat=2")
for h in 87df99711607dd60 915ed81ea580a276 8bbcbda6008eaa37; do
  for set in "${DRAFT[$h]}" "loadspec" "remat=2" "ir,loads=all"; do
    for fill in 1 s2; do fog "$h" "$set" "$fill"; done
  done
done

# 2. Graphics pairs (mesh + pixel): livery 19acd330 (drafted ir,remat=2), terrain df4b (drafted maxmin).
JOBS="$OUT/graphics-jobs.txt"
{
  echo "terrain ms $FOGW/containers/df4b2c7798c14c90.mesh.cdxil $FOGW/containers/d9fcb8a4425fc59b.pixel.cdxil"
  echo "livery ms $FOGW/containers/0a2ea81ca59d6510.mesh.cdxil $FOGW/containers/19acd330dacc8f32.pixel.cdxil"
} > "$JOBS"
for set in "maxmin" "ir,remat=2" "remat=2"; do
  step "gfx-${set//,/+}" env LARP_OCC_JOBS="$(cygpath -m "$JOBS" 2>/dev/null || echo "$JOBS")" LARP_EQUIV_SWITCHES="$set" LARP_OCC_FILL=pattern \
    LARP_OCC_GROUPS="${MESH_GROUPS:-256}" LARP_OCC_SEEDS="${MESH_SEEDS:-12}" LARP_OCC_REPS="${MESH_REPS:-16}" \
    $LOCK cargo test -p larp-shader --lib occ_switches_graphics_equivalence -- --ignored --nocapture --test-threads=1
done

grep -H -E "LARP_EQUIV_BASE|byte for byte|card time|graphics switches|EXERCISED|NOT OBSERVED|differ|NO EVENT|planted|panicked" "$OUT"/*.log > "$OUT/summary.txt" || true
echo "summary: $OUT/summary.txt"
