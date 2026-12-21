# How to read the switch reference

In the same checkout as the build you are investigating, open the [full switch reference](../switches.md) and search for the full `LARP_` name. The default column describes an unset variable. Check the launcher and the active profile before treating it as the value used by a run. A missing description does not mean a switch is unused.

The key column is about cache identity. `Shader` affects the translation key; `Manifest` affects the warm pipeline manifest; `Runtime` affects neither of those keys. This is separate from whether a setting can change during gameplay. Don't infer live control from the cache key.

The reference and [player settings](../settings-for-players.md) are generated from `crates/larp-gpu/src/pipeline/manifest/switches.tsv`. To correct either table, update the registry and regenerate both with `write_switch_reference`. Do not edit the generated Markdown by hand.
