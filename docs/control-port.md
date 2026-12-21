# The control port

A test tool on the same PC can ask the running program for figures and pictures, play input and change options. It is off unless the
start has `LARP_CONTROL=1`; without it no socket is opened and each hook in the renderer is one load of a flag.

- It listens on `127.0.0.1` only, port `LARP_CONTROL_PORT` (47810). Any program on this PC that can open a local connection can use it
  while it is open, so leave it off for play.
- One JSON object a line, at most 64 KiB, one reply a line: `{"id": 1, "cmd": "hello"}` gives `{"id":1,"ok":true,"result":{...}}` or
  `{"id":1,"ok":false,"error":"..."}`. A line that does not begin with `{` ends the connection, so a web page cannot use the port.
- Up to four connections; one that is silent for a minute is closed.
- Only `LARP_BENCH_CAM=1` (and `LARP_TELEPORT=1` for `teleport`) lets a command reach into the title: its camera, clock, player and
  memory. Files are written only into `LARP_CONTROL_DIR` (`vir-control` in the temp folder),
  under names the program makes.

| `cmd` | Arguments | What it does |
| --- | --- | --- |
| `hello` | | The build, the process, the frame, the commands. |
| `get_stats` | `frames` (120, up to 2000) | Times of the last frames, the last second's split, pipelines, card memory, seconds in the world, the player's seat and position. |
| `capture_submit_index` | | One recording (1.25 s, once a run) of the submit worker's calls and waits into a `submit-index-qpc-*.tsv` file; needs `LARP_SUBMIT_INDEX_QPC=1`, `LARP_SUBMIT_AHEAD=1` and the world with no pipeline waiting. Answers after the recording. |
| `list_switches` | | The settings menu's options and the performance panel: value, choices, whether each can change now, and why not. |
| `set_switch` | `name`, `value` | Sets one for this run, by the same way as the menu. `settings.ini` is not written. What a variable fixes or what is read once at the start is refused. |
| `input` | `steps` (a text or a list) | Pad steps as `LARP_INPUT_SCRIPT` has them, with `<seconds>s` counted from now: `0s stick l 0 1`. Pad slot 0 is connected from the first on. |
| `keys` | `keys` (names), `ms` (150) | Holds keyboard keys. No mouse button. |
| `release_input` | | Lets go of all that `input` and `keys` hold and drops the steps still to come. |
| `capture_frames` | `count` (1, up to 240), `every` (1), `size` (`full`, `average`, `half`) or `x`, `y`, `w`, `h` | Pictures of the next presented frames, as PNG files. |
| `read_pixels` | `x`, `y`, `w`, `h` (at most 4096 pixels), `count`, `every` | The bytes of a part of the presented picture, as the back buffer holds them. |
| `read_views` | `views`, `count` (1, up to 30), `picture` | `LARP_READ_PIXELS` for views named now; its lines, and its `.bin` files in the folder. |
| `log_views` | `programs`, `seconds` (5) | `LARP_LOG_VIEWS` for programs named now; its lines. |
| `teleport` | `x`, `y`, `z` (metres; without `z` the ground's height where the title's height map has it), `heading` (0, degrees), `hold_frames` (0 to 600) | With `LARP_TELEPORT=1` or the bench camera: the player, on foot, is put there at the title's next tick and held for `hold_frames` (a far place: 45, so that the ground streams in). Seated it is refused. |

## The bench camera

A start with `LARP_BENCH_CAM=1` (build 1.0.2.1) has two keys, with or without the port. The title is not given them.

- **`F3`** begins the free flight where the camera is, and ends it: W, A, S, D, Space up, Ctrl down, Shift fast, the mouse looks.
- **`F2`** opens the bench menu. Arrows or the d-pad choose and change, Enter does, Tab turns the page, Esc or `F2` closes.
  *Camera*: off, `camhold` or `freecam`, `follow`, `consistent`, `nocine`, the clock frozen or set, the weather, the time scale.
  *Teleport*: a place remembered, the place below the camera, `x, y, z` from the clipboard, four fixed places, steps of 50 m.
  *Switches*: what `set_switch` can change now and has a few values. Each row is one of the commands below.
  While it is open the title gets no input; the flight's keys and the mouse still move the camera. It closes when `F10` opens.

With `LARP_CONTROL=1` the port has these too. All work live, none before it is asked.

| `cmd` | Arguments | What it does |
| --- | --- | --- |
| `get_camera` | | What is held (`mode`, `wanted`), what the title's viewport was last given (`rendered`), whether the two are the same (`holds`), the title's own camera and the counters that prove it. |
| `camhold` | `on`; `x`, `y`, `z` (metres), `yaw`, `pitch` (radians, or with `degrees`: true), `fov` (degrees) | The camera stands there until `"on": false`: no player, vehicle or idle camera moves it. What is left out stays as it is now. With `angles`: true only the follow camera's angles are held, and it goes on following the player. |
| `freecam` | as `camhold`, without `angles` | The same place, and the keys fly it: W, A, S, D, Space up, Ctrl down, Shift fast, the mouse looks. |
| `set_camera` | `yaw`, `pitch`, `degrees`, `hold_ms` (0, up to 60000), or `clear` | Turns the title's own follow camera. |
| `nocine` | `on`, `always`, `press` (`look`, `jump`), `period_s` (2 to 30) | The small pad input that keeps the title's idle camera away while a camera is held (on from the start; `always`: also without one). On foot, with no pause and no other input of the port to come. |
| `follow` | `mode` (`off`, `behind`, `ground`), `end` (`ground`, `start`), `threshold_m` (1 to 2000), `behind_m` (1 to 50) | Moves the player with the camera: the title streams the world around the player. |
| `consistent` | `mode` (`off`, `on`, `near`), `near_m` (0.5 to 50) | Whether the title's copy of the camera is written too (on), so that culling, shadows and the field of view go by it. |
| `clock` | `time` (`HH:MM`) or `hour` and `minute`, `freeze`, `weather` (a type, `hold`, `off`) | The in-game clock and weather: set, held still, let go; without arguments only said. |
| `time_scale` | `scale` (0.1 to 2) | The title's own time scale. |
| `read_memory` | `addr`, `len` (64, up to 65536), `type` (`u8`, `u32`, `i32`, `f32`) | Bytes of the title's memory. An address is `0x...` or `image+0x...`. |
| `scan_memory` | `value`, `type` (`u32`), `start`, `end`, `tolerance`, `max` (100); then `filter` (`changed`, `unchanged`, `increased`, `decreased`, `equals`) | Looks for a value in the image's writable pages or a range, then narrows the hits. |
| `write_memory` | `addr`, `hex`, or `value` and `type` | Writes up to 256 bytes where the file `LARP_BENCH_WRITE_ALLOW` names allows it. |

Yaw 0 looks along +Y (north) and grows counter-clockwise seen from above; a positive pitch looks up.

A bench pose, the clock at noon:

```
{"id":1,"cmd":"clock","time":"12:00","freeze":true,"weather":"hold"}
{"id":2,"cmd":"follow","mode":"behind"}
{"id":3,"cmd":"camhold","on":true,"x":-500.0,"y":-200.0,"z":400.0,"yaw":0,"pitch":-30,"fov":50,"degrees":true}
{"id":4,"cmd":"get_camera"}
```

It holds where `holds` is true and `rendered_seq` grew since the last call: a number that stands still was not read again.

- `freeze` stops the clock alone. The weather follows the date and time, so it stays as they say, or is forced with `weather`. Clouds,
  wind, puddles, traffic and pedestrians go on (`LARP_BENCH_NO_TRAFFIC`). While the clock stands the log has a `bench world:` line a
  second.
- The title saves its clock, weather and the player's place: use a copy of a save.
- A player within 3.5 m of the camera is not drawn while `consistent` is `on`.

A frame that is taken is read back at once, so its present waits for the card, and a present waits for room when pictures are written
more slowly than they are taken (768 MB). Measure speed with no picture job running.

The Python client and the MCP server for agents are outside this repository.
