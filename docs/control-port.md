# The control port

A test tool on the same PC can ask the running program for figures and pictures, play input and change options. It is off unless the
start has `LARP_CONTROL=1`; without it no socket is opened and each hook in the renderer is one load of a flag.

- It listens on `127.0.0.1` only, port `LARP_CONTROL_PORT` (47810). Any program on this PC that can open a local connection can use it
  while it is open, so leave it off for play.
- One JSON object a line, at most 64 KiB, one reply a line: `{"id": 1, "cmd": "hello"}` gives `{"id":1,"ok":true,"result":{...}}` or
  `{"id":1,"ok":false,"error":"..."}`. A line that does not begin with `{` ends the connection, so a web page cannot use the port.
- Up to four connections; one that is silent for a minute is closed.
- No command reads or writes the title's memory. Files are written only into `LARP_CONTROL_DIR` (`vir-control` in the temp folder),
  under names the program makes.

| `cmd` | Arguments | What it does |
| --- | --- | --- |
| `hello` | | The build, the process, the frame, the commands. |
| `get_stats` | `frames` (120, up to 2000) | Times of the last frames, the last second's split, pipelines, card memory, seconds in the world, the player's seat and position. |
| `list_switches` | | The settings menu's options and the performance panel: value, choices, whether each can change now, and why not. |
| `set_switch` | `name`, `value` | Sets one for this run, by the same way as the menu. `settings.ini` is not written. What a variable fixes or what is read once at the start is refused. |
| `input` | `steps` (a text or a list) | Pad steps as `LARP_INPUT_SCRIPT` has them, with `<seconds>s` counted from now: `0s stick l 0 1`. Pad slot 0 is connected from the first on. |
| `keys` | `keys` (names), `ms` (150) | Holds keyboard keys. No mouse button. |
| `release_input` | | Lets go of all that `input` and `keys` hold and drops the steps still to come. |
| `capture_frames` | `count` (1, up to 240), `every` (1), `size` (`full`, `average`, `half`) or `x`, `y`, `w`, `h` | Pictures of the next presented frames, as PNG files. |
| `read_pixels` | `x`, `y`, `w`, `h` (at most 4096 pixels), `count`, `every` | The bytes of a part of the presented picture, as the back buffer holds them. |
| `read_views` | `views`, `count` (1, up to 30), `picture` | `LARP_READ_PIXELS` for views named now; its lines, and its `.bin` files in the folder. |
| `log_views` | `programs`, `seconds` (5) | `LARP_LOG_VIEWS` for programs named now; its lines. |

A frame that is taken is read back at once, so its present waits for the card, and a present waits for room when pictures are written
more slowly than they are taken (768 MB). Measure speed with no picture job running.

The Python client and the MCP server for agents are outside this repository.
