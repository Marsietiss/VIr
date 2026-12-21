# Audio

The title mixes its own sound. VIr implements audio services that feed the mixer and passes the resulting playback through the title’s Windows audio path. Decoding a packet, finishing an audio command, and playing sound through a device are separate events.

1. **Request and decode.** An XMA decoder fills per-voice circular buffers. A separate service decodes Opus to PCM or converts the sample rate of supported audio streams. It returns command results in submission order; the live Opus/PCM path does the work before enqueuing the result.
2. **Process and mix.** The title’s mixer consumes decoded samples and sends blocks to supported effects such as CPU convolution reverb. An acknowledgment or a ready buffer does not prove that the mixer used the samples or that Windows played them.
3. **Play through Windows.** The title opens a playback device through WASAPI. Where the spatial audio fallback is installed, a failed initialization can retry in stereo or recover on another active playback device.

## What is not supported

VIr does not emulate the console audio hardware’s separate rate-conversion, EQ, filter, or flowgraph mixing units. Voices that require those units can stay silent. This is separate from the sample-rate conversion VIr implements for the other audio service. The current convolution path handles mono blocks of 1,024 samples; unsupported stream kinds, channel counts, and block sizes can produce silence rather than the requested effect. Successful playback is not proof of console audio parity or of a particular speaker layout.

DualSense USB actuator haptics are a separate stream. An active controller audio endpoint is not evidence that the game mix is routed there, and the haptics path does not play the controller’s speaker. See [Controls and input](controls-and-input.md#playstation-controllers).

## Diagnose missing or intermittent sound

Use the log from the same launch. First distinguish no sound at all, certain sounds missing, and sound cutting out during play. Note which device played the game, if any, and what you were doing when it began.

| What to look for | What it establishes |
| --- | --- |
| `spatial init succeeded on the title's endpoint` | The chosen device initialized without fallback. This does not prove that sound reached it. |
| `spatial init failed on default endpoint`, then `recovered spatial audio` | The initial attempt failed but a retry succeeded. Read the recovery line for the fallback device and whether stereo was forced. |
| `the title found no audio output it could use` | The title entered no-output mode. Check for a later `the title has an output again` line. If you changed playback devices and sound stays absent, restart VIr once and check the new launch's log. |
| `XMA decoder thread did not start` or `audio decoder: command refused` | These point to decoder work, not device selection. A `first packet decoded` line establishes only that one decode succeeded. |
| Slow decode, a dropped command message, or a late DSP block warning | These give timing or queue clues. A dropped command is not a count of lost samples, and a late block warning alone does not establish an audible glitch. |

Keep the error code, message order, and symptom time. Omit endpoint identifiers and raw packet bytes from shared logs. See [Troubleshooting](troubleshooting.md#save-a-useful-diagnostic).

*Checked against train `662087c60` on 21 December 2026. This describes the source paths, not a new playback test.*
