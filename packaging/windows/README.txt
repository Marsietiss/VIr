VIr 0.7.0 - Windows, NVIDIA RTX - GPL-3.0-or-later
==================================================

VIr runs one Xbox Series game natively on a Windows PC. It is a performance fork of
LarpCity (https://github.com/larpcity/larp) and continues the project that was called
Mangrove. Source, releases and issues: https://github.com/Marsietiss/VIr

This package contains NO game files. You need your own copy of the game.

FIRST START
-----------
1. Unzip the whole zip anywhere outside the game's folder.
2. Open VIr.exe and choose the game folder containing game_scarlett_master.exe.
3. Choose a preset under Settings > Graphics and click Save settings.
4. Open Library and click Play. On first launch the engine builds pipelines.
   This can take several minutes, including during the opening sequence.

For a start without the launcher window, run configure.cmd once to choose your game folder.
Play.cmd starts the game with the same settings without the launcher window.
Play.cmd -SeriesS starts it as an Xbox Series S (for cards with less memory).

WHAT TO EXPECT
--------------
Tested on one PC: RTX 5080 16 GB, Ryzen 9 9950X3D, 32 GB RAM. This version takes
less card memory than 0.6.1; no gain in frame rate is claimed. It was not run on a real
12 GB card. A steady 60 fps at native resolution is not reached. 32 GB of RAM is
recommended: when the PC runs out of RAM the game freezes for seconds at a time, so close
browsers and other large programs first. See RELEASE-NOTES.txt.

THE FIRST START
---------------
The first start prepares every known shader before the world appears, and the menu shows how
many are left. It took about 18 minutes on the test PC, where the graphics driver already knew some of them;
elsewhere it takes longer, and longer again on a slower processor. Later starts load them from
disk and are much shorter.

WINDOWS DEVELOPER MODE (OPTIONAL)
---------------------------------
One of the release's settings works only with Windows Developer Mode on (search "developer
settings" in the Start menu). It keeps shaders from being recompiled in the background while
you play. Without Developer Mode the game runs all the same and the log says that the setting
was refused. Developer Mode loosens some Windows protections, so leave it off if you do not
want that.

If the game stops for several seconds when you enter a building, you can try
LARP_PRELOAD_D3D_CACHE_OFF=run in user.env. It needs Developer Mode too, and it makes
loading longer: the first screen took 55 to 108 seconds on the test PC instead of 21.


UPDATING FROM AN OLDER VERSION
------------------------------
Unzip into a new folder; do not unzip over the old version. Then copy from the old folder:
- From VIr 0.6.x:  data\  (your saves and settings) and  game-dir.txt , and, if you have
  them,  user.env  and  controls.ini .
- From Mangrove 0.5.6:  data\ ,  game-dir.txt  and  user.env . user.ps1 is no longer read:
  move its lines to user.env.
Leave  cache\  and  bin\  behind. The first start makes the shaders again once and takes
longer than the later ones.

YOUR OWN SETTINGS
-----------------
- The launcher's settings pages, or F10 in the game (the same settings).
- options.ini: a frame-rate cap and the stream budget.
- user.env: your own LARP_ switches, one NAME=value a line (copy user.example.env).
  It is read after the release's settings (bin\vir-settings.env) and wins.
  Do not edit files in bin\: every update replaces them.

KEYS
----
F9 performance panel, F10 settings menu, F7 first-person view. Keyboard and mouse work
out of the box. Your own keys: copy controls.example.ini to controls.ini and edit it.

IF SOMETHING GOES WRONG
-----------------------
- Logs are in  logs\ . The launcher's Run history page lists each run and opens its log;
  Play.cmd writes logs\play.log.
- "no game-dir.txt" / "no game at ...": run configure.cmd again.
- A crash while shaders build: raise the NVIDIA driver's shader heap once, from an
  Administrator PowerShell in the bin folder:   .\vir.exe nv-profile --mb 2048
- Memory runs out: close other programs. For VRAM pressure, lower stream_budget in options.ini.
- Do NOT delete cache\ or data\. data\ holds your SAVES.
- When the game crashes, its own crash reporter cannot send anything out through VIr. The crash
  files stay on your PC, in data\ .
- Reporting: run  bin\vir.exe zip-logs  and attach the zip from logs\ to an issue at
  https://github.com/Marsietiss/VIr/issues with your card, driver and CPU.
  Please report VIr problems there, not to LarpCity.

LICENCE
-------
VIr is free software under the GNU General Public License, version 3 or later
(LICENSE.txt). The source of this build is the commit BUILD.txt names, at
https://github.com/Marsietiss/VIr . Credits: CREDITS.txt. The other programs' files
in bin\ and their terms: THIRD-PARTY.txt.
