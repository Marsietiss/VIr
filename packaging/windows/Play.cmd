@echo off
rem VIr 0.7.0: starts the game without the launcher window (VIr.exe is the usual way).
rem First time: run configure.cmd (it names your game folder in game-dir.txt).
rem Play.cmd -SeriesS starts the game as an Xbox Series S; -Intro keeps the intro video.
title VIr 0.7.0
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bin\launch.ps1" %*
pause
