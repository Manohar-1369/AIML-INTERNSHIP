#!/usr/bin/env bash

ffmpeg -i video.mp4 -vf fps=30 frame_%04d.png
