#!/usr/bin/env bash

ffmpeg -i output.mp4 -i music.mp3 -c:v copy -c:a aac -shortest final_output.mp4
