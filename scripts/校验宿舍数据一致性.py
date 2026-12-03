# -*- coding: utf-8 -*-
"""Validate the one dorm catalog and both supported 3D viewers."""
from pathlib import Path
from runpy import run_path
run_path(str(Path(__file__).with_name("sync_scene_catalog.py")), run_name="__main__")
