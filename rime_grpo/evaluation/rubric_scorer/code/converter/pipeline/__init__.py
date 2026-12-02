"""Batch runner for the frozen converter (../converter): captioner descriptions -> schema 3.2 claims JSON, one
OpenRouter call per (clip, group), resumable state in one SQLite file per captioner.

This is updated_dataset/pipeline (the runner that built dataset_22k.sqlite) with only its input and output changed:
it reads a captioner's prediction file instead of the 22k ids CSV + the GT database, and writes a claims JSONL for
the benchmark. The request, the retry loop, the adaptive concurrency, the parsing and the post-processing are the same.
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # benchmarking_converter/
if HERE not in sys.path:
    sys.path.insert(0, HERE)                                                 # the `converter` package
