"""Test suite for the :mod:`cellseg` package.

This file makes ``tests`` an importable package so static analysis resolves the
modules as ``tests.test_*``. Without it they resolve as top-level ``test_*``,
which both defeats per-directory tool configuration and risks basename
collisions between test modules.
"""
