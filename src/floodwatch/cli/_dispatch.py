"""Lazy subcommand dispatcher so ``floodwatch --help`` never triggers heavy torch imports."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Mapping


def run_group(
    group_name: str,
    usage: str,
    commands: Mapping[str, str],
    argv: list[str],
    *,
    nested: Mapping[str, Mapping[str, str]] | None = None,
) -> int:
    if not argv or argv[0] in {"-h", "--help"}:
        print(usage)
        return 0
    cmd, rest = argv[0], argv[1:]
    if nested and cmd in nested:
        sub_map = nested[cmd]
        if not rest or rest[0] in {"-h", "--help"}:
            print(usage)
            return 0
        sub, sub_rest = rest[0], rest[1:]
        mod_path = sub_map.get(sub)
        if mod_path is None:
            print(f"unknown {group_name} {cmd} subcommand: {sub}\n\n{usage}", file=sys.stderr)
            return 2
        mod = importlib.import_module(mod_path)
        rc = mod.main(sub_rest)
        return 0 if rc is None else int(rc)

    mod_path = commands.get(cmd)
    if mod_path is None:
        print(f"unknown {group_name} command: {cmd}\n\n{usage}", file=sys.stderr)
        return 2
    mod = importlib.import_module(mod_path)
    rc = mod.main(rest)
    return 0 if rc is None else int(rc)
