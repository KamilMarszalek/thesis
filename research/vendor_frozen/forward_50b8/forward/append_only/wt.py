"""Load the worktree TREND-DESIGN-0 modules by file path (the main checkout owns the `research` package name in this process)."""
import importlib.util
import sys
import types
from pathlib import Path

WT = Path(__file__).resolve().parents[2]


def trend_module():
    if 'research.carry.trend' in sys.modules:
        return sys.modules['research.carry.trend']
    import research  # main checkout package
    pkg = sys.modules.get('research.carry') or types.ModuleType('research.carry')
    pkg.__path__ = [str(WT / 'research/carry')]
    sys.modules['research.carry'] = pkg
    research.carry = pkg
    for name in ('engine', 'trend'):
        spec = importlib.util.spec_from_file_location(f'research.carry.{name}', WT / f'research/carry/{name}.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f'research.carry.{name}'] = mod
        spec.loader.exec_module(mod)
        setattr(pkg, name, mod)
    return sys.modules['research.carry.trend']
