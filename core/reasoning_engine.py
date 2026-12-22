import importlib, sys
_mod = importlib.import_module('modules.reasoning_engine')
sys.modules[__name__] = _mod

