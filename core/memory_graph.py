import importlib, sys
_mod = importlib.import_module('modules.memory_graph')
sys.modules[__name__] = _mod

