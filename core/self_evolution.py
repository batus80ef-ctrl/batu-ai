import importlib, sys
_mod = importlib.import_module('modules.self_evolution')
sys.modules[__name__] = _mod

