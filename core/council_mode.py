import importlib, sys
_mod = importlib.import_module('modules.council_mode')
sys.modules[__name__] = _mod

