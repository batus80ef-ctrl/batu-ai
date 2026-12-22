import importlib, sys
_mod = importlib.import_module('modules.os_bridge')
sys.modules[__name__] = _mod

