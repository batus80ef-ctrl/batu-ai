import importlib, sys
_mod = importlib.import_module('modules.web_researcher')
sys.modules[__name__] = _mod

