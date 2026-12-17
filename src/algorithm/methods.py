"""All methods the runner knows: key -> (method_name for the output meta, uses_rpm, function(inp) -> outputs)."""
from .baseline import METHODS as BASELINES
from .rpm_notch import METHODS as TEAM

METHODS = {**BASELINES, **TEAM}
