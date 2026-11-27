"""Check modules for all gates, namespaced by ID prefix (DATA_* for Gate 0).

Each module self-registers via @research.core.registry.register_check at
import time. research.core.registry.discover_checks() imports every module
in this package via pkgutil — add a check by adding a file here, no other
change required.
"""
