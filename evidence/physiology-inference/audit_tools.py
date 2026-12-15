"""Select this study's audit when the older experiment is also on the import path."""
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path

spec=spec_from_file_location('physiology_audit',Path(__file__).with_name('audit.py'))
audit=module_from_spec(spec)
spec.loader.exec_module(audit)
same,reproduce,result=audit.same,audit.reproduce,audit.result
