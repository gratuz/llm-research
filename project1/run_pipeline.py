"""Run generate → aggregate → validate in sequence."""
import sys
from harness.generate import main as generate
from harness.aggregate import main as aggregate
from harness.validate import main as validate

cfg = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
generate(cfg)
aggregate(cfg)
validate(cfg)
