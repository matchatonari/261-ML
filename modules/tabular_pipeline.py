"""Compatibility entry point for the complete tabular workflow."""

try:
    from .tabular_experiments import make_pipeline, run_tabular_pipeline
except ImportError:
    from tabular_experiments import make_pipeline, run_tabular_pipeline

__all__ = ["make_pipeline", "run_tabular_pipeline"]

if __name__ == "__main__":
    run_tabular_pipeline("data/tabular", ".")
