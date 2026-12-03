"""Prepare the arithmetic and gold-prefix prompts for each model."""
from looping.data_io import prepare_suites

MODELS = {
    "14b": "ByteDance/Ouro-1.4B",
    "26b": "ByteDance/Ouro-2.6B",
}


if __name__ == "__main__":
    prepare_suites(MODELS)
