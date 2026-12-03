"""Prepare the arithmetic and gold-prefix prompts for each model."""
from looping.data_io import prepare_suites

MODELS = {
    "olmo": "smcleish/Recurrent-OLMo-2-0425-train-recurrence-32",
    "tinyllama": "smcleish/Recurrent-TinyLlama-3T-train-recurrence-32",
}


if __name__ == "__main__":
    prepare_suites(MODELS)
