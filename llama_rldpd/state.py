import math


def build_state(
        pruning_rate,
        previous_rate,
        metric,
        compression_ratio,
        step,
        max_steps
):
    """
    LLaMA RL-DPD state:

    [
        pruning_rate,
        delta_rate,
        validation_metric,
        log_compression,
        progress
    ]

    """

    delta_rate = (
        pruning_rate -
        previous_rate
    )


    progress = (
        step /
        max(1, max_steps)
    )


    state = [

        float(pruning_rate),

        math.tanh(
            delta_rate * 10
        ),

        float(metric),

        math.log(
            max(compression_ratio,1e-8)
        ),

        math.exp(
            -3*progress
        )

    ]


    return state