import numpy as np


def compute_reward(
        student_metric,
        teacher_metric,
        baseline_metric,
        pruning_rate,
        alpha=0.9,
        beta=0.1
):


    """
    RL-DPD Reward


    Aval =
    (Astudent-Abaseline)
    /
    (Ateacher-Abaseline)


    R =
    alpha*Aval
    +
    beta*ln(C)

    """


    # performance term

    denom = (
        teacher_metric
        -
        baseline_metric
    )


    if abs(denom)<1e-8:

        Aval=0.0

    else:

        Aval=(
            student_metric
            -
            baseline_metric
        ) / denom


    Aval=max( -1.0, min( 1.0, Aval ) )


    # compression

    C=1.0/(1-pruning_rate)

    lnC=np.log(C)

    if Aval<0:

        lnC=0.0


    reward=(

        alpha*Aval
        +
        beta*lnC

    )


    return float(reward),{

        "Aval":Aval,

        "lnC":lnC,

        "reward":reward

    }