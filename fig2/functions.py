import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols

def omega_squared_one_way(groups):
    """
    One-way omega-squared PEV.
    """
    all_data = np.concatenate(groups)
    grand_mean = all_data.mean()

    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_within = sum(((g - g.mean()) ** 2).sum() for g in groups)

    df_between = len(groups) - 1
    df_within = len(all_data) - len(groups)

    mse = ss_within / df_within
    ss_total = ss_between + ss_within

    with np.errstate(invalid="ignore"):  # suppress 0/0 warning
        omega2 = (ss_between - df_between * mse) / (ss_total + mse)
        
    return omega2 * 100
    
def omega_squared_two_way(df, effect):
    """
    Compute omega-squared PEV for a given ANOVA effect.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain columns: 'y', 'A', 'B'
    effect : str
        One of ['A', 'B', 'A:B']

    Returns
    -------
    omega2 : float
    """
    model = ols("y ~ C(A) * C(B)", data=df).fit()
    anova = sm.stats.anova_lm(model, typ=2)

    ss_effect = anova.loc[effect, "sum_sq"]
    df_effect = anova.loc[effect, "df"]
    ss_error = anova.loc["Residual", "sum_sq"]
    df_error = anova.loc["Residual", "df"]

    mse = ss_error / df_error
    ss_total = anova["sum_sq"].sum()

    omega2 = (ss_effect - df_effect * mse) / (ss_total + mse)
    return omega2 * 100  # to percentage

def sliding_window_pev_ins_within_ctx(data, ins, win_size=200, step_size=20):
    """
    Parameters
    ----------
    data : ndarray
        Shape (n_trials_ctx, n_time)
    ins : ndarray
        Shape (n_trials_ctx,), values 0/1

    Returns
    -------
    pev_ins : ndarray
        Shape (n_windows,)
    """
    n_trials, n_time = data.shape
    starts = np.arange(0, n_time - win_size + 1, step_size)

    inss = np.unique(ins)

    pev_ins = np.zeros(len(starts))

    for i, start in enumerate(starts):
        y = data[:, start:start + win_size].mean(axis=1)

        groups = [
            y[ins == inss[0]],
            y[ins == inss[1]],
        ]

        pev_ins[i] = omega_squared_one_way(groups)

    return pev_ins

def sliding_window_pev_two_way(data, factor_a, factor_b, win_size=200, step_size=20):
    """
    Parameters
    ----------
    data : ndarray
        Shape (n_trials, n_timepoints)
    factor_a : ndarray
        Shape (n_trials,)
    factor_b : ndarray
        Shape (n_trials,)

    Returns
    -------
    pev_A : ndarray
    pev_B : ndarray
    pev_interaction : ndarray
        Shape (n_windows,)
    """
    n_trials, n_time = data.shape
    starts = np.arange(0, n_time - win_size + 1, step_size)

    pev_A = np.zeros(len(starts))
    pev_B = np.zeros(len(starts))
    pev_AB = np.zeros(len(starts))

    for i, start in enumerate(starts):
        window_data = data[:, start:start + win_size].mean(axis=1)

        df = pd.DataFrame({
            "y": window_data,
            "A": factor_a,
            "B": factor_b
        })

        pev_A[i] = omega_squared_two_way(df, "C(A)")
        pev_B[i] = omega_squared_two_way(df, "C(B)")
        pev_AB[i] = omega_squared_two_way(df, "C(A):C(B)")

    return pev_A, pev_B, pev_AB

def balance_trials_2x2(data, ctx, ins, random_state=None):
    """
    Randomly resample trials to balance a 2x2 design.

    Parameters
    ----------
    data : xarray
        Shape (n_units, n_trials, n_time)
    ctx : ndarray
        Shape (n_trials,), values 0/1
    ins : ndarray
        Shape (n_trials,), values 0/1
    random_state : int or None

    Returns
    -------
    data_bal : ndarray
        Shape (n_units, n_balanced_trials, n_time)
    ctx_bal : ndarray
    ins_bal : ndarray
    """
    rng = np.random.default_rng(random_state)

    # indices per condition
    cond_idx = {}
    ctxs = np.unique(ctx)
    inss = np.unique(ins)
    for ictx, c in enumerate(ctxs):
        for iins, i in enumerate(inss):
            cond_idx[(ictx, iins)] = np.where((ctx == c) & (ins == i))[0]

    # minimum trial count across conditions
    n_min = min(len(v) for v in cond_idx.values())

    # resample
    sel_idx = []
    for key, idx in cond_idx.items():
        sel = rng.choice(idx, size=n_min, replace=False)
        sel_idx.append(sel)

    sel_idx = np.concatenate(sel_idx)
    rng.shuffle(sel_idx)

    data_bal = data.isel(trial=sel_idx)
    ctx_bal = ctx[sel_idx]
    ins_bal = ins[sel_idx]

    return data_bal, ctx_bal, ins_bal

def process_single_permutation_ins_within_ctx(
    iperm,
    data_bal_array,
    ctx_bal,
    ins_bal,
    win_size,
    step_size,
    random_state=None,
):
    """
    Parameters
    ----------
    data : ndarray
        Shape (n_units, n_trials, n_time)
    ctx, ins : ndarray
        Shape (n_trials,)
    """

    nunit, ntrl, nt = data_bal_array.shape
    
    pev_ctx0 = []
    pev_ctx1 = []

    for i in range(nunit):
        # ctx = 0
        mask0 = ctx_bal == "defer"
        pev0 = sliding_window_pev_ins_within_ctx(
            data_bal_array[i, mask0, :],
            ins_bal[mask0],
            win_size,
            step_size
        )
        pev_ctx0.append(pev0)

        # ctx = 1
        mask1 = ctx_bal == "prepare"
        pev1 = sliding_window_pev_ins_within_ctx(
            data_bal_array[i, mask1, :],
            ins_bal[mask1],
            win_size,
            step_size
        )
        pev_ctx1.append(pev1)

    return (
        np.stack(pev_ctx0),  # shape (n_units, n_windows)
        np.stack(pev_ctx1),
    )

def process_single_permutation(iperm, data_bal_array, ctx_bal, ins_bal, win_size, step_size):
    """Process a single permutation"""
    nunit, ntrl, nt = data_bal_array.shape
    
    pev_ctx = []
    pev_ins = []
    pev_int = []
    
    for i in range(nunit):
        ctx_i, ins_i, int_i = sliding_window_pev_two_way(
            data_bal_array[i],
            ctx_bal,
            ins_bal,
            win_size=win_size,
            step_size=step_size
        )
        pev_ctx.append(ctx_i)
        pev_ins.append(ins_i)
        pev_int.append(int_i)
    
    return (
        np.stack(pev_ctx, axis=0),
        np.stack(pev_ins, axis=0),
        np.stack(pev_int, axis=0)
    )

def process_single_permutation_wrapper(iperm, data, ctx, ins, align, win_size, step_size, context):
    """Wrapper that includes the balancing step"""
    # Resample the trials
    data_bal, ctx_bal, ins_bal = balance_trials_2x2(data, ctx, ins)
    data_bal_array = data_bal[align].values

    if context == "all":
        return process_single_permutation(
            iperm, data_bal_array, ctx_bal, ins_bal, win_size, step_size
        )
    elif context == "split":
        return process_single_permutation_ins_within_ctx(
            iperm, data_bal_array, ctx_bal, ins_bal, win_size, step_size
        )