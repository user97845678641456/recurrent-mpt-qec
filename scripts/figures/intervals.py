"""Exact two-sided marginal intervals for independent test windows."""
from scipy.stats import beta


def failure_interval(failures, frames, protocol, confidence=0.95):
    if not 0 <= failures <= frames or frames < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid counts or confidence level")
    if protocol == "fixed_failures":
        if not failures:
            raise ValueError("A stopping event is required")
        # P_p(T <= n) = P_p(Bin(n,p) >= r).
        # P_p(T >= n) = P_p(Bin(n-1,p) <= r-1).
        upper_a = failures
    elif protocol == "fixed_frames":
        upper_a = failures + 1
    else:
        raise ValueError(f"Unknown sampling protocol: {protocol}")
    tail = (1 - confidence) / 2
    lo = beta.ppf(tail, failures, frames - failures + 1) if failures else 0.0
    hi = beta.isf(tail, upper_a, frames - failures) if failures < frames else 1.0
    return failures / frames, float(lo), float(hi)
