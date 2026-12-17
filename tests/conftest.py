import numpy as np
import pandas as pd


def make_prices(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n, name="Date")

    def walk(start: float, vol: float) -> np.ndarray:
        return start * np.exp(np.cumsum(rng.normal(0, vol, n)))

    close = walk(1800, 0.01)
    return pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.002, n)),
            "high": close * 1.005,
            "low": close * 0.995,
            "close": close,
            "volume": rng.integers(1000, 5000, n).astype(float),
            "dxy": walk(100, 0.003),
            "tnx": 3 + np.cumsum(rng.normal(0, 0.02, n)),
            "spx": walk(4000, 0.008),
            "vix": walk(20, 0.03),
        },
        index=idx,
    )
