from typing import List, Set, Tuple, Optional
import random
import math

import os
import math
import random
from typing import List, Set, Tuple, Optional


# ---------- your generator ----------
def generate_set_cover_by_high_degree_rate(
    m: int,
    n: int,
    epsilon: float,
    high_degree_rate: float,
    *,
    seed: Optional[int] = None,
    avoid_duplicate_sets: bool = True,
) -> Tuple[int, int, List[Set[int]], int]:

    if m <= 0 or n <= 0:
        return 0, n, [], 0

    rng = random.Random(seed)
    U = list(range(n))

    threshold = math.ceil((epsilon ** -2) * 4 * math.sqrt(20) * math.sqrt(n))
    threshold = min(threshold, n)
    num_high = round(high_degree_rate * m)

    S: List[Set[int]] = []
    seen = set()

    def add_unique_set(size_i: int):
        for _ in range(300):
            s = set(rng.sample(U, size_i))

            if not avoid_duplicate_sets:
                S.append(s)
                return

            fs = frozenset(s)
            if fs not in seen:
                seen.add(fs)
                S.append(s)
                return

        S.append(set(rng.sample(U, size_i)))

    for i in range(m):
        if i < num_high:
            size_i = rng.randint(threshold, n)
        else:
            max_low = max(1, threshold - 1)
            size_i = rng.randint(1, max_low)

        add_unique_set(size_i)

    rng.shuffle(S)

    return m, n, S, threshold


# ---------- writer ----------
def write_sets(filename, S):
    with open(filename, "w") as f:
        for Si in S:
            f.write(" ".join(map(str, sorted(Si))) + "\n")


# ---------- main pipeline ----------
def generate_and_save_all_rates(
    folder: str,
    m: int,
    n: int,
    epsilon: float,
    *,
    seed: Optional[int] = None
):
    os.makedirs(folder, exist_ok=True)

    for rate in [1/100, 2/100, 3/100, 4/100, 5/100]:

        for j in range(5):
            m_, n_, S, threshold = generate_set_cover_by_high_degree_rate(
                m=m,
                n=n,
                epsilon=epsilon,
                high_degree_rate=rate,
                seed=None if seed is None else seed + j
            )

            S_list = [sorted(list(s)) for s in S]

            filename = (
    f"n_{n}_m_{m}"
    f"_eps_{epsilon}"
    f"_rate_{rate}"
    f"_instance_{j}.txt"
)
            path = os.path.join(folder, filename)

            write_sets(path, S_list)

            print(f"Saved: {path} | threshold={threshold}")

# generate_and_save_all_rates("DataGenerated_data",100,1000000,0.2)