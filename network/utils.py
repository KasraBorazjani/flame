import numpy as np
from collections import defaultdict

def find_dirichlet_solution(labels, n_clients, alpha,
                              client_sizes=None, class_prior="empirical",
                              rng=None):
    """
    Split dataset indices across clients so that *each client* has a Dirichlet-
    distributed class mix (row-wise proportions), while using all data and not
    exceeding class counts.

    Parameters
    ----------
    labels : array-like of shape (N,)
        Class labels (ints or hashables). May be non-contiguous.
    n_clients : int
        Number of clients (K).
    alpha : float or array-like of shape (C,)
        Dirichlet concentration(s). Larger = more uniform; smaller = more skewed.
    client_sizes : None or array-like of shape (K,)
        Desired items per client. Defaults to as-even-as-possible split of N.
        Note: exact row totals may drift slightly due to class stock constraints.
    class_prior : {"empirical", "uniform"} or array-like of shape (C,)
        Base prior for the Dirichlet. "empirical" uses global class frequencies.
    rng : np.random.Generator or None
        Random generator (for reproducibility). If None, np.random.default_rng().

    Returns
    -------
    client_indices : dict[int, list[int]]
        client_id -> list of dataset indices.
    mix_matrix : np.ndarray of shape (K, C)
        Integer allocation matrix A[i, c] used in the final split.
    classes : np.ndarray of shape (C,)
        The sorted unique class labels corresponding to columns of mix_matrix.
    """
    rng = np.random.default_rng() if rng is None else rng
    labels = np.asarray(labels)
    N = len(labels)
    classes, inv = np.unique(labels, return_inverse=True)  # map to 0..C-1
    C = len(classes)
    K = n_clients

    # Per-class index lists
    class_indices = [np.where(inv == c)[0] for c in range(C)]
    class_counts = np.array([len(ix) for ix in class_indices], dtype=int)

    # Desired items per client
    if client_sizes is None:
        base = N // K
        client_sizes = np.full(K, base, dtype=int)
        client_sizes[: N % K] += 1  # distribute the remainder
    else:
        client_sizes = np.asarray(client_sizes, dtype=int)
        if client_sizes.sum() != N:
            raise ValueError("Sum of client_sizes must equal total N.")

    # Dirichlet base (prior over classes)
    if isinstance(class_prior, str):
        if class_prior == "empirical":
            prior = class_counts / class_counts.sum()
        elif class_prior == "uniform":
            prior = np.full(C, 1.0 / C)
        else:
            raise ValueError("class_prior must be 'empirical', 'uniform', or array-like.")
    else:
        prior = np.asarray(class_prior, dtype=float)
        if prior.shape != (C,):
            raise ValueError(f"class_prior must have shape ({C},).")
        prior = prior / prior.sum()

    # Allow alpha to be scalar or per-class
    alpha_vec = np.broadcast_to(alpha, (C,)).astype(float)

    # 1) Draw per-client class proportions (rows)
    P = rng.dirichlet(alpha_vec * prior, size=K)  # shape (K, C)

    # 2) Convert to target counts per client: T[i,c] = p_ic * n_i
    T = P * client_sizes[:, None]  # (K, C), real targets

    # 3) Enforce per-class totals exactly by column scaling + largest remainder
    A = np.zeros_like(T, dtype=int)
    for c in range(C):
        col = T[:, c]
        s = col.sum()
        if s == 0:
            # If all zeros (extremely skewed + small n), dump all this class where it fits:
            # put all into the client with largest desired size remaining
            # (fallback: uniform)
            # Here we just spread uniformly to avoid bias:
            targets = np.zeros(K, dtype=int)
            targets[:class_counts[c]] = 1
            rng.shuffle(targets)
            A[:, c] = targets
            continue

        scaled = col * (class_counts[c] / s)
        floors = np.floor(scaled).astype(int)
        rem = class_counts[c] - floors.sum()
        # largest remainder: give +1 to top 'rem' fractional parts
        fracs = scaled - floors
        order = np.argsort(-fracs)  # descending fractional parts
        alloc = floors.copy()
        if rem > 0:
            alloc[order[:rem]] += 1
        A[:, c] = alloc

    # Optional: You can add one more pass to very lightly adjust rows toward client_sizes
    # while keeping columns fixed, but typically A is fine for FL simulations.

    # 4) Assign concrete indices according to A
    client_indices = defaultdict(list)
    # Shuffle indices within each class to randomize take order
    for c in range(C):
        rng.shuffle(class_indices[c])

    for c in range(C):
        start = 0
        for i in range(K):
            take = A[i, c]
            if take > 0:
                sel = class_indices[c][start:start+take]
                client_indices[i].extend(sel.tolist())
                start += take
        # safety check
        assert start == class_counts[c], f"Column allocation mismatch for class {c}."

    # Optional: shuffle per-client lists
    for i in range(K):
        rng.shuffle(client_indices[i])

    return client_indices, A

