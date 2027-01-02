import pandas as pd


def capped(cap, limit):
    """Tỷ trọng theo vốn hóa, mã nào vượt trần thì cắt, phần thừa chia lại cho các mã còn lại."""
    if len(cap) * limit < 1:
        raise ValueError("trần quá thấp, không chia hết 100%")
    fixed = pd.Series(dtype=float)
    free = cap.astype(float)
    while True:
        w = free / free.sum() * (1 - fixed.sum())
        over = w[w > limit + 1e-12]
        if over.empty:
            return pd.concat([fixed, w])
        fixed = pd.concat([fixed, pd.Series(limit, index=over.index)])
        free = free.drop(over.index)


w = capped(pd.Series({"A": 500, "B": 300, "C": 100, "D": 60, "E": 40}), 0.30)
print(w.round(3).to_dict(), " tổng", round(w.sum(), 6))
