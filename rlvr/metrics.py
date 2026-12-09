"""Pass-at-k and paired, family-stratified intervals."""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    from math import comb

    if any(type(x) is not int for x in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Invalid sample counts")
    total = comb(n, k)
    return (total - comb(n - c, k)) / total


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    from collections import defaultdict
    from math import ceil, isfinite
    from random import Random
    from statistics import fmean

    if (not all(isinstance(x, dict) for x in (a, b, families)) or not a
            or a.keys() != b.keys() or a.keys() != families.keys()
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("Invalid paired inputs")
    groups = defaultdict(list)
    for uid, family in families.items():
        if not all(isinstance(x, str) and x for x in (uid, family)):
            raise ValueError("Invalid ID or family")
        if not all(type(x) in (int, float) and isfinite(x) for x in (a[uid], b[uid])):
            raise ValueError("Invalid observation")
        groups[family].append(uid)

    # Resample paired differences within each family, retaining family sizes.
    strata = [[a[i] - b[i] for i in sorted(groups[f])] for f in sorted(groups)]
    point = fmean(x for group in strata for x in group)
    rng = Random(seed)
    samples = []
    for _ in range(iters):
        samples.append(fmean(group[rng.randrange(len(group))]
                             for group in strata for _ in group))
    samples.sort()
    return point, samples[ceil(0.025 * iters) - 1], samples[ceil(0.975 * iters) - 1]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    from collections import defaultdict
    from collections.abc import Sequence
    from statistics import fmean

    if (not isinstance(rows, list) or not isinstance(k_list, Sequence)
            or isinstance(k_list, (str, bytes))
            or any(type(k) is not int or k < 1 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("Invalid rows or k values")

    groups = defaultdict(dict)
    for row in rows:
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(key), str) or not row[key]
                       for key in ("checkpoint", "family", "id"))
                or any(type(row.get(key)) is not bool
                       for key in ("greedy", "formatted", "truncated"))
                or any(type(row.get(key)) is not int or row[key] < 0
                       for key in ("sample_idx", "length", "correct"))
                or row["correct"] > 1):
            raise ValueError("Invalid completion")
        group = groups[row["checkpoint"], row["id"]]
        if row["sample_idx"] in group:
            raise ValueError("Duplicate sample index")
        group[row["sample_idx"]] = row

    by_model = defaultdict(lambda: defaultdict(list))
    for (model, uid), indexed in groups.items():
        batch = list(indexed.values())
        families = {r["family"] for r in batch}
        regular = [r for r in batch if not r["greedy"]]
        greedy = [r for r in batch if r["greedy"]]
        if (len(families) != 1 or len(greedy) != 1 or not regular
                or any(k > len(regular) for k in k_list)):
            raise ValueError("Inconsistent family or sample counts")
        hits = sum(r["correct"] for r in regular)
        scores = {f"pass_at_{k}": pass_at_k(len(regular), hits, k) for k in k_list}
        scores["greedy_accuracy"] = greedy[0]["correct"]
        by_model[model][batch[0]["family"]].append((scores, batch))

    def aggregate(items):
        # Each task contributes equally to pass@k. Other rates use every row.
        result = {key: fmean(scores[key] for scores, _ in items) for key in items[0][0]}
        for key, field in (("format_rate", "formatted"), ("truncation_rate", "truncated"),
                           ("mean_length", "length")):
            result[key] = fmean(r[field] for _, batch in items for r in batch)
        return result

    output = {}
    for model, families in sorted(by_model.items()):
        summary = aggregate([item for group in families.values() for item in group])
        summary["by_family"] = {f: aggregate(families[f]) for f in sorted(families)}
        output[model] = summary
    return output
