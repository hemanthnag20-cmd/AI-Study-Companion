"""Study planner: turns quiz weaknesses + an exam date into a day-by-day plan."""
import datetime as dt


def make_plan(topics, due_count, exam_date, minutes_per_day=90, today=None):
    """topics: [{'topic','accuracy','attempts'}]. Returns a list of days: {'date','tasks':[{'task','minutes'}]}."""
    today = today or dt.date.today()
    exam = dt.date.fromisoformat(exam_date) if isinstance(exam_date, str) else exam_date
    days_left = (exam - today).days
    if days_left <= 0:
        raise ValueError("The exam date must be in the future.")
    block = max(5, int(minutes_per_day * 0.4) // 5 * 5)          # two topic blocks per study day
    quiz_min = max(5, (minutes_per_day - 2 * block) // 5 * 5)    # the rest is mixed retrieval practice
    study_days = max(1, days_left - 1)                           # the last day is a light review

    plan = []
    if not topics:
        names, weights = ["General revision"], [1.0]
    else:
        names = [t["topic"] for t in topics]
        weights = [(1 - t["accuracy"]) + 0.15 for t in topics]   # weaker topic = more time, nobody gets zero
    total_blocks = study_days * 2
    share = [w / sum(weights) for w in weights]
    counts = [max(1, round(s * total_blocks)) for s in share]
    order = sorted(range(len(names)), key=lambda i: -weights[i])
    while sum(counts) > total_blocks and any(c > 1 for c in counts):
        i = max((i for i in range(len(counts)) if counts[i] > 1), key=lambda i: -order.index(i))
        counts[i] -= 1
    while sum(counts) < total_blocks:
        counts[order[sum(counts) % len(order)]] += 1

    queue, remaining = [], counts[:]            # interleave so each topic is revisited on different days
    while any(remaining):
        for i in order:
            if remaining[i]:
                queue.append(names[i])
                remaining[i] -= 1
    for d in range(study_days):
        tasks = [{"task": f"Study: {queue[(2 * d + k) % len(queue)]}", "minutes": block} for k in range(2)]
        tasks.append({"task": "Mixed quiz on all topics (retrieval practice)", "minutes": quiz_min})
        if d == 0 and due_count:
            tasks.insert(0, {"task": f"Review {due_count} due flashcard question(s)", "minutes": 10})
        plan.append({"date": (today + dt.timedelta(days=d)).isoformat(), "tasks": tasks})
    plan.append({"date": (today + dt.timedelta(days=study_days)).isoformat(),
                 "tasks": [{"task": "Light review of weakest topics, then rest", "minutes": min(45, minutes_per_day)}]})
    return plan
