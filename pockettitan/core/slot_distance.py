"""Prioritize unused, exactly sized read buffers for upcoming model layers."""


def distances(sizes):
    """For each layer, count transitions between size classes until each class is needed."""
    result = []
    sizes = list(sizes)
    for i in range(len(sizes)):
        row = {}
        previous = None
        distance = -1
        for size in sizes[i:] + sizes[:i]:
            if size != previous:
                distance += 1
                previous = size
            row.setdefault(size, distance)
        result.append(row)
    return result


def victim(pool, incoming, distance):
    """Drop the most distant type, penalizing redundant copies by two transitions each.

    Returning the incoming size rejects the new buffer. Never choose an empty bucket.
    """
    drop = incoming
    worst = distance[incoming] + 2 * (len(pool.get(incoming, ())) + 1)
    for size, slots in pool.items():
        if slots and size != incoming:
            score = distance[size] + 2 * len(slots)
            if score > worst:
                drop, worst = size, score
    return drop


def make_room(pool, incoming, distance, deficit):
    """Release complete idle slots only when enough bytes can be reclaimed."""
    removed = []
    freed = 0
    while freed < deficit:
        size = victim(pool, incoming, distance)
        if size == incoming:
            for key, slot in reversed(removed):
                pool[key].append(slot)
            return 0, 0
        removed.append((size, pool[size].pop()))
        freed += size
    return freed, len(removed)
