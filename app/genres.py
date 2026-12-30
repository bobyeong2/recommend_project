def parse_genres(genres):
    if not genres:
        return set()
    if isinstance(genres, str):
        return set(genres.split("|"))
    return set(genres)


def jaccard_similarity(genres1, genres2):
    if not genres1 or not genres2:
        return 0.0
    intersection = len(genres1 & genres2)
    union = len(genres1 | genres2)
    return intersection / union if union > 0 else 0.0
