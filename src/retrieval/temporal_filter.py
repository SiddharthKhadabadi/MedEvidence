import re


class TemporalFilter:

    def extract_year_range(self, query):

        query = query.lower()

        # Between two years
        match = re.search(
            r"\b(?:between|from)\s+(\d{4})\s+"
            r"(?:and|to)\s+(\d{4})\b",
            query
        )

        if match:
            start, end = map(int, match.groups())
            return min(start, end), max(start, end)

        # After a particular year
        match = re.search(r"\bafter\s+(\d{4})\b", query)

        if match:
            return int(match.group(1)) + 1, None

        # Since a particular year
        match = re.search(r"\bsince\s+(\d{4})\b", query)

        if match:
            return int(match.group(1)), None

        # Before a particular year
        match = re.search(r"\bbefore\s+(\d{4})\b", query)

        if match:
            return None, int(match.group(1)) - 1

        # Until a particular year
        match = re.search(
            r"\b(?:until|through)\s+(\d{4})\b",
            query
        )

        if match:
            return None, int(match.group(1))

        # A specific year
        match = re.search(r"\b(?:19|20)\d{2}\b", query)

        if match:
            year = int(match.group())
            return year, year

        return None, None

    def filter(self, results, query):

        start_year, end_year = self.extract_year_range(query)

        if start_year is None and end_year is None:
            return results

        filtered = []

        for result in results:

            year = result.get("year")

            if year is None:
                continue

            try:
                year = int(year)
            except (ValueError, TypeError):
                continue

            if start_year is not None and year < start_year:
                continue

            if end_year is not None and year > end_year:
                continue

            filtered.append(result)

        return filtered