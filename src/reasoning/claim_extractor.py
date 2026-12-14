import re

from src.extraction.entity_extractor import (
    MedicalEntityExtractor
)


class ClaimExtractor:

    OUTCOME_ALIASES = {
        "glycated hemoglobin": "hba1c",
        "glycated haemoglobin": "hba1c",
        "weight loss": "body weight",
        "blood sugar": "blood glucose",
        "renal function": "kidney function",
        "glomerular filtration rate": "gfr"
    }

    POPULATION_PATTERNS = {
        "older_adults": (
            r"\b(older adults|elderly|"
            r"older patients|older people)\b"
        ),

        "children": (
            r"\b(children|child|"
            r"pediatric|paediatric)\b"
        ),

        "adults": r"\badults\b"
    }

    SPECIES_PATTERNS = {
        "animal": (
            r"\b(mice|mouse|rats|rat|"
            r"murine|rodent|rodents)\b"
        ),

        "human": (
            r"\b(humans|human|patients|"
            r"participants|children|adults)\b"
        )
    }

    def __init__(self):

        self.entity_extractor = MedicalEntityExtractor()

    def get_entities(self, entities, labels):

        return sorted({
            entity["text"].lower()
            for entity in entities
            if entity["label"] in labels
        })

    def extract_direction(self, text):

        if re.search(
            r"\b(no significant|not significantly|"
            r"did not|failed to|no reduction|"
            r"no increase|no change)\b",
            text
        ):
            return "no_effect_reported"

        decrease = bool(re.search(
            r"\b(reduce\w*|reduction\w*|"
            r"decreas\w*|lower\w*|declin\w*)\b",
            text
        ))

        increase = bool(re.search(
            r"\b(increas\w*|elevat\w*|"
            r"rose|rise|higher)\b",
            text
        ))

        if decrease and increase:
            return "mixed"

        if decrease:
            return "decrease"

        if increase:
            return "increase"

        if re.search(
            r"\b(improv\w*|preserv\w*)\b",
            text
        ):
            return "improvement"

        return "unknown"

    def extract_durations(self, text):

        durations = []

        number_words = {
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "six": 6,
            "twelve": 12
        }

        pattern = (
            r"\b(\d+(?:\.\d+)?|one|two|three|"
            r"four|six|twelve)\s*[- ]?\s*"
            r"(days?|weeks?|months?|years?)\b"
        )

        factors = {
            "day": 1,
            "week": 7,
            "month": 30,
            "year": 365
        }

        for value, unit in re.findall(pattern, text):

            if value in number_words:
                number = number_words[value]
            else:
                number = float(value)

            unit = unit.rstrip("s")

            durations.append(
                number * factors[unit]
            )

        if re.search(r"\bfirst week\b", text):
            durations.append(7)

        if re.search(r"\bfirst month\b", text):
            durations.append(30)

        return sorted(set(durations))

    def extract(self, statement):

        text = statement.lower()

        entities = self.entity_extractor.extract(
            statement
        )

        drugs = self.get_entities(
            entities,
            {"DRUG"}
        )

        outcomes = self.get_entities(
            entities,
            {"OUTCOME", "ADVERSE_EVENT"}
        )

        outcomes = sorted({
            self.OUTCOME_ALIASES.get(
                outcome,
                outcome
            )
            for outcome in outcomes
        })

        populations = [
            population
            for population, pattern
            in self.POPULATION_PATTERNS.items()
            if re.search(pattern, text)
        ]

        if "older_adults" in populations:

            populations = [
                population
                for population in populations
                if population != "adults"
            ]

        species = [
            species
            for species, pattern
            in self.SPECIES_PATTERNS.items()
            if re.search(pattern, text)
        ]

        if re.search(
            r"\b(combination|combined|"
            r"co-administration|add-on)\b",
            text
        ):

            treatment = "combination"

        elif re.search(
            r"\b(monotherapy|alone)\b",
            text
        ):

            treatment = "monotherapy"

        else:

            treatment = "unknown"

        uncertain = bool(re.search(
            r"\b(may|might|could|possibly|"
            r"suggest\w*|hypothesi\w*)\b",
            text
        ))

        return {
            "statement": statement,

            "drugs": drugs,

            "outcomes": outcomes,

            "populations": populations,

            "species": species,

            "durations_days":
                self.extract_durations(text),

            "direction":
                self.extract_direction(text),

            "treatment": treatment,

            "uncertain": uncertain
        }