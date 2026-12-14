
import re


MEDICAL_DICTIONARY = {
    "DRUG": [
        "metformin",
        "semaglutide",
        "empagliflozin",
        "dapagliflozin",
        "canagliflozin",
        "liraglutide",
        "tirzepatide",
        "finerenone",
        "sitagliptin",
        "insulin",
        "placebo"
    ],

    "DISEASE": [
        "type 2 diabetes mellitus",
        "type 2 diabetes",
        "T2DM",
        "T2D",
        "chronic kidney disease",
        "CKD",
        "cardiovascular disease",
        "heart failure",
        "obesity",
        "hypertension",
        "peripheral artery disease",
        "peripheral arterial disease"
    ],

    "OUTCOME": [
        "HbA1c",
        "glycated hemoglobin",
        "glycated haemoglobin",
        "blood glucose",
        "fasting plasma glucose",
        "body weight",
        "BMI",
        "eGFR",
        "glomerular filtration rate",
        "albuminuria",
        "mortality",
        "cardiovascular events",
        "muscle strength",
        "kidney function",
        "renal function",
        "weight loss",
        "blood sugar",
        "blood pressure",
        "heart health",
        "cardiovascular mortality",
        "all-cause mortality",
        "cardiovascular death",
        "weight reduction",
        "body mass",
        "UACR",
        "urinary albumin-to-creatinine ratio",
    ],

    "ADVERSE_EVENT": [
        "nausea",
        "vomiting",
        "diarrhea",
        "diarrhoea",
        "hypoglycemia",
        "hypoglycaemia",
        "pancreatitis",
        "dehydration",
        "ketoacidosis",
        "genital infection"
    ],

    "POPULATION": [
        "older adults",
        "elderly patients",
        "healthy subjects",
        "healthy volunteers",
        "adults",
        "children",
        "pregnant women",
        "mice",
        "rats"
    ]
}


REGEX_PATTERNS = {
    "DOSAGE": (
        r"\b\d+(?:\.\d+)?\s*"
        r"(?:mg/kg|mg|mcg|μg|µg|g)\b"
    ),

    "DURATION": (
        r"\b\d+(?:\.\d+)?\s*"
        r"(?:hours?|days?|weeks?|months?|years?)\b"
    ),

    "STATISTIC": (
        r"\bp\s*[<>=≤≥]\s*\d+(?:\.\d+)?"
        r"|\b\d+(?:\.\d+)?%"
    )
}


class MedicalEntityExtractor:

    def __init__(self):

        self.patterns = []

        for label, terms in MEDICAL_DICTIONARY.items():

            terms = sorted(
                terms,
                key=len,
                reverse=True
            )

            pattern = (
                r"(?<!\w)(?:"
                + "|".join(
                    re.escape(term)
                    for term in terms
                )
                + r")(?!\w)"
            )

            self.patterns.append(
                (
                    label,
                    re.compile(
                        pattern,
                        re.IGNORECASE
                    )
                )
            )

        for label, pattern in REGEX_PATTERNS.items():

            self.patterns.append(
                (
                    label,
                    re.compile(
                        pattern,
                        re.IGNORECASE
                    )
                )
            )

    def extract(self, text):

        entities = []

        for label, pattern in self.patterns:

            for match in pattern.finditer(text):

                entities.append({
                    "text": match.group(),
                    "label": label,
                    "start": match.start(),
                    "end": match.end(),
                    "method": "rule_based"
                })

        entities.sort(
            key=lambda entity: entity["start"]
        )

        return entities
