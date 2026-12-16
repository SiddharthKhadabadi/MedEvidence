import time
from .entity_extractor import MedicalEntityExtractor
from .transformer_ner import TransformerEntityExtractor

def test_transformer_ner():
    rule_extractor = MedicalEntityExtractor()
    transformer_extractor = TransformerEntityExtractor()
    samples = ['Patients with type 2 diabetes received 500 mg of metformin for 24 weeks.', 'Semaglutide reduced HbA1c and body weight, but nausea was reported.', 'Empagliflozin improved eGFR in patients with chronic kidney disease.', 'Patients experienced gastrointestinal discomfort, dizziness and acute kidney injury.', 'Treatment with dulaglutide improved glycaemic control in adults.']
    start = time.perf_counter()
    rule_results = [rule_extractor.extract(text) for text in samples]
    rule_time = time.perf_counter() - start
    transformer_extractor.extract(samples[0])
    start = time.perf_counter()
    transformer_results = transformer_extractor.extract_batch(samples)
    transformer_time = time.perf_counter() - start
    for text, rule_entities, transformer_entities in zip(samples, rule_results, transformer_results):
        for entity in rule_entities:
            pass
        for entity in transformer_entities:
            assert text[entity['start']:entity['end']] == entity['text']
    assert len(transformer_results) == len(samples)
