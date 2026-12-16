from .text_cleaner import clean_text, lexical_tokenize, semantic_preprocess

def test_preprocessing():
    samples = ['Metformin did not significantly reduce HbA1c.', 'Semaglutide reduced body weight by 8.5%.', 'Empagliflozin improved kidney outcomes in patients with type 2 diabetes.', 'Patients received 500 mg of metformin twice daily.', 'The difference was statistically significant (p < 0.05).']
    for text in samples:
        pass
    assert 'not' in lexical_tokenize(samples[0])
    assert '8.5%' in lexical_tokenize(samples[1])
    assert '500' in lexical_tokenize(samples[3])
    assert '0.05' in lexical_tokenize(samples[4])

