from baseline.annotator import _nlp, _copular_candidates
text = '''It is a truth universally acknowledged, that a single man in possession of a good fortune must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of some one or other of their daughters.'''
doc = _nlp()(text)
for t in doc:
    if t.lemma_ in ('be', 'consider'):
        print(t.text, t.dep_, [(c.text, c.dep_, c.pos_) for c in t.children])
print([(c['label'], c['evidence']) for c in _copular_candidates(doc)])