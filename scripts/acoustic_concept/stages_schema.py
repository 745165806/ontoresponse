"""Compile published training-only attributes and directly check the shuffled pairs."""
import csv
import itertools
import json
from pathlib import Path
import numpy as np

RUN=Path('reports/ontology-research-stages123/run-20261126-205010')
PARENT=Path('reports/ontology-dual-track/run-20261125-night')
SOURCE='https://arxiv.org/pdf/1911.01601'
ATTRSOURCE='https://arxiv.org/html/2502.04049v3'
BASE=('task','conversion','waveform_generator')
EXTRA=('input_processor','duration','speaker_representation','conversion_output')
# Table 1 of the database paper; the aggregation in Table 4 of the attributes paper
# identifies None as a distinct value. A04's duration conflicts with section 3.1.
EXTRA_VALUES=[
 ('text','NLP','HMM','VAE','MCC F0'),
 ('text','NLP','HMM','VAE','MCC F0 BAP'),
 ('text','NLP','FF','one_hot','MCC F0 BAP'),
 ('text','NLP',None,'None','MFCC F0'),
 ('human_speech','WORLD','None','one_hot','MCC F0 AP'),
 ('human_speech','LPCC/MFCC','None','None','LPC'),
]


def package():
    base=json.loads((PARENT/'ontology.json').read_text())['attacks']
    records=[];field_values={}
    for k,(attack,values) in enumerate(sorted(base.items())):
        for field,value in zip((*BASE,'input',*EXTRA),[*values,*EXTRA_VALUES[k]]):
            status=('unknown' if value is None else 'known_absent' if value=='None' else 'known')
            location=f'Table 1, {attack}, {field}'
            if field in BASE:
                location+=f'; unchanged parent ontology.json attacks.{attack}'
            if status=='known_absent':
                location+='; dashed slot, explicit None category in attribution paper Table 4'
            if value is None:location+='; Table 1 dash versus CART duration in section 3.1, excluded'
            field_values.setdefault(field,[]).append(value)
            records.append(dict(attack_id=attack,attribute=field,value='' if value is None else value,status=status,
                                source_url_or_path=SOURCE+(('; '+ATTRSOURCE) if status=='known_absent' else ''),locator=location))
    out=RUN/'schemas'
    with (out/'attribute-sources.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=records[0]);w.writeheader();w.writerows(records)
    rng=np.random.default_rng(137)
    table={};wrong={};details={}
    for key,values in field_values.items():
        vocabulary=sorted(v for v in set(values) if v is not None)
        labels=np.array([vocabulary.index(v) if v is not None else -1 for v in values])
        known=labels>=0
        orig=labels[known];pairs=orig[:,None]==orig
        permutations=list(set(itertools.permutations(orig.tolist())));permutations.sort()
        sampled=rng.permutation(len(permutations))
        weight=lambda idx: int(np.count_nonzero((np.equal.outer(permutations[idx],permutations[idx])!=pairs)))
        ix=max(sampled,key=weight)
        corrupted=labels.copy();corrupted[known]=permutations[ix]
        table[key]=labels.tolist();wrong[key]=corrupted.tolist()
        details[key]=dict(vocabulary=vocabulary,changed_ordered_pairs=weight(ix),eligible_known_attacks=int(known.sum()),
                          identifiable=weight(ix)>0,preserved_missing=bool(np.array_equal(labels<0,corrupted<0)))
    cfg=dict(base=list(BASE),rich=list(BASE+EXTRA),fields=details,correct=table,wrong=wrong,
             field_roles={'input':'Distinct physical definition, identical partition to task on A01–A06; retained as metadata and shares task supervision here.',
                          'conversion':'exact reuse','waveform_generator':'exact reuse',**{k:'additional field' for k in EXTRA}},
             lambda_a=.1,lambda_r=.1,normalization='Parent CE already averages the three known attributes. Parent relation averages eligible anchors then nonempty attributes. Use the selected 0.1 and 0.1 unchanged. Missing supervision excluded.',
             seed=137,shuffle='Per attribute, fixed seed tie-break among assignments maximizing actually changed attack pairs, holding value counts and missing positions fixed.')
    (out/'schema.json').write_text(json.dumps(cfg,indent=2)+'\n')
    return cfg


if __name__=='__main__':package()
