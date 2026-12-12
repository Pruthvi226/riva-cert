"""Hash the final research deliverables and build the portable Overleaf project."""

import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pypdfium2


EVIDENCE = Path('docs/evidence/final_release')
CONSOLIDATION = Path('docs/evidence/final_consolidation')
PAIR_EVIDENCE = Path('docs/evidence/pair_complementarity')
EXPANDED = Path('docs/evidence/expanded_supervision')
TEX = Path('paper/overleaf')
PAPER = Path('paper')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def release_bytes(path):
    data = path.read_bytes()
    if path.suffix in {'.tex', '.bib', '.json', '.csv', '.md', '.txt', '.svg'}:
        return data.replace(b'\r\n', b'\n')
    return data


def inventory(paths):
    return {p.as_posix(): dict(sha256=digest(data), bytes=len(data))
            for p in sorted(set(paths)) if (data := release_bytes(p))}


def main():
    filenames = ('RIVA_Final_Manuscript.pdf', 'RIVA_Final_Supplement.pdf', 'RIVA_Final_Research_Presentation.pptx')
    manuscript, supplement, deck = [PAPER/name for name in filenames]
    explanation = PAPER/'RIVA_Research_Explained.pdf'
    checkpoint_hashes = json.loads((EVIDENCE/'checkpoint_hashes.json').read_text(encoding='utf-8'))
    source_audit = json.loads((EVIDENCE/'final_development_summary.json').read_text(encoding='utf-8'))
    runs, annotation_cost = 0, 0
    for table in source_audit['sources']:
        path = EVIDENCE/'trajectories'/(table['file']+'.gz')
        compressed = path.read_bytes()
        data = gzip.decompress(compressed)
        assert digest(compressed) == table['archive_sha256'] and digest(data) == table['sha256']
        records = json.loads(data)['records']
        runs += len(records)
        annotation_cost += sum(r['ledger'][-1]['spent'] for r in records)
    mlp = json.loads((EVIDENCE/'final_mlp.json').read_text(encoding='utf-8'))['records']
    annotation_cost += sum(r['ledger'][-1]['spent'] for r in mlp)
    overleaf = PAPER/'RIVA_Overleaf_Final.zip'
    project = [p for p in TEX.rglob('*') if p.is_file()]
    with ZipFile(overleaf, 'w', compression=ZIP_DEFLATED) as bundle:
        for p in sorted(project):
            info = ZipInfo(p.relative_to(TEX).as_posix(), date_time=(2026, 12, 12, 0, 0, 0))
            bundle.writestr(info, release_bytes(p), compress_type=ZIP_DEFLATED)
    with ZipFile(deck) as slides:
        n_slides = sum(p.startswith('ppt/slides/slide') and p.endswith('.xml') for p in slides.namelist())
        assert n_slides == 18 and slides.testzip() is None
    pages = {}
    for pdf in (manuscript, supplement, explanation):
        with pypdfium2.PdfDocument(pdf) as document:
            pages[pdf.name] = len(document)
    consolidation = json.loads((CONSOLIDATION/'report.json').read_text(encoding='utf-8'))
    latest = consolidation['trajectories']
    pairs = json.loads((PAIR_EVIDENCE/'report.json').read_bytes())
    for dataset, expected_hash in pairs['pair_sources'].items():
        assert digest(release_bytes(PAIR_EVIDENCE/f'{dataset}.json')) == expected_hash
    assert digest(release_bytes(Path('configs/pair_complementarity.json'))) == pairs['config_sha256']
    expanded = json.loads((EXPANDED/'report.json').read_bytes())
    assert digest(release_bytes(Path(expanded['protocol']))) == expanded['protocol_sha256']
    closure = [Path('docs')/name for name in ('FINAL_PROJECT_REPORT.md', 'FINAL_EXPERIMENT_MANIFEST.json',
               'FINAL_PUBLISHED_METHOD_COMPARISON.md', 'FINAL_COMPLETION_MATRIX.md', 'FINAL_COMPUTATIONAL_RESULTS.md',
               'FINAL_PREDICTIVE_SUPERIORITY.md', 'FINAL_STATISTICAL_ANALYSIS.md', 'FINAL_PUBLICATION_VERDICT.md',
               'FINAL_MATHEMATICAL_CONTRIBUTION.md', 'FINAL_COMPETITIVE_RESULTS.md', 'FINAL_RESEARCH_LIMITATIONS.md',
               'EXPANDED_DEVELOPMENT_SUPERVISION.md', 'SCIENTIFIC_PRIORITY_REVIEW.md', 'ORIGINALITY_AUDIT.md',
               'REPRODUCIBILITY_REPORT.md', 'FINAL_CONFIRMATORY_PACKAGE.md')]
    experiment_manifest = json.loads(closure[1].read_bytes())
    for path, item in experiment_manifest['artifact_inventory'].items():
        assert digest(release_bytes(Path(path))) == item['sha256'], path
    release = dict(
        scope='Development evidence, with locked outer evaluation excluded',
        parent_checkpoint='f5ed5f34def560e73b1b06b14f706a1741671a0c',
        frozen_protocol_sha256=source_audit['protocol_sha256'],
        logistic_trajectories=runs, nonlinear_trajectories=len(mlp), added_annotation_units=annotation_cost,
        checkpoint_count=len(checkpoint_hashes), paper_pages=pages, institutional_slides=n_slides,
        consolidation=dict(parent='c9b251dd6ea9a1976e31e10e76aadbda3647afb9',
                           config_sha256=consolidation['config_sha256'], trajectories=len(latest),
                           added_annotation_units=sum(row['total_cost'] for row in latest)),
        pair_complementarity=dict(parent='522e4c169a6ff71e1d62d3ceb2130cb8fc5d0278',
                                  config_sha256=pairs['config_sha256'],
                                  validated_single_refits=pairs['singleton_refits'],
                                  complete_pair_menus=sum(v['openings'] for v in pairs['pairs'].values()),
                                  candidate_pairs=sum(v['pairs'] for v in pairs['pairs'].values()),
                                  gate_passed=pairs['gate_passed']),
        expanded_supervision=dict(protocol_sha256=expanded['protocol_sha256'],
                                  trajectories=sum(v['trajectories'] for v in expanded['cohorts'].values()),
                                  additional_adaptive_votes=sum(v['additional_adaptive_votes'] for v in expanded['cohorts'].values()),
                                  outer_evaluation='locked'),
        sha256_text_convention='UTF-8 text with LF line endings, as in Git blobs',
        restricted_assets='Authorized local archives, labels and fitted checkpoints are excluded from this bundle',
        artifacts=inventory([*project, *closure, manuscript, supplement, deck, overleaf, explanation,
                             PAPER/'research_explained.tex', Path(expanded['protocol']), *EXPANDED.iterdir(),
                             *EVIDENCE.rglob('*.gz'), *EVIDENCE.glob('*.json'), *EVIDENCE.glob('*.csv'),
                             *EVIDENCE.glob('*.png'), Path('configs/final_development_replay.json'),
                             *(p for p in CONSOLIDATION.iterdir() if p.is_file()), Path('configs/final_consolidation.json'),
                             *(p for p in PAIR_EVIDENCE.rglob('*') if p.is_file()), Path('configs/pair_complementarity.json'),
                             Path('requirements.txt')]),
    )
    (Path('docs')/'FINAL_RELEASE_MANIFEST.json').write_text(json.dumps(release, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
