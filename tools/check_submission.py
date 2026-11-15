"""Check notebook structure, frozen inputs, and saved results without GPU training.

Use --smoke to additionally run both notebooks with their reduced CPU controls.
Smoke results are software checks, not estimates of the reported accuracy.
"""
from pathlib import Path
import argparse
import ast
import base64
import contextlib
import hashlib
import json
import os
import tempfile
import time
import zipfile
import zlib

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / 'Temperature-Dependent-Conditional-Diffusion-Model.ipynb'
VALIDATION = ROOT / 'notebook9da0460fe4.ipynb'
INPUTS = ROOT / 'artifacts/Standalone_D_795c7694fe3e84c7_FROZEN_VALIDATION_INPUTS.zip'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_static():
    notebooks = {}
    trees = {}
    for path in [TRAINING, VALIDATION]:
        n = nbformat.read(path, as_version=4)
        nbformat.validate(n)
        code = [c.source for c in n.cells if c.cell_type == 'code']
        for text in code:
            ast.parse(text)
        assert all(o.output_type != 'error' for c in n.cells if c.cell_type == 'code' for o in c.outputs)
        bootstrap = ast.parse(code[0])
        payload = next(ast.literal_eval(a.value) for a in bootstrap.body
                       if isinstance(a, ast.Assign) and a.targets[0].id.endswith('_PAYLOAD'))
        recipe = json.loads(zlib.decompress(base64.b64decode(payload)))
        expected = list(recipe['sources'].values()) if isinstance(recipe['sources'], dict) else recipe['sources']
        assert [s.strip() for s in code[1:]] == [s.strip() for s in expected], 'Visible code differs from embedded source'
        notebooks[path.name] = dict(sha256=sha(path.read_bytes()), code_cells=len(code),
                                    schema_syntax_and_embedded_source_match=True, saved_execution_errors=0)
        trees[path.name] = ast.parse('\n\n'.join(code[1:]))
    training_defs = {x.name: x for x in trees[TRAINING.name].body if isinstance(x, (ast.FunctionDef, ast.ClassDef))}
    validation_defs = {x.name: x for x in trees[VALIDATION.name].body if isinstance(x, (ast.FunctionDef, ast.ClassDef))}
    shared = sorted(training_defs.keys() & validation_defs.keys())
    identical = [name for name in shared if ast.dump(training_defs[name]) == ast.dump(validation_defs[name])]
    required = ['forward_np', 'ConditionalDenoiser', 'ConditionedBlock', 'condition_np', 'decode_np',
                'score_geometry', 'score_np', 'schedule', 'ancestral_generate', 'neural_generate']
    assert set(required) <= set(identical)
    with zipfile.ZipFile(INPUTS) as z:
        m = json.loads(z.read('INPUT_MANIFEST.json'))
        for r in m['files']:
            data = z.read(r['file'])
            assert len(data) == r['bytes'] and sha(data) == r['sha256'], r['file']
        frozen = json.loads(z.read('provenance/frozen_selection.json'))
        assert frozen['run_fp'] == '795c7694fe3e84c7'
        shape = frozen['routes_by_seed']['42']['shape']['entry']
        assert shape['label'] == 'D_base_s42_e045_raw'
        assert sha(z.read(shape['path'])) == shape['sha256']
        norm = json.loads(z.read('data/normalization.json'))
        receipt = json.loads(z.read('data/original_case_keys.json'))
        assert receipt['dataset_sha256'] == norm['training_file_sha256']
        assert sha(z.read('data/original_case_keys.npz')) == receipt['file_sha256']
        assert receipt['rows'] == 500000 and receipt['original_training_file_hash_verified'] is True
    rows = pd.read_csv(ROOT / 'results/final_validation_primary.csv')
    assert len(rows) == rows.request_id.nunique() == 13414
    assert rows.route_id.eq('shape_frozen').all() and rows.budget.eq(20).all() and rows.usable.all()
    assert rows.stage.eq('D_base_s42_e045_raw').all()
    counts = rows.groupby('family').size().to_dict()
    assert counts == {'Lorentzian': 1414, 'high_natural': 6000, 'ordinary': 6000}
    for i, name in enumerate(['d', 't', 'a', 'w', 'l_eff']):
        assert rows[name + '_mm'].between([.5, .1, 50, 5, 100][i], [10, 2, 200, 50, 1500][i]).all()
    expected = {'Lorentzian': (.9680514657844037, .011321163286517243),
                'ordinary': (.9495550284670027, .00822314662214043),
                'high_natural': (.9645769923117677, .019360697027516787)}
    for family, (overlap, rmse) in expected.items():
        g = rows[rows.family == family]
        assert abs(g.overlap.mean() - overlap) < 1e-12
        assert abs(g.rmse.mean() - rmse) < 1e-12
    return dict(notebooks=notebooks, identical_shared_definitions=identical,
                frozen_input_sha256=sha(INPUTS.read_bytes()), primary_cases=len(rows),
                family_counts=counts, recorded_results_and_bounds_verified=True)


def execute_notebook(path, output, env):
    output.mkdir(parents=True, exist_ok=True)
    os.environ.update(env)
    scope = {'__name__': '__main__'}
    started = time.perf_counter()
    with (output / 'execution.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        for i, c in enumerate(nbformat.read(path, as_version=4).cells):
            if c.cell_type != 'code':
                continue
            scope['__CELL_TEXT__'] = c.source
            exec(compile(c.source, f'{path.name}:cell-{i}', 'exec'), scope)
            scope['display'] = lambda *args, **kwargs: None
    return scope, time.perf_counter() - started


def check_smoke(base):
    os.environ['MPLBACKEND'] = 'Agg'
    train, train_seconds = execute_notebook(TRAINING, base / 'training', dict(
        DDPM_FINAL_SMOKE='1', DDPM_FINAL_MODE='TRAIN_OR_RESUME', DDPM_FINAL_SESSION_HOURS='0',
        DDPM_FINAL_RESUME='', DDPM_FINAL_OUTPUT=str(base / 'training'), DDPM_FINAL_INPUT=str(base / 'empty')))
    assert train['PIPELINE_COMPLETE']
    for name in ['FULL_ZIP', 'PROGRESS_ZIP', 'REPORT_ZIP', 'DEPLOYMENT_ZIP']:
        train['verify_bundle'](train[name])
    val, val_seconds = execute_notebook(VALIDATION, base / 'validation', dict(
        DDPM_SWEEP_SMOKE='1', DDPM_SWEEP_ACTION='EVALUATE_OR_RESUME', DDPM_SWEEP_SESSION_HOURS='0',
        DDPM_SWEEP_SOURCE=str(INPUTS), DDPM_SWEEP_OUTPUT=str(base / 'validation'),
        DDPM_SWEEP_INPUTS=str(base / 'validation'), DDPM_SWEEP_RESUME='AUTO'))
    assert val['RUN_STATE']['status'] == 'COMPLETE'
    rows = val['load_result_rows']()
    assert len(rows) == 120 and rows.usable.all()
    for p in val['ARCHIVES']:
        val['verify_archive'](p, val['RUN_FP'])
    # Use the published, full-size model and full 300-step sampler, even in the small-case check.
    model = val['load_frozen'](val['FROZEN']['routes_by_seed']['42']['shape']['entry'])
    bank = val['slice_bank'](val['BANKS']['Lorentzian_grid'], 0, 2)
    pool = val['neural_generate'](model, bank, 20, 991122, dict(kind='ancestral', steps=300, eta=1.))
    assert pool['geometry'].shape == (2, 20, 5) and pool['usable'].all()
    full = next(p for p in val['ARCHIVES'] if p.name.endswith('_FULL_BUNDLE.zip'))
    # A verified complete archive should resume without evaluating any committed job.
    def unexpected_inference(*args, **kwargs):
        raise AssertionError('Resume attempted to regenerate an already committed job')
    val['execute_job'] = unexpected_inference
    run_cell = next(c.source for c in nbformat.read(VALIDATION, as_version=4).cells
                    if c.cell_type == 'code' and c.source.startswith('# VALIDATION_CELL: run'))
    val['RESUME_PATH'] = str(full)
    val['__CELL_TEXT__'] = run_cell
    with (base / 'validation/resume.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        val['PARENT'] = val['discover_parent']()
        exec(compile(run_cell, 'validation-resume', 'exec'), val)
    assert val['RUN_STATE']['status'] == 'COMPLETE'
    return dict(training_seconds=train_seconds, validation_seconds=val_seconds,
                training_and_finetuning_smoke=True, full_size_frozen_model_inference=True,
                full_300_steps_and_20_candidates_tested=True, archive_resume_without_regeneration=True,
                archives_verified=True, smoke_is_not_a_new_accuracy_evaluation=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--work-dir', type=Path)
    args = parser.parse_args()
    report = check_static()
    if args.smoke:
        if args.work_dir:
            report['smoke'] = check_smoke(args.work_dir.resolve())
        else:
            with tempfile.TemporaryDirectory(prefix='ddpm-submission-') as d:
                report['smoke'] = check_smoke(Path(d))
    if args.work_dir:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        (args.work_dir / 'check_results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
