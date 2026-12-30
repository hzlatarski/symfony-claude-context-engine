"""Duplicate imports must learn provenance automatically without weakening success checks."""
import asyncio
import subprocess

import pytest
import ingest
import kb_writer
import utils


@pytest.mark.parametrize(("sparse", "strict"), [(True, True), (False, True), (True, False)])
def test_recordit_observations_survive_sparse_input_or_failed_repair(tmp_path, monkeypatch, sparse, strict):
    mid = "123456abcdef"
    source = tmp_path / (mid + ".md")
    transcript = "[00:00:01] Speaker: Start.\n" * (1 if sparse else 5)
    source.write_text(
        "> This file is a recorded call exported by RecordIt.\n\n# Weekly\n\n## Details\n\n"
        f"- Date: 2026-12-23 09:00\n- Duration: 00:02:00\n- Meeting id: {mid}\n\n"
        "## Summary\n\nSummary words\n\n## Action items\n\n(none)\n\n## Comments\n\n(none)\n\n"
        "## Transcript\n\n" + transcript, encoding="utf-8")
    concepts = tmp_path / "concepts"
    concepts.mkdir()
    for name, path in dict(KNOWLEDGE_DIR=tmp_path, CONCEPTS_DIR=concepts,
                           CONNECTIONS_DIR=tmp_path/"connections", AGENTS_FILE=source).items():
        monkeypatch.setattr(ingest, name, path)
    monkeypatch.setattr(ingest.dedup, "similar_to_text", lambda *a, **k: [])
    saved = {"ingested_sources": {}}
    monkeypatch.setattr(ingest, "update_state", lambda fn: fn(saved))
    calls = []

    def no_credit(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(kb_writer.subprocess, "run", no_credit)
    group = utils.SourceGroup(id="calls", type="markdown", include=[], exclude=[],
                              category="calls", description="recorded calls", strict_proof=strict)
    _, ok = asyncio.run(ingest.ingest_source_file(group, source, {"ingested_sources": {}}))
    if not strict:
        assert not ok and len(calls) == 1, "a normal group always goes through the model"
        assert not list(concepts.glob("*.md")) and not saved["ingested_sources"]
        return
    assert ok and len(calls) == (0 if sparse else 2)
    assert saved["ingested_sources"][f"calls/{mid}.md"]["hash"] == utils.file_hash(source)
    observed = ingest.extract_zones(next(concepts.glob("*.md")).read_text(encoding="utf-8")).observed
    assert f"[src:sources/calls/{mid}.md]" in observed
    assert ("Summary words" in observed) == (not sparse)
    assert ("Speaker: Start." in observed) == sparse


def run_case(tmp_path, monkeypatch, outcome, first_credit='metadata', strict=True):
    knowledge = tmp_path / 'knowledge'
    concepts = knowledge / 'concepts'
    concepts.mkdir(parents=True)
    article = concepts / 'existing.md'
    article.write_text('A supported fact [src:sources/calls/original.md]\n', encoding='utf-8')
    source = tmp_path / 'duplicate.md'
    source.write_text('A supported fact', encoding='utf-8')
    schema = tmp_path / 'AGENTS.md'
    schema.write_text('Facts require source anchors.', encoding='utf-8')
    for name, path in [('CONCEPTS_DIR', concepts), ('CONNECTIONS_DIR', knowledge/'connections'),
                       ('KNOWLEDGE_DIR', knowledge), ('AGENTS_FILE', schema)]:
        monkeypatch.setattr(ingest, name, path)
    monkeypatch.setattr(ingest.dedup, 'similar_to_text', lambda *a, **k: [])
    monkeypatch.setattr(ingest.dedup, 'format_preflight_block', lambda *a, **k: '')
    saved = {'ingested_sources': {}}
    monkeypatch.setattr(ingest, 'update_state', lambda fn: fn(saved))
    calls = []
    state = {'ingested_sources': {}}
    expected = 'sources/calls/duplicate.md'

    def fake_run(argv, **kwargs):
        calls.append((list(argv), kwargs))
        if outcome == 'cli_error':
            return subprocess.CompletedProcess(argv, 1, '', 'authentication error')
        if outcome == 'usage_limit':
            return subprocess.CompletedProcess(argv, 1, "You've hit your limit", '')
        if len(calls) == 1:
            # The observed failure: metadata credits the new ID but the claim does not.
            article.write_text('---\nsources: ["'+expected+'"]\n---\n'
                               'A supported fact [src:sources/calls/original.md]\n', encoding='utf-8')
            if first_credit != 'metadata':
                truth = '## Truth\n\n### Observed\n- A supported fact [src:sources/calls/original.md]\n'
                misplaced = '[src:'+expected+']'
                if first_credit == 'timeline':
                    content = truth + '\n## Timeline\n- Imported duplicate '+misplaced+'\n'
                elif first_credit == 'log':
                    content = truth
                    (knowledge/'log.md').write_text(
                        '## [2026-12-30T10:00:00] ingest | duplicate.md\n', encoding='utf-8')
                elif first_credit == 'synthesized':
                    content = truth + '\n### Synthesized\n- An inference '+misplaced+'\n'
                else:
                    content = '---\nnotes: "'+misplaced+'"\n---\n'+truth
                article.write_text(content, encoding='utf-8')
            assert not state['ingested_sources']
        elif outcome == 'repair':
            assert 'duplicate' in kwargs['input'].lower()
            assert '[src:'+expected+']' in kwargs['input']
            assert 'A supported fact' in kwargs['input']
            article.write_text(article.read_text(encoding='utf-8').replace(
                '[src:sources/calls/original.md]',
                '[src:sources/calls/original.md] [src:'+expected+']'), encoding='utf-8')
        elif outcome == 'timeout':
            raise subprocess.TimeoutExpired(argv, 600)
        return subprocess.CompletedProcess(argv, 0, 'done', '')

    monkeypatch.setattr(kb_writer.subprocess, 'run', fake_run)
    group = utils.SourceGroup(id='calls', type='markdown', include=[], exclude=[],
                              category='calls', description='recorded calls',
                              strict_proof=strict)
    _, ok = asyncio.run(ingest.ingest_source_file(group, source, state))
    return ok, state, saved, calls, article


def test_duplicate_source_metadata_only_is_repaired_automatically(tmp_path, monkeypatch):
    ok, state, saved, calls, article = run_case(tmp_path, monkeypatch, 'repair')
    assert ok
    assert len(calls) == 2
    assert list(state['ingested_sources']) == ['calls/duplicate.md']
    assert saved['ingested_sources'] == state['ingested_sources']
    assert '[src:sources/calls/original.md]' in article.read_text(encoding='utf-8')
    assert article.read_text(encoding='utf-8').count('A supported fact') == 1
    assert calls[0][0] == calls[1][0], 'Repair must retain the same restricted tools and settings'
    assert calls[0][1]['cwd'] == calls[1][1]['cwd'] == str(article.parent.parent)


@pytest.mark.parametrize('outcome', ['no_repair', 'timeout'])
def test_recovery_is_bounded_and_never_stamps_uncredited_source(tmp_path, monkeypatch, outcome):
    ok, state, saved, calls, _ = run_case(tmp_path, monkeypatch, outcome)
    assert not ok
    assert len(calls) == 2
    assert not state['ingested_sources'] and not saved['ingested_sources']


def test_cli_authentication_failure_is_not_retried_as_citation_repair(tmp_path, monkeypatch):
    ok, state, _, calls, _ = run_case(tmp_path, monkeypatch, 'cli_error')
    assert not ok and len(calls) == 1
    assert not state['ingested_sources']


@pytest.mark.parametrize('first_credit', ['timeline', 'synthesized', 'frontmatter', 'log'])
@pytest.mark.parametrize('outcome', ['repair', 'no_repair'])
def test_invalid_provenance_needs_observed_claim_repair(tmp_path, monkeypatch, first_credit, outcome):
    ok, state, saved, calls, _ = run_case(tmp_path, monkeypatch, outcome, first_credit)
    assert len(calls) == 2, 'non-observed citations must trigger the one repair attempt'
    assert ok == (outcome == 'repair')
    assert bool(state['ingested_sources']) == ok
    assert bool(saved['ingested_sources']) == ok


@pytest.mark.parametrize(('first_credit', 'accepted'), [
    ('timeline', True), ('synthesized', True), ('log', True),
    ('metadata', False),  # a name in the YAML list alone is no citation for any group
])
def test_a_normal_group_takes_any_citation_and_never_runs_twice(tmp_path, monkeypatch, first_credit, accepted):
    ok, state, _, calls, _ = run_case(tmp_path, monkeypatch, 'no_repair', first_credit, strict=False)
    assert ok == accepted and len(calls) == 1
    assert list(state['ingested_sources']) == (['calls/duplicate.md'] if accepted else [])
    assert 'duplicate import' not in calls[0][1]['input'].lower()


@pytest.mark.parametrize(('first_line', 'option', 'strict'), [
    ('# Written by RecordIt. Do not edit.', '', True),
    ('# Written by RecordIt. Do not edit.', 'strict_proof: false', False),
    ('# My sources', '', False),
    ('# My sources', 'strict_proof: true', True),
    ('# Written by RecordIt. Do not edit.', 'strict_proof:', True),
    ('# My sources', 'strict_proof: "false"', None),  # refused: a text is always "true" to Python
])
def test_only_recordit_or_the_option_asks_for_strict_proof(tmp_path, monkeypatch, first_line, option, strict):
    config = tmp_path / 'sources.yaml'
    config.write_text(f"""{first_line}
sources:
  - id: calls
    type: markdown
    include: ["*.md"]
    {option}
""", encoding='utf-8')
    monkeypatch.setattr(utils, 'SOURCES_FILE', config)
    if strict is None:
        with pytest.raises(ValueError, match='calls: strict_proof'):
            utils.load_sources_config()
        return
    assert [group.strict_proof for group in utils.load_sources_config()] == [strict]


def test_usage_limit_stops_the_batch_without_a_repair_attempt(tmp_path, monkeypatch):
    with pytest.raises(kb_writer.UsageLimitReached):
        run_case(tmp_path, monkeypatch, 'usage_limit')


def test_file_option_never_opens_other_sources(tmp_path, monkeypatch, capsys):
    group = utils.SourceGroup(id='calls', type='markdown', include=[], exclude=[],
                              category='calls', description='recorded calls')
    names = ['wanted.md', 'gave-up.md', 'locked.md']
    state = {'ingested_sources': {}, 'failed_sources': {
        'calls/gave-up.md': {'hash': 'same', 'attempts': ingest.MAX_INGEST_ATTEMPTS}}}

    def fake_hash(path):
        if path.name == 'locked.md':
            raise PermissionError('another program holds this file')
        return 'same'

    monkeypatch.setattr(ingest, 'file_hash', fake_hash)
    monkeypatch.setattr(ingest, 'update_state', lambda fn: state)
    monkeypatch.setattr(ingest, 'load_sources_config', lambda: [group])
    monkeypatch.setattr(ingest, 'resolve_source_files', lambda g: [tmp_path / n for n in names])

    def run(name):
        monkeypatch.setattr(ingest.sys, 'argv',
                            ['ingest.py', '--source', 'calls', '--dry-run', '--file', name])
        ingest.main()
        return capsys.readouterr().out

    out = run('wanted.md')
    assert 'wanted.md' in out and 'gave-up.md' not in out
    assert 'up to date' in run('unknown.md'), 'a call that gave up earlier is not this one'
    with pytest.raises(SystemExit):
        run('gave-up.md')


def test_article_in_a_subfolder_is_no_proof(tmp_path, monkeypatch):
    concepts = tmp_path / 'concepts'
    monkeypatch.setattr(ingest, 'CONCEPTS_DIR', concepts)
    monkeypatch.setattr(ingest, 'CONNECTIONS_DIR', tmp_path / 'connections')
    (concepts / 'meetings').mkdir(parents=True)
    before = ingest._articles_snapshot()
    text = '## Truth\n\n### Observed\n\n- A fact [src:sources/calls/a.md]\n'
    (concepts / 'meetings' / 'a.md').write_text(text, encoding='utf-8')
    assert not ingest._claims_written_for(before, 'sources/calls/a.md')
    (concepts / 'a.md').write_text(text, encoding='utf-8')
    assert ingest._claims_written_for(before, 'sources/calls/a.md')


def test_a_citation_after_the_claims_is_no_proof(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, 'CONCEPTS_DIR', tmp_path)
    monkeypatch.setattr(ingest, 'CONNECTIONS_DIR', tmp_path / 'connections')
    (tmp_path / 'a.md').write_text(
        '## Truth\n\n### Observed\n\n- A fact [src:sources/calls/old.md]\n\n'
        '## Notes\n\n- Seen again [src:sources/calls/a.md]\n', encoding='utf-8')
    assert not ingest._claims_written_for({}, 'sources/calls/a.md')
    assert ingest._claims_written_for({}, 'sources/calls/old.md')


@pytest.mark.parametrize('argv', [
    ['--file', 'a.md'],
    ['--local-call'],
    ['--local-call', '--source', 'calls'],
    ['--local-call', '--source', 'knowledge', '--file', 'a.md'],
])
def test_options_that_need_each_other_are_refused_before_any_work(monkeypatch, argv):
    monkeypatch.setattr(ingest, '_run', lambda args: pytest.fail('must not start'))
    monkeypatch.setattr(ingest.sys, 'argv', ['ingest.py', *argv])
    with pytest.raises(SystemExit) as stopped:
        ingest.main()
    assert stopped.value.code == 2
